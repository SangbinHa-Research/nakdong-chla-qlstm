"""Stage07 quantum layer for the Nakdong QLSTM engine.

Architecture lineage selected in Stage05:
    latent [B, n_qubits]
      -> H on every wire
      -> RY(arctan(z_i))
      -> RZ(arctan(z_i**2))
      -> configurable cyclic-CNOT entanglement
      -> trainable Rot(alpha,beta,gamma)
      -> Pauli-Z expectation per qubit

Important:
- final n_qubits is NOT locked here.
- final circuit depth is NOT locked here.
- final entanglement topology is NOT locked here.
- the module is designed so all forecast horizons can use the same quantum-layer class.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import nn
from statevector_cuda import BatchedCudaStatevector

try:
    import pennylane as qml
except Exception as exc:  # pragma: no cover - environment-specific
    qml = None
    _PENNYLANE_IMPORT_ERROR = exc
else:
    _PENNYLANE_IMPORT_ERROR = None


def _normalize_offsets(n_qubits: int, offsets: Iterable[int]) -> tuple[int, ...]:
    vals = []
    seen = set()
    for raw in offsets:
        if not isinstance(raw, int) or isinstance(raw, bool):
            raise ValueError(f"entanglement offsets must be integers; got {raw!r}")
        off = raw % n_qubits
        if off == 0:
            continue
        if off not in seen:
            seen.add(off)
            vals.append(off)
    if not vals:
        raise ValueError("entanglement_offsets must contain at least one non-zero offset")
    return tuple(vals)


class QuantumGateLayer(nn.Module):
    """One trainable VQC family used by a QLSTM gate.

    The quantum simulator is lightning.gpu. For compatibility and transparent
    autograd across environments, the QNode receives CPU float64 tensors.
    If the caller supplies CUDA tensors, differentiable device transfers bridge
    CUDA -> CPU -> quantum backend -> caller device.

    This CUDA/CPU/PennyLane bridge is part of the Stage14 validated backend contract.
    """

    def __init__(
        self,
        n_qubits: int,
        circuit_depth: int,
        *,
        entanglement_offsets: Sequence[int],
        seed: int = 0,
        return_to_input_device: bool = True,
    ) -> None:
        super().__init__()
        if qml is None:
            raise RuntimeError(f"PennyLane import failed: {_PENNYLANE_IMPORT_ERROR!r}")
        if not isinstance(n_qubits, int) or isinstance(n_qubits, bool) or n_qubits < 2:
            raise ValueError(f"n_qubits must be an integer >= 2; got {n_qubits!r}")
        if not isinstance(circuit_depth, int) or isinstance(circuit_depth, bool) or circuit_depth <= 0:
            raise ValueError(f"circuit_depth must be a positive integer; got {circuit_depth!r}")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError(f"seed must be an integer; got {seed!r}")

        self.n_qubits = n_qubits
        self.circuit_depth = circuit_depth
        self.entanglement_offsets = _normalize_offsets(n_qubits, entanglement_offsets)
        self.return_to_input_device = bool(return_to_input_device)
        self.interface_dtype = torch.float64
        self.interface_device = torch.device("cpu")

        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        # Small non-zero initialization; values are implementation initialization,
        # not research results or final hyperparameters.
        init = 0.05 * torch.randn(
            circuit_depth, n_qubits, 3,
            generator=gen,
            dtype=self.interface_dtype,
        )
        self.weights = nn.Parameter(init)

        self._device = qml.device("lightning.gpu", wires=n_qubits, shots=None)

        @qml.qnode(self._device, interface="torch", diff_method="adjoint")
        def _circuit(inputs, weights):
            for wire in range(n_qubits):
                qml.Hadamard(wires=wire)
                qml.RY(torch.atan(inputs[wire]), wires=wire)
                qml.RZ(torch.atan(inputs[wire] ** 2), wires=wire)

            for depth_idx in range(circuit_depth):
                for off in self.entanglement_offsets:
                    for control in range(n_qubits):
                        target = (control + off) % n_qubits
                        if control != target:
                            qml.CNOT(wires=[control, target])
                for wire in range(n_qubits):
                    qml.Rot(
                        weights[depth_idx, wire, 0],
                        weights[depth_idx, wire, 1],
                        weights[depth_idx, wire, 2],
                        wires=wire,
                    )

            return tuple(qml.expval(qml.PauliZ(w)) for w in range(n_qubits))

        self._qnode = _circuit
        self._cuda_batch = BatchedCudaStatevector(
            n_qubits, circuit_depth, self.entanglement_offsets
        )

    @property
    def backend_name(self) -> str:
        return str(getattr(self._device, "name", type(self._device).__name__))

    def _one(self, sample: torch.Tensor) -> torch.Tensor:
        # .to(...) remains differentiable in PyTorch.
        q_input = sample.to(device=self.interface_device, dtype=self.interface_dtype)
        q_weights = self.weights.to(device=self.interface_device, dtype=self.interface_dtype)
        raw = self._qnode(q_input, q_weights)
        if isinstance(raw, torch.Tensor):
            out = raw.reshape(-1)
        else:
            out = torch.stack([
                item if isinstance(item, torch.Tensor)
                else torch.as_tensor(item, dtype=self.interface_dtype)
                for item in raw
            ]).reshape(-1)
        return out

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if not isinstance(latent, torch.Tensor):
            raise TypeError("latent must be a torch.Tensor")
        if latent.ndim != 2:
            raise ValueError(f"latent must have shape [batch, n_qubits]; got {tuple(latent.shape)}")
        if latent.shape[1] != self.n_qubits:
            raise ValueError(
                f"latent feature mismatch: expected n_qubits={self.n_qubits}, got {latent.shape[1]}"
            )
        if not latent.is_floating_point():
            raise TypeError("latent must be a floating-point tensor")
        if latent.shape[0] <= 0:
            raise ValueError("batch size must be >= 1")

        original_device = latent.device
        original_dtype = latent.dtype

        if (latent.is_cuda and self.weights.is_cuda
                and latent.device == self.weights.device
                and latent.dtype in (torch.float32, torch.float64)):
            out = self._cuda_batch(latent, self.weights)
            if self.return_to_input_device:
                return out
            return out.to(device=self.interface_device, dtype=torch.float32)

        rows = [self._one(latent[i]) for i in range(latent.shape[0])]
        out = torch.stack(rows, dim=0)

        if self.return_to_input_device:
            out = out.to(device=original_device, dtype=original_dtype)
        return out


__all__ = ["QuantumGateLayer"]
