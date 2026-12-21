"""Stage08 QLSTM cell for the Nakdong FFT/Wavelet + QLSTM study.

Selected architecture lineage:
    concat(x_t, h_(t-1))
      -> one shared ClassicalRecurrentEncoder
      -> four independent QuantumGateLayer instances
      -> four gate-specific classical adapters
      -> standard LSTM state equations

This is a development implementation. Final hidden dimension, qubit count,
circuit depth, entanglement topology, dtype/device policy, and training
hyperparameters remain unlocked until the appropriate later stages.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn

from classical_encoder import ClassicalRecurrentEncoder
from quantum_layer import QuantumGateLayer
from statevector_cuda import FourGateCudaStatevector


class QLSTMCell(nn.Module):
    """One recurrent timestep of the selected four-VQC hybrid QLSTM."""

    GATE_NAMES = ("forget", "input", "candidate", "output")

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_qubits: int,
        circuit_depth: int,
        *,
        entanglement_offsets: Sequence[int],
        encoder_bias: bool = True,
        adapter_bias: bool = True,
        quantum_seed_base: int = 8000,
    ) -> None:
        super().__init__()

        for name, value in {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "n_qubits": n_qubits,
            "circuit_depth": circuit_depth,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer; got {value!r}")
        if n_qubits < 2:
            raise ValueError("n_qubits must be >= 2 for the Stage08 QLSTM quantum cell")
        if not isinstance(quantum_seed_base, int) or isinstance(quantum_seed_base, bool):
            raise ValueError("quantum_seed_base must be an integer")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_qubits = n_qubits
        self.circuit_depth = circuit_depth
        self.entanglement_offsets = tuple(entanglement_offsets)

        # Exactly one shared encoder is used for all four gate VQCs.
        self.encoder = ClassicalRecurrentEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            n_qubits=n_qubits,
            bias=encoder_bias,
        )

        # Same circuit family, independent trainable parameters.
        self.quantum_gates = nn.ModuleDict({
            "forget": QuantumGateLayer(
                n_qubits, circuit_depth,
                entanglement_offsets=self.entanglement_offsets,
                seed=quantum_seed_base + 1,
            ),
            "input": QuantumGateLayer(
                n_qubits, circuit_depth,
                entanglement_offsets=self.entanglement_offsets,
                seed=quantum_seed_base + 2,
            ),
            "candidate": QuantumGateLayer(
                n_qubits, circuit_depth,
                entanglement_offsets=self.entanglement_offsets,
                seed=quantum_seed_base + 3,
            ),
            "output": QuantumGateLayer(
                n_qubits, circuit_depth,
                entanglement_offsets=self.entanglement_offsets,
                seed=quantum_seed_base + 4,
            ),
        })
        # Pure calculator: no parameters or buffers, preserving checkpoint keys.
        self._four_gate_cuda = FourGateCudaStatevector(
            n_qubits, circuit_depth, self.quantum_gates["forget"].entanglement_offsets
        )

        # Each quantum measurement vector is independently mapped to hidden_dim.
        self.gate_adapters = nn.ModuleDict({
            name: nn.Linear(n_qubits, hidden_dim, bias=adapter_bias)
            for name in self.GATE_NAMES
        })

    def initial_state(
        self,
        batch_size: int,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer; got {batch_size!r}")

        ref = next(self.encoder.parameters())
        if device is None:
            device = ref.device
        if dtype is None:
            dtype = ref.dtype

        h0 = torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
        c0 = torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
        return h0, c0

    def _validate_state(
        self,
        x_t: torch.Tensor,
        h_prev: torch.Tensor,
        c_prev: torch.Tensor,
    ) -> None:
        if not all(isinstance(v, torch.Tensor) for v in (x_t, h_prev, c_prev)):
            raise TypeError("x_t, h_prev, and c_prev must be torch.Tensor objects")
        if x_t.ndim != 2 or h_prev.ndim != 2 or c_prev.ndim != 2:
            raise ValueError("x_t, h_prev, and c_prev must be rank-2 [batch, features] tensors")
        b = x_t.shape[0]
        if h_prev.shape[0] != b or c_prev.shape[0] != b:
            raise ValueError("x_t, h_prev, and c_prev must have the same batch size")
        if x_t.shape[1] != self.input_dim:
            raise ValueError(f"x_t feature mismatch: expected {self.input_dim}, got {x_t.shape[1]}")
        if h_prev.shape[1] != self.hidden_dim or c_prev.shape[1] != self.hidden_dim:
            raise ValueError(
                f"state feature mismatch: expected hidden_dim={self.hidden_dim}, "
                f"got h={h_prev.shape[1]}, c={c_prev.shape[1]}"
            )
        if not (x_t.device == h_prev.device == c_prev.device):
            raise ValueError("x_t, h_prev, and c_prev must be on the same device")
        if not (x_t.dtype == h_prev.dtype == c_prev.dtype):
            raise ValueError("x_t, h_prev, and c_prev must have the same dtype")
        if not all(v.is_floating_point() for v in (x_t, h_prev, c_prev)):
            raise TypeError("x_t, h_prev, and c_prev must be floating-point tensors")

    def _forward_impl(
        self,
        x_t: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
    ):
        if not isinstance(state, tuple) or len(state) != 2:
            raise TypeError("state must be a tuple (h_prev, c_prev)")
        h_prev, c_prev = state
        self._validate_state(x_t, h_prev, c_prev)

        # One shared latent representation feeds all four independent VQCs.
        latent = self.encoder(x_t, h_prev)

        gates = [self.quantum_gates[name] for name in self.GATE_NAMES]
        can_fuse = (
            latent.is_cuda
            and latent.dtype in (torch.float32, torch.float64)
            and all(
                gate.weights.is_cuda
                and gate.weights.device == latent.device
                and gate.weights.dtype == gates[0].weights.dtype
                and gate.return_to_input_device
                and gate.n_qubits == self.n_qubits
                and gate.circuit_depth == self.circuit_depth
                and gate.entanglement_offsets == self._four_gate_cuda.entanglement_offsets
                for gate in gates
            )
        )
        if can_fuse:
            # The four separately owned Parameters are stacked only for this
            # computation. Autograd returns each slice's gradient to its owner.
            four_weights = torch.stack([gate.weights for gate in gates], dim=0)
            four_outputs = self._four_gate_cuda(latent, four_weights)
            q = {name: four_outputs[index] for index, name in enumerate(self.GATE_NAMES)}
        else:
            q = {name: gate(latent) for name, gate in zip(self.GATE_NAMES, gates)}
        logits = {
            name: self.gate_adapters[name](q[name])
            for name in self.GATE_NAMES
        }

        f_t = torch.sigmoid(logits["forget"])
        i_t = torch.sigmoid(logits["input"])
        g_t = torch.tanh(logits["candidate"])
        o_t = torch.sigmoid(logits["output"])

        c_t = f_t * c_prev + i_t * g_t
        h_t = o_t * torch.tanh(c_t)

        diagnostics = {
            "latent": latent,
            "quantum": q,
            "logits": logits,
            "f_t": f_t,
            "i_t": i_t,
            "g_t": g_t,
            "o_t": o_t,
        }
        return h_t, c_t, diagnostics

    def forward(
        self,
        x_t: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_t, c_t, _ = self._forward_impl(x_t, state)
        return h_t, c_t

    def forward_with_diagnostics(
        self,
        x_t: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
    ):
        """QA/debug method; production callers can use forward()."""
        return self._forward_impl(x_t, state)


__all__ = ["QLSTMCell"]
