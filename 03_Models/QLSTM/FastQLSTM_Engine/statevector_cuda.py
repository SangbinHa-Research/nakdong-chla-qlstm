"""Batched CUDA statevector for the locked QLSTM quantum-gate circuit.

No trainable parameters live here. QuantumGateLayer retains its original
``weights`` parameter and state_dict layout.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch


class BatchedCudaStatevector:
    def __init__(self, n_qubits: int, circuit_depth: int,
                 entanglement_offsets: Sequence[int]) -> None:
        self.n_qubits = n_qubits
        self.circuit_depth = circuit_depth
        self.entanglement_offsets = tuple(entanglement_offsets)
        self._device_cache: dict[torch.device, tuple[torch.Tensor, dict[tuple[int, int], torch.Tensor]]] = {}
        self._wire_orders = []
        for wire in range(n_qubits):
            order = [0] + [i + 1 for i in range(n_qubits) if i != wire] + [wire + 1]
            inverse = [0] * (n_qubits + 1)
            for position, axis in enumerate(order):
                inverse[axis] = position
            self._wire_orders.append((tuple(order), tuple(inverse)))

    def _static_tensors(self, device: torch.device):
        cached = self._device_cache.get(device)
        if cached is not None:
            return cached
        q = self.n_qubits
        basis = torch.arange(1 << q, dtype=torch.long, device=device)
        signs = torch.stack([
            torch.where((basis & (1 << (q - 1 - wire))) == 0, 1.0, -1.0).to(torch.float64)
            for wire in range(q)
        ])
        cnot_indices = {}
        for offset in self.entanglement_offsets:
            for control in range(q):
                target = (control + offset) % q
                if control == target:
                    continue
                control_mask = 1 << (q - 1 - control)
                target_mask = 1 << (q - 1 - target)
                cnot_indices[(control, target)] = torch.where(
                    (basis & control_mask) != 0, basis ^ target_mask, basis)
        cached = (signs, cnot_indices)
        self._device_cache[device] = cached
        return cached

    def _pair(self, state: torch.Tensor, wire: int, a, b, c, d) -> torch.Tensor:
        batch = state.shape[0]
        order, inverse = self._wire_orders[wire]
        moved = state.reshape(batch, *([2] * self.n_qubits)).permute(order).reshape(batch, -1, 2)
        left, right = moved.unbind(-1)
        result = torch.stack((a * left + b * right, c * left + d * right), dim=-1)
        return result.reshape(batch, *([2] * self.n_qubits)).permute(inverse).reshape(batch, -1)

    def _h(self, state: torch.Tensor, wire: int) -> torch.Tensor:
        s = 1.0 / math.sqrt(2.0)
        return self._pair(state, wire, s, s, s, -s)

    def _ry(self, state: torch.Tensor, wire: int, angle: torch.Tensor) -> torch.Tensor:
        cosine = torch.cos(angle / 2.0).reshape(-1, 1)
        sine = torch.sin(angle / 2.0).reshape(-1, 1)
        return self._pair(state, wire, cosine, -sine, sine, cosine)

    def _rz(self, state: torch.Tensor, wire: int, angle: torch.Tensor) -> torch.Tensor:
        first = torch.exp((-0.5j) * angle).reshape(-1, 1)
        second = torch.exp((0.5j) * angle).reshape(-1, 1)
        return self._pair(state, wire, first, 0.0, 0.0, second)

    def __call__(self, latent: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        q = self.n_qubits
        batch = latent.shape[0]
        signs, cnot_indices = self._static_tensors(latent.device)
        z = latent.to(torch.float64)
        w = weights.to(torch.float64)
        state = torch.zeros(batch, 1 << q, device=latent.device, dtype=torch.complex128)
        state[:, 0] = 1.0

        for wire in range(q):
            state = self._h(state, wire)
            state = self._ry(state, wire, torch.atan(z[:, wire]))
            state = self._rz(state, wire, torch.atan(z[:, wire] ** 2))

        for depth in range(self.circuit_depth):
            for offset in self.entanglement_offsets:
                for control in range(q):
                    target = (control + offset) % q
                    if control != target:
                        state = state.index_select(1, cnot_indices[(control, target)])
            for wire in range(q):
                phi, theta, omega = w[depth, wire].unbind()
                state = self._rz(state, wire, phi)
                state = self._ry(state, wire, theta)
                state = self._rz(state, wire, omega)

        probabilities = (state.conj() * state).real
        expectations = probabilities @ signs.transpose(0, 1)
        # Match the observed lightning.gpu result dtype before the public
        # QuantumGateLayer returns to the caller's requested dtype.
        return expectations.to(torch.float32).to(latent.dtype)


class FourGateCudaStatevector(BatchedCudaStatevector):
    """Evaluate four independent VQCs on a [4, B, 2**Q] state.

    The shared encoder circuit is evaluated once; each gate then has its own
    state and trainable rotations. ``weights`` must have shape [4, D, Q, 3].
    This object has no parameters, so the four QuantumGateLayer state_dict
    entries and their independent autograd paths remain unchanged.
    """

    def __call__(self, latent: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        q = self.n_qubits
        batch = latent.shape[0]
        signs, cnot_indices = self._static_tensors(latent.device)
        z = latent.to(torch.float64)
        w = weights.to(torch.float64)
        base = torch.zeros(batch, 1 << q, device=latent.device, dtype=torch.complex128)
        base[:, 0] = 1.0

        for wire in range(q):
            base = self._h(base, wire)
            base = self._ry(base, wire, torch.atan(z[:, wire]))
            base = self._rz(base, wire, torch.atan(z[:, wire] ** 2))

        state = base.unsqueeze(0).expand(4, -1, -1).clone()
        for depth in range(self.circuit_depth):
            for offset in self.entanglement_offsets:
                for control in range(q):
                    target = (control + offset) % q
                    if control != target:
                        state = state.index_select(2, cnot_indices[(control, target)])
            for wire in range(q):
                phi, theta, omega = w[:, depth, wire].unbind(-1)
                flat = state.reshape(4 * batch, -1)
                phi = phi[:, None].expand(-1, batch).reshape(-1)
                theta = theta[:, None].expand(-1, batch).reshape(-1)
                omega = omega[:, None].expand(-1, batch).reshape(-1)
                flat = self._rz(flat, wire, phi)
                flat = self._ry(flat, wire, theta)
                state = self._rz(flat, wire, omega).reshape(4, batch, -1)

        probabilities = (state.conj() * state).real
        expectations = probabilities @ signs.transpose(0, 1)
        return expectations.to(torch.float32).to(latent.dtype)


__all__ = ["BatchedCudaStatevector", "FourGateCudaStatevector"]
