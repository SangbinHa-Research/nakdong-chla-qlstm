"""Stage09 full sequence QLSTM engine.

Input:
    x: [batch, time, features]

Processing:
    iterate the validated Stage08 QLSTMCell over the time axis,
    retain the hidden sequence and final recurrent state,
    apply a classical prediction head to the final hidden state.

Stage09 does NOT lock final:
- input feature count
- hidden dimension
- qubit count
- circuit depth
- entanglement topology
- forecast horizon
- prediction output dimension
- training hyperparameters
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
from torch import nn

from qlstm_cell import QLSTMCell


class QLSTMEngine(nn.Module):
    """Sequence-level hybrid quantum-classical QLSTM."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_qubits: int,
        circuit_depth: int,
        output_dim: int,
        *,
        entanglement_offsets: Sequence[int],
        encoder_bias: bool = True,
        adapter_bias: bool = True,
        head_bias: bool = True,
        quantum_seed_base: int = 9000,
    ) -> None:
        super().__init__()

        for name, value in {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "n_qubits": n_qubits,
            "circuit_depth": circuit_depth,
            "output_dim": output_dim,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer; got {value!r}")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_qubits = n_qubits
        self.circuit_depth = circuit_depth
        self.output_dim = output_dim
        self.entanglement_offsets = tuple(entanglement_offsets)

        self.cell = QLSTMCell(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            n_qubits=n_qubits,
            circuit_depth=circuit_depth,
            entanglement_offsets=self.entanglement_offsets,
            encoder_bias=encoder_bias,
            adapter_bias=adapter_bias,
            quantum_seed_base=quantum_seed_base,
        )

        # Generic classical head. output_dim is intentionally configurable;
        # Stage09 does not equate it with a final research forecast horizon.
        self.prediction_head = nn.Linear(
            hidden_dim, output_dim, bias=head_bias
        )

    def initial_state(
        self,
        batch_size: int,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cell.initial_state(
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )

    def _validate_sequence(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor")
        if x.ndim != 3:
            raise ValueError(
                f"x must have shape [batch, time, features]; got {tuple(x.shape)}"
            )
        if x.shape[0] <= 0:
            raise ValueError("batch size must be >= 1")
        if x.shape[1] <= 0:
            raise ValueError("sequence length must be >= 1")
        if x.shape[2] != self.input_dim:
            raise ValueError(
                f"feature mismatch: expected input_dim={self.input_dim}, got {x.shape[2]}"
            )
        if not x.is_floating_point():
            raise TypeError("x must be floating-point")

    def _validate_initial_state(
        self,
        x: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        if not isinstance(state, tuple) or len(state) != 2:
            raise TypeError("initial_state must be a tuple (h0, c0)")
        h0, c0 = state
        if not isinstance(h0, torch.Tensor) or not isinstance(c0, torch.Tensor):
            raise TypeError("h0 and c0 must be torch.Tensor objects")
        expected = (x.shape[0], self.hidden_dim)
        if tuple(h0.shape) != expected or tuple(c0.shape) != expected:
            raise ValueError(
                f"initial state shape mismatch: expected {expected}, "
                f"got h0={tuple(h0.shape)}, c0={tuple(c0.shape)}"
            )
        if h0.device != x.device or c0.device != x.device:
            raise ValueError("initial state and input sequence must share a device")
        if h0.dtype != x.dtype or c0.dtype != x.dtype:
            raise ValueError("initial state and input sequence must share a dtype")

    def _forward_impl(
        self,
        x: torch.Tensor,
        initial_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        self._validate_sequence(x)

        if initial_state is None:
            h_t, c_t = self.initial_state(
                x.shape[0], device=x.device, dtype=x.dtype
            )
        else:
            self._validate_initial_state(x, initial_state)
            h_t, c_t = initial_state

        hidden_steps = []
        for t in range(x.shape[1]):
            h_t, c_t = self.cell(x[:, t, :], (h_t, c_t))
            hidden_steps.append(h_t)

        hidden_sequence = torch.stack(hidden_steps, dim=1)
        prediction = self.prediction_head(h_t)

        return prediction, hidden_sequence, (h_t, c_t)

    def forward(
        self,
        x: torch.Tensor,
        initial_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        prediction, _, _ = self._forward_impl(x, initial_state)
        return prediction

    def forward_with_sequence(
        self,
        x: torch.Tensor,
        initial_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        """QA/analysis interface returning prediction, hidden sequence, final state."""
        return self._forward_impl(x, initial_state)


__all__ = ["QLSTMEngine"]
