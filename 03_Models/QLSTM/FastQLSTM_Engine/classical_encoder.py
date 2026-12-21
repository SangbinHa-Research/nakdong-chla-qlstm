"""Classical recurrent-input encoder for the Nakdong QLSTM engine.

Stage06 implementation.
Architecture role:
    concat(x_t, h_(t-1)) -> learnable linear projection -> n_qubits latent values

This module intentionally does NOT lock:
- final input feature count,
- final hidden dimension,
- final qubit count,
- final dtype policy.

The study uses six inputs and trains independent weights per forecast horizon.
"""
from __future__ import annotations

import torch
from torch import nn


class ClassicalRecurrentEncoder(nn.Module):
    """Map one recurrent timestep into a qubit-sized latent representation."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_qubits: int,
        *,
        bias: bool = True,
    ) -> None:
        super().__init__()
        for name, value in {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "n_qubits": n_qubits,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer; got {value!r}")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_qubits = n_qubits
        self.projection = nn.Linear(input_dim + hidden_dim, n_qubits, bias=bias)

    @property
    def recurrent_input_dim(self) -> int:
        return self.input_dim + self.hidden_dim

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        if not isinstance(x_t, torch.Tensor) or not isinstance(h_prev, torch.Tensor):
            raise TypeError("x_t and h_prev must be torch.Tensor objects")
        if x_t.ndim != 2 or h_prev.ndim != 2:
            raise ValueError(
                "x_t and h_prev must be rank-2 tensors [batch, features]; "
                f"got {tuple(x_t.shape)} and {tuple(h_prev.shape)}"
            )
        if x_t.shape[0] != h_prev.shape[0]:
            raise ValueError(
                f"Batch mismatch: x_t batch={x_t.shape[0]} vs h_prev batch={h_prev.shape[0]}"
            )
        if x_t.shape[1] != self.input_dim:
            raise ValueError(
                f"x_t feature mismatch: expected {self.input_dim}, got {x_t.shape[1]}"
            )
        if h_prev.shape[1] != self.hidden_dim:
            raise ValueError(
                f"h_prev feature mismatch: expected {self.hidden_dim}, got {h_prev.shape[1]}"
            )
        if x_t.device != h_prev.device:
            raise ValueError(f"Device mismatch: {x_t.device} vs {h_prev.device}")
        if x_t.dtype != h_prev.dtype:
            raise ValueError(f"dtype mismatch: {x_t.dtype} vs {h_prev.dtype}")
        if not x_t.is_floating_point() or not h_prev.is_floating_point():
            raise TypeError("x_t and h_prev must be floating-point tensors")

        recurrent_input = torch.cat((x_t, h_prev), dim=-1)
        return self.projection(recurrent_input)


__all__ = ["ClassicalRecurrentEncoder"]
