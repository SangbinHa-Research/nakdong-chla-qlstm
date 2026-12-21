"""Configurable DeepLSTM for M1; Stage 7 uses only a diagnostic configuration."""
from __future__ import annotations

import torch
from torch import nn


class DeepLSTM(nn.Module):
    def __init__(self, input_dim: int = 6, hidden_dim: int = 32,
                 num_layers: int = 2, dropout: float = 0.1, output_dim: int = 1):
        super().__init__()
        if input_dim != 6 or hidden_dim < 1 or num_layers < 2 or not 0 <= dropout < 1 or output_dim != 1:
            raise ValueError("Invalid M1 DeepLSTM shape/architecture")
        # Explicit inter-layer dropout uses PyTorch's captured CUDA RNG state.
        # cuDNN's fused multi-layer dropout can keep a separate internal state,
        # making exact interruption/replay diverge despite restored torch RNG.
        self.layers = nn.ModuleList([
            nn.LSTM(input_size=input_dim if layer == 0 else hidden_dim,
                    hidden_size=hidden_dim, num_layers=1, batch_first=True)
            for layer in range(num_layers)
        ])
        self.inter_layer_dropout = nn.Dropout(dropout)
        self.readout = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (24, 6):
            raise ValueError("M1 requires [B,24,6]")
        sequence = x
        for layer_index, layer in enumerate(self.layers):
            sequence, _ = layer(sequence)
            if layer_index + 1 < len(self.layers):
                sequence = self.inter_layer_dropout(sequence)
        return self.readout(sequence[:, -1, :])
