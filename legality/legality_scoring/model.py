from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


@dataclass
class ModelConfig:
    vocab_size: int
    embedding_dim: int = 128
    hidden_size: int = 128
    num_layers: int = 1
    dropout: float = 0.1
    pad_id: int = 0


class BiGRUPrior(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(
            config.vocab_size, config.embedding_dim, padding_idx=config.pad_id
        )
        self.dropout = nn.Dropout(config.dropout)
        self.gru = nn.GRU(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.output = nn.Linear(config.hidden_size * 2, config.vocab_size)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:

        embedded = self.dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_output, _ = self.gru(packed)
        outputs, _ = pad_packed_sequence(
            packed_output, batch_first=True, total_length=input_ids.size(1)
        )

        forward_out = outputs[:, :, : self.config.hidden_size]
        backward_out = outputs[:, :, self.config.hidden_size :]

        forward_context = torch.zeros_like(forward_out)
        backward_context = torch.zeros_like(backward_out)
        forward_context[:, 1:, :] = forward_out[:, :-1, :]
        backward_context[:, :-1, :] = backward_out[:, 1:, :]

        context = torch.cat([forward_context, backward_context], dim=-1)
        logits = self.output(self.dropout(context))
        return logits

    @torch.no_grad()
    def predict_proba(
        self, input_ids: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:

        logits = self.forward(input_ids, lengths)
        return torch.softmax(logits, dim=-1)
