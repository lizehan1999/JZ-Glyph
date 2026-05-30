from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from torch.utils.data import Dataset

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def load_sequences(json_path: Path | str, limit: int | None = None) -> List[str]:
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    sequences: List[str] = []
    for item in data:
        for message in item.get("messages", []):
            if message.get("role") == "assistant":
                sequences.append(message.get("content", ""))
                if limit is not None and len(sequences) >= limit:
                    return sequences
    return sequences


def tokenize_sequence(seq: str) -> List[str]:

    return list(seq.strip())


@dataclass
class Vocabulary:

    stoi: Dict[str, int]
    itos: List[str]
    pad_token: str = PAD_TOKEN
    unk_token: str = UNK_TOKEN

    @classmethod
    def build(cls, sequences: Sequence[str]) -> "Vocabulary":
        tokens: List[str] = []
        for seq in sequences:
            tokens.extend(tokenize_sequence(seq))
        unique = sorted(set(tokens))
        itos = [cls.pad_token, cls.unk_token, *unique]
        stoi = {tok: idx for idx, tok in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.stoi[self.unk_token]

    def encode(self, tokens: Sequence[str]) -> List[int]:
        return [self.stoi.get(tok, self.unk_id) for tok in tokens]

    def decode(self, ids: Sequence[int]) -> List[str]:
        return [self.itos[i] if 0 <= i < len(self.itos) else self.unk_token for i in ids]

    def to_json(self, path: Path | str) -> None:
        with Path(path).open("w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, path: Path | str) -> "Vocabulary":
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(**payload)


class SequenceDataset(Dataset[List[int]]):

    def __init__(self, sequences: Sequence[str], vocab: Vocabulary):
        self.vocab = vocab
        self.encoded: List[List[int]] = [vocab.encode(tokenize_sequence(seq)) for seq in sequences]

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.encoded)

    def __getitem__(self, idx: int) -> List[int]:  # pragma: no cover - trivial
        return self.encoded[idx]


def collate_batch(batch: List[List[int]], pad_id: int) -> Dict[str, torch.Tensor]:

    lengths = torch.tensor([len(seq) for seq in batch], dtype=torch.long)
    max_len = lengths.max().item()
    padded = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    for i, seq in enumerate(batch):
        padded[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return {"input_ids": padded, "lengths": lengths}
