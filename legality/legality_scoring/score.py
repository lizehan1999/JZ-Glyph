from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence

import torch

from .data import Vocabulary, collate_batch, load_sequences, tokenize_sequence
from .model import BiGRUPrior, ModelConfig


@torch.no_grad()
def load_model(checkpoint_path: Path | str) -> tuple[BiGRUPrior, Vocabulary, torch.device]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    vocab = Vocabulary(**checkpoint["vocab"])
    config = ModelConfig(**checkpoint["config"])
    model = BiGRUPrior(config)
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return model, vocab, device


def compute_legality_scores(
    model: BiGRUPrior, vocab: Vocabulary, sequences: Sequence[str], device: torch.device
) -> List[List[tuple[str, float]]]:
    encoded = [vocab.encode(tokenize_sequence(seq)) for seq in sequences]
    batch = collate_batch(encoded, vocab.pad_id)
    input_ids = batch["input_ids"].to(device)
    lengths = batch["lengths"].to(device)
    probs = model.predict_proba(input_ids, lengths)

    scores: List[List[tuple[str, float]]] = []
    for i, seq_ids in enumerate(encoded):
        token_probs = probs[i, torch.arange(len(seq_ids)), seq_ids]
        tokens = vocab.decode(seq_ids)
        scores.append(list(zip(tokens, token_probs.tolist())))
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score sequences with the structural prior")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/structural_prior.pt"))
    parser.add_argument("--sequence", type=str, default=None)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, vocab, device = load_model(args.checkpoint)

    sequences: List[str]
    if args.sequence:
        sequences = [args.sequence]
    elif args.json:
        sequences = load_sequences(args.json, limit=args.limit)
    else:
        raise ValueError("Provide either --sequence or --json")

    scores = compute_legality_scores(model, vocab, sequences, device)
    for seq, token_scores in zip(sequences, scores):
        print(f"Sequence: {seq}")
        for token, prob in token_scores:
            flag = " <== anomalous" if prob < args.threshold else ""
            print(f"  {token}: {prob:.4f}{flag}")
        print()


if __name__ == "__main__":
    main()
