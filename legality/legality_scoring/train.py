from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, random_split
from tqdm.auto import tqdm

from .data import Vocabulary, collate_batch, load_sequences, SequenceDataset
from .model import BiGRUPrior, ModelConfig


def split_dataset(dataset: SequenceDataset, val_ratio: float) -> Tuple[SequenceDataset, SequenceDataset]:
    val_size = int(len(dataset) * val_ratio)
    if val_size == 0 and len(dataset) > 1:
        val_size = 1
    train_size = len(dataset) - val_size
    if train_size == 0:
        train_size = 1
        val_size = len(dataset) - train_size
    return random_split(dataset, [train_size, val_size])  


def compute_loss(logits: torch.Tensor, targets: torch.Tensor, pad_id: int) -> torch.Tensor:
    vocab_size = logits.size(-1)
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)
    return loss_fn(logits.view(-1, vocab_size), targets.view(-1))


def train_epoch(model: BiGRUPrior, dataloader: DataLoader, optimizer: Adam, pad_id: int, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    for batch in tqdm(dataloader, desc="train", leave=False):
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        lengths = batch["lengths"].to(device)
        logits = model(input_ids, lengths)
        loss = compute_loss(logits, input_ids, pad_id)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * input_ids.size(0)
    return total_loss / len(dataloader.dataset)


def evaluate(model: BiGRUPrior, dataloader: DataLoader, pad_id: int, device: torch.device) -> float:
    model.eval()
    if len(dataloader.dataset) == 0:
        return float('nan')
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='val', leave=False):
            input_ids = batch['input_ids'].to(device)
            lengths = batch['lengths'].to(device)
            logits = model(input_ids, lengths)
            loss = compute_loss(logits, input_ids, pad_id)
            total_loss += loss.item() * input_ids.size(0)
    return total_loss / len(dataloader.dataset)


def save_checkpoint(model: BiGRUPrior, vocab: Vocabulary, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "config": model.config.__dict__,
        "vocab": vocab.__dict__,
    }
    torch.save(payload, save_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/train.json"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--save-path", type=Path, default=Path("artifacts/structural_prior.pt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sequences = load_sequences(args.data, limit=args.limit)
    vocab = Vocabulary.build(sequences)
    dataset = SequenceDataset(sequences, vocab)
    train_ds, val_ds = split_dataset(dataset, args.val_ratio)

    collate = lambda batch: collate_batch(batch, vocab.pad_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    config = ModelConfig(
        vocab_size=len(vocab.itos),
        embedding_dim=args.embedding_dim,
        hidden_size=args.hidden_size,
        dropout=args.dropout,
        pad_id=vocab.pad_id,
    )
    model = BiGRUPrior(config).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, vocab.pad_id, device)
        val_loss = evaluate(model, val_loader, vocab.pad_id, device)
        perplexity = torch.exp(torch.tensor(val_loss)).item()
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} ppl={perplexity:.2f}")

    save_checkpoint(model, vocab, args.save_path)
    print(f"Saved model to {args.save_path}")


if __name__ == "__main__":
    main()
