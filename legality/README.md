# Legality-guided Correction Module

This project implements a lightweight grammar-aware legality scorer for Jianzi Pu sequences using a Bi-GRU. The scorer estimates token-level surprisal on authentic reduction scores and flags unlikely combinations as anomalies.

## Data
All training sequences come from the assistant messages in `data/train.json`. Each phrase is tokenized at the character level.

## Training
```bash
python -m legality_scoring.train --data data/train.json --epochs 20 --batch-size 256 --embedding-dim 128 --hidden-size 128 --dropout 0.1 --lr 1e-3 --val-ratio 0.1 --save-path artifacts/structural_prior.pt
```

## Scoring
```bash
python -m legality_scoring.score --checkpoint artifacts/structural_prior.pt --sequence "散打摘" --threshold 0.05
```

Or evaluate a few entries directly from the dataset:

```bash
python -m legality_scoring.evaluate_predictions --checkpoint artifacts/structural_prior.pt --inputs output/eval_results_detailed.csv  --output output/llm_legality_scores.json --low-prob-threshold 0.05
```

Tokens with probabilities below the threshold are marked as potential structural anomalies.
