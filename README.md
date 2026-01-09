# JZ-Glyph

This repository provides **temporary code and representative data samples** for the ARR January submission associated with the paper:

> **Zero-shot Jianzi Recognition as Structured Visual Information Extraction in Open Compositional Symbolic System**

For review purposes only, we release a limited subset of data and code sufficient to illustrate the task formulation, data format, evaluation protocol, and the proposed legality-aware inference module. The full dataset and complete data generation pipelines will be made publicly available upon paper acceptance.



## Overview

JZ-Glyph studies **zero-shot Jianzi recognition** as a structured visual information extraction problem, where a single Jianzi glyph image is mapped to a **canonical component sequence** under an open and compositional symbolic system.

This repository includes:

- Small-scale representative samples from both datasets
- An evaluation script compatible with VLMs
- The structural legality scoring module



## Repository Structure

```
JZ-Glyph/
├── data/
│   ├── Real-JZ-test-20/        # 20 real-world Jianzi test samples
│   └── Synthetic-JZ-test-20/   # 20 synthetic Jianzi test samples
├── eval/
│   └── evaluate.py             # Evaluation script for recognition results
├── legality/
│   ├── README.md               # Instructions for legality model training and scoring
│   └── ...                     # Structural legality scoring module
└── README.md
```

- **Real-JZ-test-20**: Representative samples from real Jianzi sources.
- **Synthetic-JZ-test-20**: Representative samples generated from the synthetic Jianzi construction pipeline.



## Evaluation

The evaluation script computes sequence-level recognition metrics based on predicted component sequences.

```
python eval/evaluate.py
```



## Structural Legality Scoring

The directory contains the implementation of the **structural legality model**, which assigns legality scores to candidate component sequences and supports inference-time reranking to suppress structurally invalid outputs. Detailed instructions are provided in:

```
legality/README.md
```



## Citation

```
-
```



## Acknowledgement

```
-
```

