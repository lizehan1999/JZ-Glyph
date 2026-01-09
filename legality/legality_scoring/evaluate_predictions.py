from __future__ import annotations

import argparse
import csv
import difflib
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from .score import compute_legality_scores, load_model


def _is_new_record(line: str) -> bool:

    prefix = line.split(",", 1)[0]
    return prefix == "image_path" or "/" in prefix or prefix.endswith(".jpg")


def _repair_lines(lines: Iterable[str]) -> List[str]:

    repaired: List[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if _is_new_record(line) or not repaired:
            repaired.append(line)
        else:
            repaired[-1] += line
    return repaired


def load_llm_outputs(csv_path: Path | str) -> List[Dict[str, str]]:

    path = Path(csv_path)
    repaired_lines = _repair_lines(path.read_text(encoding="utf-8-sig").splitlines())
    reader = csv.DictReader(repaired_lines)
    return list(reader)


def compute_sequence_metrics(
    token_scores: Sequence[tuple[str, float]], threshold: float
) -> Dict[str, float]:

    probs = [prob for _, prob in token_scores if not math.isnan(prob)]
    if not probs:
        return {
            "token_count": 0,
            "mean_token_prob": math.nan,
            "min_token_prob": math.nan,
            "log_probability": math.nan,
            "avg_log_probability": math.nan,
            "perplexity": math.nan,
            "low_prob_fraction": math.nan,
        }

    token_count = len(probs)
    low_prob_count = sum(prob < threshold for prob in probs)
    log_probability = sum(math.log(max(prob, 1e-12)) for prob in probs)
    avg_log_probability = log_probability / token_count
    return {
        "token_count": token_count,
        "mean_token_prob": sum(probs) / token_count,
        "min_token_prob": min(probs),
        "log_probability": log_probability,
        "avg_log_probability": avg_log_probability,
        "perplexity": math.exp(-avg_log_probability),
        "low_prob_fraction": low_prob_count / token_count,
    }


def _levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return _levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def _compute_text_metrics(prediction: str, ground_truth: str) -> Dict[str, float]:
    pred = (prediction or "").strip()
    gold = (ground_truth or "").strip()

    len_pred = len(pred)
    len_gold = len(gold)

    is_correct = pred == gold
    seq_acc = 1.0 if is_correct else 0.0

    edit_dist = _levenshtein_distance(pred, gold)
    cer = (edit_dist / len_gold) if len_gold else (0.0 if len_pred == 0 else 1.0)

    matcher = difflib.SequenceMatcher(None, gold, pred)
    matched_chars = sum(match.size for match in matcher.get_matching_blocks())
    precision = matched_chars / len_pred if len_pred else (1.0 if len_gold == 0 else 0.0)
    recall = matched_chars / len_gold if len_gold else (1.0 if len_pred == 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "seq_acc": seq_acc,
        "cer": cer,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _average_text_metrics(metrics: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not metrics:
        return {"seq_acc": math.nan, "cer": math.nan, "precision": math.nan, "recall": math.nan, "f1": math.nan}

    count = len(metrics)
    sums = {k: 0.0 for k in metrics[0].keys()}
    for metric in metrics:
        for key, value in metric.items():
            sums[key] += float(value)
    return {key: value / count for key, value in sums.items()}


def _log_text_metrics(logger: logging.Logger, title: str, metrics: Dict[str, float], count: int) -> None:
    logger.info("--- %s (Count: %d) ---", title, count)
    if count == 0:
        logger.info("No data available")
        return
    logger.info("SeqACC (Exact Match): %.2f%%", metrics["seq_acc"] * 100)
    logger.info("Char Precision      : %.2f%%", metrics["precision"] * 100)
    logger.info("Char Recall         : %.2f%%", metrics["recall"] * 100)
    logger.info("Char F1 Score       : %.2f%%", metrics["f1"] * 100)
    logger.info("CER (Avg Edit Dist) : %.2f%%", metrics["cer"] * 100)
    logger.info("------------------------------")


@dataclass
class SequenceAnalysis:

    csv_row: Dict[str, str | float | int | bool]
    json_row: Dict[str, object]
    has_anomaly: bool
    token_count: int
    anomaly_count: int
    text_metrics: Dict[str, float]


def _setup_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("legality_scoring.evaluate")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def _compute_tar_sar(token_counts: int, anomalous_tokens: int, sequences: int, sequences_with_anomaly: int) -> Dict[str, float | int]:
    tar = anomalous_tokens / token_counts if token_counts else math.nan
    sar = sequences_with_anomaly / sequences if sequences else math.nan
    return {
        "total_sequences": sequences,
        "total_tokens": token_counts,
        "anomalous_token_count": anomalous_tokens,
        "sequences_with_anomaly": sequences_with_anomaly,
        "tar": tar,
        "sar": sar,
    }


def _write_split_csv(path: Path, rows: Sequence[Dict[str, str | float | int]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class SplitAccumulator:
    tokens: int = 0
    anomalous_tokens: int = 0
    sequences: int = 0
    sequences_with_anomaly: int = 0

    def add(self, token_count: int, anomaly_count: int, has_anomaly: bool) -> None:
        self.tokens += token_count
        self.anomalous_tokens += anomaly_count
        self.sequences += 1
        self.sequences_with_anomaly += int(has_anomaly)


def _analyze_sequence(
    row: Dict[str, str], token_score: Sequence[tuple[str, float]], low_prob_threshold: float
) -> SequenceAnalysis:
    token_data = []
    has_anomaly = False
    sequence_token_count = 0
    sequence_anomaly_count = 0

    for token, prob in token_score:
        is_anomalous = not math.isnan(prob) and prob < low_prob_threshold
        has_anomaly = has_anomaly or is_anomalous
        if not math.isnan(prob):
            sequence_token_count += 1
            if is_anomalous:
                sequence_anomaly_count += 1
        token_data.append({"token": token, "probability": prob, "is_anomalous": is_anomalous})

    token_metrics = compute_sequence_metrics(token_score, low_prob_threshold)
    text_metrics = _compute_text_metrics(row.get("prediction", ""), row.get("ground_truth", ""))

    csv_row = {
        "image_path": row.get("image_path", ""),
        "ground_truth": row.get("ground_truth", ""),
        "prediction": row.get("prediction", ""),
        "has_anomaly": has_anomaly,
        "token_scores": json.dumps(token_data, ensure_ascii=False),
        **token_metrics,
        **{f"text_{k}": v for k, v in text_metrics.items()},
    }
    json_row = {
        "image_path": row.get("image_path", ""),
        "ground_truth": row.get("ground_truth", ""),
        "prediction": row.get("prediction", ""),
        "has_anomaly": has_anomaly,
        "token_scores": token_data,
        "metrics": token_metrics,
        "text_metrics": text_metrics,
    }

    return SequenceAnalysis(
        csv_row=csv_row,
        json_row=json_row,
        has_anomaly=has_anomaly,
        token_count=sequence_token_count,
        anomaly_count=sequence_anomaly_count,
        text_metrics=text_metrics,
    )


def _build_split_metrics(total_sequences: int, split_counts: Dict[str, SplitAccumulator]) -> Dict[str, Dict[str, float | int]]:
    return {
        name: {
            **_compute_tar_sar(values.tokens, values.anomalous_tokens, values.sequences, values.sequences_with_anomaly),
            "proportion": (values.sequences / total_sequences) if total_sequences else math.nan,
        }
        for name, values in split_counts.items()
    }


def score_predictions(
    checkpoint: Path,
    input_csv: Path,
    output_json: Path,
    low_prob_threshold: float = 0.05,
    log_file: Path | None = None,
) -> None:

    logger = _setup_logger(log_file or output_json.with_suffix(".log"))
    logger.info("Loading legality model from %s", checkpoint)
    model, vocab, device = load_model(checkpoint)
    rows = load_llm_outputs(input_csv)
    logger.info("Loaded %d predictions from %s", len(rows), input_csv)

    predictions = [row.get("prediction", "") for row in rows]
    token_scores = compute_legality_scores(model, vocab, predictions, device)

    output_rows: List[Dict[str, str | float | int | bool]] = []
    json_predictions: List[Dict[str, object]] = []
    text_metric_buckets = {"overall": [], "anomalous": [], "clean": []}

    total_tokens = 0
    anomalous_tokens = 0
    sequences_with_anomaly = 0

    split_counts = {"anomalous": SplitAccumulator(), "clean": SplitAccumulator()}

    for row, token_score in zip(rows, token_scores):
        analysis = _analyze_sequence(row, token_score, low_prob_threshold)

        total_tokens += analysis.token_count
        anomalous_tokens += analysis.anomaly_count
        sequences_with_anomaly += int(analysis.has_anomaly)

        split_key = "anomalous" if analysis.has_anomaly else "clean"
        split_counts[split_key].add(analysis.token_count, analysis.anomaly_count, analysis.has_anomaly)

        text_metric_buckets["overall"].append(analysis.text_metrics)
        text_metric_buckets[split_key].append(analysis.text_metrics)

        output_rows.append(analysis.csv_row)
        json_predictions.append(analysis.json_row)

    dataset_metrics = _compute_tar_sar(total_tokens, anomalous_tokens, len(rows), sequences_with_anomaly)
    split_metrics = _build_split_metrics(len(rows), split_counts)

    averaged_text_metrics = {name: _average_text_metrics(metrics) for name, metrics in text_metric_buckets.items()}

    json_report = {
        "threshold": low_prob_threshold,
        "dataset_metrics": dataset_metrics,
        "split_metrics": split_metrics,
        "dataset_text_metrics": {**averaged_text_metrics["overall"], "count": len(text_metric_buckets["overall"])} if rows else {},
        "split_text_metrics": {
            name: {**averaged_text_metrics[name], "count": len(text_metric_buckets[name])}
            for name in text_metric_buckets
        },
        "predictions": json_predictions,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(json_report, ensure_ascii=False, indent=2), encoding="utf-8")

    base_name = output_json.with_suffix("")
    anomalous_csv = base_name.with_name(f"{base_name.name}_anomalous.csv")
    clean_csv = base_name.with_name(f"{base_name.name}_clean.csv")

    anomalous_rows = [row for row in output_rows if row["has_anomaly"]]
    clean_rows = [row for row in output_rows if not row["has_anomaly"]]

    _write_split_csv(anomalous_csv, anomalous_rows)
    _write_split_csv(clean_csv, clean_rows)

    logger.info("Threshold set to %.4f", low_prob_threshold)
    logger.info("Overall metrics: %s", dataset_metrics)
    logger.info("Split metrics: %s", split_metrics)
    _log_text_metrics(logger, "Overall text metrics", averaged_text_metrics["overall"], len(text_metric_buckets["overall"]))
    _log_text_metrics(
        logger,
        "Anomalous split text metrics",
        averaged_text_metrics["anomalous"],
        len(text_metric_buckets["anomalous"]),
    )
    _log_text_metrics(logger, "Clean split text metrics", averaged_text_metrics["clean"], len(text_metric_buckets["clean"]))
    logger.info("Saved JSON report to %s", output_json)
    if anomalous_rows:
        logger.info("Saved anomalous sequences to %s (%.2f%%)", anomalous_csv, 100 * split_metrics["anomalous"]["proportion"])
    if clean_rows:
        logger.info("Saved clean sequences to %s (%.2f%%)", clean_csv, 100 * split_metrics["clean"]["proportion"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        default=Path("output/eval_results_detailed.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/llm_legality_scores.json"),
    )
    parser.add_argument(
        "--low-prob-threshold",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    score_predictions(args.checkpoint, args.inputs, args.output, args.low_prob_threshold, args.log_file)


if __name__ == "__main__":
    main()
