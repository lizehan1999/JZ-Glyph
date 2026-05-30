from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import difflib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate single-glyph Jianzi recognition.")
    parser.add_argument("--data", type=Path, default=Path("data/Real-JZ/test.json"))
    parser.add_argument("--image-root", type=Path, default=Path("data/Real-JZ"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--model", default="default")
    parser.add_argument("--api-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--temperature", type=float, default=0.01)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--report-only", action="store_true", help="Recompute metrics from an existing CSV.")
    return parser.parse_args()


def setup_logging(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "evaluation_log.txt"
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8", mode="a"),
            logging.StreamHandler(),
        ],
    )
    for name in ("httpx", "httpcore", "openai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return logging.getLogger(__name__)


def encode_image_to_base64(image_path: Path) -> str | None:
    if not image_path.exists():
        return None
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


def remove_think_content(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if not s2:
        return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def calculate_metrics(prediction: str, ground_truth: str) -> dict[str, Any]:
    pred = prediction.strip()
    gold = ground_truth.strip()
    edit_dist = levenshtein_distance(pred, gold)
    matcher = difflib.SequenceMatcher(None, gold, pred)
    matched_chars = sum(match.size for match in matcher.get_matching_blocks())
    precision = matched_chars / len(pred) if pred else (1.0 if not gold else 0.0)
    recall = matched_chars / len(gold) if gold else (1.0 if not pred else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "is_correct": pred == gold,
        "seq_acc": 1.0 if pred == gold else 0.0,
        "cer": edit_dist / len(gold) if gold else (0.0 if not pred else 1.0),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "edit_dist": edit_dist,
    }


def get_difficulty_level(text: str) -> str:
    length = len(text.strip())
    if length <= 3:
        return "Simple (0-3)"
    if length <= 6:
        return "Medium (4-6)"
    return "Hard (7+)"


def log_aggregated_metrics(results: list[dict[str, Any]], title: str, logger: logging.Logger) -> None:
    if not results:
        logger.info("--- %s (Count: 0) ---", title)
        return
    count = len(results)
    logger.info(
        "\n".join(
            [
                f"--- {title} (Count: {count}) ---",
                f"SeqACC (Exact Match) : {sum(float(r['seq_acc']) for r in results) / count * 100:.2f}%",
                f"Char Precision       : {sum(float(r['precision']) for r in results) / count * 100:.2f}%",
                f"Char Recall          : {sum(float(r['recall']) for r in results) / count * 100:.2f}%",
                f"Char F1 Score        : {sum(float(r['f1']) for r in results) / count * 100:.2f}%",
                f"CER                  : {sum(float(r['cer']) for r in results) / count * 100:.2f}%",
                "-" * 30,
            ]
        )
    )


def generate_report(rows: list[dict[str, Any]], logger: logging.Logger) -> None:
    buckets: dict[str, list[dict[str, Any]]] = {
        "Overall": [],
        "Simple (0-3)": [],
        "Medium (4-6)": [],
        "Hard (7+)": [],
    }
    for row in rows:
        metrics = calculate_metrics(remove_think_content(row["prediction"]), row["ground_truth"])
        difficulty = row.get("difficulty") or get_difficulty_level(row["ground_truth"])
        buckets["Overall"].append(metrics)
        if difficulty in buckets:
            buckets[difficulty].append(metrics)

    logger.info("\n%s\nEVALUATION REPORT\n%s", "=" * 50, "=" * 50)
    for name, items in buckets.items():
        log_aggregated_metrics(items, name, logger)


def run_inference(args: argparse.Namespace, logger: logging.Logger) -> list[dict[str, Any]]:
    from openai import OpenAI

    client = OpenAI(base_url=args.api_url, api_key=args.api_key)
    data_list = json.loads(args.data.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []

    for item in tqdm(data_list):
        raw_user_content = item["messages"][0]["content"]
        ground_truth = item["messages"][1]["content"]
        rel_img_path = item["images"][0]
        full_img_path = args.image_root / rel_img_path
        base64_image = encode_image_to_base64(full_img_path)

        if base64_image is None:
            logger.warning("Image not found: %s", full_img_path)
            prediction = "Error: Image Not Found"
        else:
            text_instruction = raw_user_content.replace("<image>", "").strip()
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                        {"type": "text", "text": text_instruction},
                    ],
                }
            ]
            response = client.chat.completions.create(
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                top_p=0.9,
            )
            prediction = remove_think_content(response.choices[0].message.content)

        metrics = calculate_metrics(prediction, ground_truth)
        rows.append(
            {
                "image_path": rel_img_path,
                "difficulty": get_difficulty_level(ground_truth),
                "instruction": raw_user_content,
                "ground_truth": ground_truth,
                "prediction": prediction,
                **{k: metrics[k] for k in ("seq_acc", "cer", "precision", "recall", "f1", "edit_dist")},
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    logger = setup_logging(args.output_dir)
    csv_path = args.output_dir / "eval_results_detailed.csv"
    logger.info("Started at %s", dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    if args.report_only:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        generate_report(rows, logger)
        return

    rows = run_inference(args, logger)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    generate_report(rows, logger)


if __name__ == "__main__":
    main()
