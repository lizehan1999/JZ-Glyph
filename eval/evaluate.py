import json
import csv
import base64
import os
import difflib
import logging
import datetime
import re
from tqdm import tqdm

API_URL = ""
API_KEY = ""

MODEL = "qwen3vl-8b"

TEST_DATA_PATH = "data/Real-JZ-test-20/test.json"
IMAGE_ROOT_DIR = "data/Real-JZ-test-20"

OUTPUT_DIR = "output_" + MODEL

OUTPUT_CSV_NAME = "eval_results_detailed.csv"
OUTPUT_LOG_NAME = "evaluation_log.txt"

TEMPERATURE = 0.01
MAX_TOKENS = 128

GENERATE_REPORT_ONLY_IF_EXISTS = True


def setup_logging(output_dir, log_filename):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    log_path = os.path.join(output_dir, log_filename)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path, encoding='utf-8', mode='a'),
            logging.StreamHandler()
        ]
    )

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)

    return logging.getLogger()


def encode_image_to_base64(image_path):
    if not os.path.exists(image_path):
        return None
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def remove_think_content(text):
    if not text:
        return ""
    pattern = r'<think>.*?</think>'
    cleaned_text = re.sub(pattern, '', text, flags=re.DOTALL | re.IGNORECASE)
    return cleaned_text.strip()


def levenshtein_distance(s1, s2):
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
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


def calculate_metrics(prediction, ground_truth):
    pred = prediction.strip()
    gold = ground_truth.strip()
    len_pred = len(pred)
    len_gold = len(gold)

    # 1. SeqACC
    is_correct = (pred == gold)
    seq_acc = 1.0 if is_correct else 0.0

    # 2. CER
    edit_dist = levenshtein_distance(pred, gold)
    if len_gold > 0:
        cer = edit_dist / len_gold
    else:
        cer = 0.0 if len_pred == 0 else 1.0

    # 3. Char P/R/F1
    matcher = difflib.SequenceMatcher(None, gold, pred)
    matched_chars = sum(match.size for match in matcher.get_matching_blocks())
    precision = matched_chars / len_pred if len_pred > 0 else (1.0 if len_gold == 0 else 0.0)
    recall = matched_chars / len_gold if len_gold > 0 else (1.0 if len_pred == 0 else 0.0)
    if (precision + recall) > 0:
        f1 = 2 * (precision * recall) / (precision + recall)
    else:
        f1 = 0.0

    return {
        "is_correct": is_correct,
        "seq_acc": seq_acc,
        "cer": cer,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "len_gold": len_gold,
        "edit_dist": edit_dist
    }


def get_difficulty_level(text):
    length = len(text.strip())
    if length <= 3:
        return "Simple (0-3)"
    elif 4 <= length <= 6:
        return "Medium (4-6)"
    else:
        return "Hard (7+)"


def log_aggregated_metrics(results, title, logger):
    if not results:
        logger.info(f"--- {title} (Count: 0) ---")
        logger.info("-" * 30)
        return

    count = len(results)
    try:
        avg_seq_acc = sum(float(r['seq_acc']) for r in results) / count
        avg_cer = sum(float(r['cer']) for r in results) / count
        avg_p = sum(float(r['precision']) for r in results) / count
        avg_r = sum(float(r['recall']) for r in results) / count
        avg_f1 = sum(float(r['f1']) for r in results) / count
    except ValueError as e:
        logger.error(f"Wrong: {e}")
        return

    log_lines = [
        f"--- {title} (Count: {count}) ---",
        f"SeqACC (Exact Match) : {avg_seq_acc * 100:.2f}%",
        f"Char Precision       : {avg_p * 100:.2f}%",
        f"Char Recall          : {avg_r * 100:.2f}%",
        f"Char F1 Score        : {avg_f1 * 100:.2f}%",
        f"CER (Avg Edit Dist)  : {avg_cer * 100:.2f}%",
        "-" * 30
    ]
    logger.info("\n".join(log_lines))


def main():
    logger = setup_logging(OUTPUT_DIR, OUTPUT_LOG_NAME)
    csv_path = os.path.join(OUTPUT_DIR, OUTPUT_CSV_NAME)

    logger.info("=" * 40)
    logger.info(f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"{OUTPUT_DIR}")

    buckets = {
        "Overall": [],
        "Simple (0-3)": [],
        "Medium (4-6)": [],
        "Hard (7+)": []
    }


    if GENERATE_REPORT_ONLY_IF_EXISTS and os.path.exists(csv_path):
        try:
            with open(csv_path, "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                rows = list(reader)

            if not rows:
                return

            recalc_count = 0
            for row in rows:
                raw_pred = row.get('prediction', '')
                ground_truth = row.get('ground_truth', '')

                clean_pred = remove_think_content(raw_pred)

                new_metrics = calculate_metrics(clean_pred, ground_truth)

                recalc_count += 1

                difficulty = row.get('difficulty', '')
                if not difficulty:
                    difficulty = get_difficulty_level(ground_truth)

                buckets["Overall"].append(new_metrics)
                if difficulty in buckets:
                    buckets[difficulty].append(new_metrics)

            generate_final_report(buckets, logger, csv_path)
            return

        except Exception as e:
            logger.error(f"Wrong: {e}")
            return

    logger.info(f"{TEST_DATA_PATH}")
    logger.info(f"{API_URL}")
    logger.info("=" * 40)

    from openai import OpenAI
    client = OpenAI(base_url=API_URL, api_key=API_KEY)

    try:
        with open(TEST_DATA_PATH, "r", encoding="utf-8") as f:
            data_list = json.load(f)
    except Exception as e:
        logger.error(f"Wrong: {e}")
        return

    csv_rows = []

    for item in tqdm(data_list):
        raw_user_content = item["messages"][0]["content"]
        ground_truth = item["messages"][1]["content"]
        rel_img_path = item["images"][0]
        full_img_path = os.path.join(IMAGE_ROOT_DIR, rel_img_path)

        base64_image = encode_image_to_base64(full_img_path)

        prediction = ""
        if base64_image is None:
            prediction = "Error: Image Not Found"
        else:
            try:
                text_instruction = raw_user_content.replace("<image>", "").strip()
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                            {"type": "text", "text": text_instruction}
                        ]
                    }
                ]
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                    top_p=0.9
                )
                raw_pred = response.choices[0].message.content
                prediction = remove_think_content(raw_pred)

            except Exception as e:
                logger.error(f"[API Error] {e}")
                prediction = "Error: API Call Failed"

        metrics = calculate_metrics(prediction, ground_truth)
        difficulty = get_difficulty_level(ground_truth)

        row_data = {
            "image_path": rel_img_path,
            "difficulty": difficulty,
            "instruction": raw_user_content,
            "ground_truth": ground_truth,
            "prediction": prediction,
            "seq_acc": metrics['seq_acc'],
            "cer": metrics['cer'],
            "precision": metrics['precision'],
            "recall": metrics['recall'],
            "f1": metrics['f1'],
            "edit_dist": metrics['edit_dist']
        }
        csv_rows.append(row_data)
        buckets["Overall"].append(metrics)
        buckets[difficulty].append(metrics)

    keys = [
        "image_path", "difficulty", "instruction", "ground_truth", "prediction",
        "seq_acc", "cer", "precision", "recall", "f1", "edit_dist"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(csv_rows)

    generate_final_report(buckets, logger, csv_path)


def generate_final_report(buckets, logger, csv_path):
    logger.info("\n" + "=" * 50)
    logger.info(" EVALUATION REPORT ")
    logger.info("=" * 50)

    if not buckets["Overall"]:
        return

    log_aggregated_metrics(buckets["Overall"], "Overall", logger)
    log_aggregated_metrics(buckets["Simple (0-3)"], "Simple (0-3 chars)", logger)
    log_aggregated_metrics(buckets["Medium (4-6)"], "Medium (4-6 chars)", logger)
    log_aggregated_metrics(buckets["Hard (7+)"], "Hard (7+ chars)", logger)

    logger.info(f"{csv_path}")
    logger.info(f"{os.path.join(OUTPUT_DIR, OUTPUT_LOG_NAME)}")


if __name__ == "__main__":
    main()
