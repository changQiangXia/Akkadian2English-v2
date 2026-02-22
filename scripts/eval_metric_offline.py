#!/usr/bin/env python3
"""
Offline evaluation script for BLEU / chrF++ / geometric mean.

Two modes:
1) score existing predictions:
   --ref_csv ... --pred_csv ...
2) generate + score:
   --model_path ... --input_csv ...
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from train_common import (
    BASE_DIR,
    BASE_MODEL_PATH,
    DEFAULT_PROMPT_PREFIX,
    append_csv,
    corpus_bleu,
    corpus_chrfpp,
    geometric_mean_score,
    load_tokenizer_and_model,
    set_offline_env,
    setup_logger,
    utc_timestamp,
    write_json,
)


class InputOnlyDataset(Dataset):
    def __init__(self, rows: List[Dict[str, str]], src_col: str, id_col: str):
        self.rows = rows
        self.src_col = src_col
        self.id_col = id_col

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        row = self.rows[idx]
        return {"id": row.get(self.id_col, f"row-{idx+1}"), "src": row.get(self.src_col, "")}


def read_csv(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: (v if v is not None else "") for k, v in row.items()})
    return rows


def split_rows(rows: List[Dict[str, str]], valid_ratio: float, seed: int) -> List[Dict[str, str]]:
    if valid_ratio <= 0 or valid_ratio >= 1:
        return rows
    copied = list(rows)
    rnd = random.Random(seed)
    rnd.shuffle(copied)
    valid_size = max(1, int(len(copied) * valid_ratio))
    return copied[:valid_size]


def write_predictions(path: Path, rows: List[Dict[str, str]], id_col_name: str = "id") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [id_col_name, "id", "translation"] if id_col_name != "id" else ["id", "translation"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            rid = row.get("id", "")
            if id_col_name == "id":
                writer.writerow({"id": rid, "translation": row.get("translation", "")})
            else:
                writer.writerow(
                    {
                        id_col_name: rid,
                        "id": rid,
                        "translation": row.get("translation", ""),
                    }
                )


def score_from_files(
    ref_rows: List[Dict[str, str]],
    pred_rows: List[Dict[str, str]],
    id_col: str,
    ref_col: str,
    pred_col: str,
) -> Tuple[List[str], List[str], int]:
    pred_id_col = None
    if pred_rows:
        if id_col in pred_rows[0]:
            pred_id_col = id_col
        elif "id" in pred_rows[0]:
            pred_id_col = "id"

    if id_col in ref_rows[0] and pred_id_col is not None:
        pred_map = {r.get(pred_id_col, ""): r.get(pred_col, "") for r in pred_rows}
        refs: List[str] = []
        hyps: List[str] = []
        missing = 0
        for r in ref_rows:
            rid = r[id_col]
            if rid not in pred_map:
                missing += 1
                continue
            refs.append((r.get(ref_col) or "").strip())
            hyps.append((pred_map.get(rid) or "").strip())
        return refs, hyps, missing

    # Fallback: row-order alignment
    n = min(len(ref_rows), len(pred_rows))
    refs = [(ref_rows[i].get(ref_col) or "").strip() for i in range(n)]
    hyps = [(pred_rows[i].get(pred_col) or "").strip() for i in range(n)]
    missing = abs(len(ref_rows) - len(pred_rows))
    return refs, hyps, missing


def generate_predictions(
    model_path: str,
    input_rows: List[Dict[str, str]],
    id_col: str,
    src_col: str,
    batch_size: int,
    max_source_length: int,
    max_new_tokens: int,
    num_beams: int,
) -> List[Dict[str, str]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_tokenizer_and_model(model_path, device=device)
    model.eval()

    dataset = InputOnlyDataset(input_rows, src_col=src_col, id_col=id_col)

    def collate(batch: List[Dict[str, str]]) -> Dict[str, object]:
        ids = [b["id"] for b in batch]
        src = [DEFAULT_PROMPT_PREFIX + b["src"] for b in batch]
        tokenized = tokenizer(
            src,
            max_length=max_source_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        return {"ids": ids, "input_ids": tokenized["input_ids"], "attention_mask": tokenized["attention_mask"]}

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    results: List[Dict[str, str]] = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            gen_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                early_stopping=True,
            )
            preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            for rid, text in zip(batch["ids"], preds):
                results.append({"id": rid, "translation": text.strip()})
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline BLEU/chrF++ evaluation.")
    parser.add_argument("--ref_csv", type=Path, default=None, help="Reference CSV containing translation column.")
    parser.add_argument("--pred_csv", type=Path, default=None, help="Prediction CSV to score directly.")
    parser.add_argument("--input_csv", type=Path, default=None, help="Input CSV for generation mode.")
    parser.add_argument("--model_path", type=str, default="", help="Checkpoint path for generation mode.")
    parser.add_argument("--output_dir", type=Path, default=BASE_DIR / "outputs" / "eval")
    parser.add_argument("--pred_out_csv", type=Path, default=None, help="Optional explicit output path for generated predictions.")
    parser.add_argument("--predict_only", action="store_true", default=False, help="Only generate predictions; skip metric computation.")

    parser.add_argument("--id_col", type=str, default="oare_id")
    parser.add_argument("--src_col", type=str, default="transliteration")
    parser.add_argument("--ref_col", type=str, default="translation")
    parser.add_argument("--pred_col", type=str, default="translation")

    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_source_length", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--split_valid_ratio", type=float, default=0.0, help="If >0, evaluate only a deterministic holdout subset.")
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_offline_env()

    ts = utc_timestamp()
    tag = args.tag.strip() or ts
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger, log_file = setup_logger(args.output_dir, "eval_offline")

    logger.info("Output directory: %s", args.output_dir)
    logger.info("Log file: %s", log_file)

    ref_rows: List[Dict[str, str]] = []
    if args.ref_csv is not None:
        ref_rows = read_csv(args.ref_csv)
        if not ref_rows and not args.predict_only:
            raise ValueError(f"Reference CSV is empty: {args.ref_csv}")
        if args.split_valid_ratio > 0 and ref_rows:
            ref_rows = split_rows(ref_rows, valid_ratio=args.split_valid_ratio, seed=args.split_seed)
            logger.info("Using holdout subset from ref_csv | ratio=%.3f | size=%d", args.split_valid_ratio, len(ref_rows))
    elif not args.predict_only:
        raise ValueError("--ref_csv is required unless --predict_only is enabled.")

    pred_rows: List[Dict[str, str]]
    pred_csv_path: Path

    if args.pred_csv:
        if args.predict_only:
            raise ValueError("--predict_only cannot be used with --pred_csv.")
        pred_rows = read_csv(args.pred_csv)
        pred_csv_path = args.pred_csv
        logger.info("Scoring mode: existing prediction file.")
    else:
        model_path = args.model_path.strip() or BASE_MODEL_PATH
        input_path = args.input_csv if args.input_csv is not None else args.ref_csv
        if input_path is None:
            raise ValueError("Generation mode needs --input_csv (or --ref_csv).")
        input_rows = read_csv(input_path)
        if args.split_valid_ratio > 0 and args.ref_csv is not None and input_path == args.ref_csv and ref_rows:
            # Keep the same subset by id when input and ref are the same file.
            holdout_ids = {r.get(args.id_col, "") for r in ref_rows}
            input_rows = [r for r in input_rows if r.get(args.id_col, "") in holdout_ids]
        logger.info("Generation mode: model=%s input=%s", model_path, input_path)
        pred_rows = generate_predictions(
            model_path=model_path,
            input_rows=input_rows,
            id_col=args.id_col,
            src_col=args.src_col,
            batch_size=args.batch_size,
            max_source_length=args.max_source_length,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
        )
        pred_csv_path = args.pred_out_csv if args.pred_out_csv is not None else (args.output_dir / f"predictions_{tag}.csv")
        write_predictions(pred_csv_path, pred_rows, id_col_name=args.id_col)
        logger.info("Predictions written: %s", pred_csv_path)

    if args.predict_only:
        result = {
            "timestamp": ts,
            "tag": tag,
            "predict_only": True,
            "pred_csv": str(pred_csv_path),
            "generated_samples": len(pred_rows),
            "log_file": str(log_file),
        }
        out_json = args.output_dir / f"predict_result_{tag}.json"
        write_json(out_json, result)
        logger.info("Predict-only done | samples=%d | pred_csv=%s", len(pred_rows), pred_csv_path)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    refs, hyps, missing = score_from_files(
        ref_rows=ref_rows,
        pred_rows=pred_rows,
        id_col=args.id_col,
        ref_col=args.ref_col,
        pred_col=args.pred_col if args.pred_csv else "translation",
    )
    bleu = corpus_bleu(refs, hyps)
    chrfpp = corpus_chrfpp(refs, hyps)
    geom = geometric_mean_score(bleu, chrfpp)

    result = {
        "timestamp": ts,
        "tag": tag,
        "ref_csv": str(args.ref_csv),
        "pred_csv": str(pred_csv_path),
        "evaluated_samples": len(refs),
        "missing_or_unaligned": missing,
        "bleu": round(bleu, 6),
        "chrfpp": round(chrfpp, 6),
        "geom_mean": round(geom, 6),
        "log_file": str(log_file),
    }

    out_json = args.output_dir / f"eval_result_{tag}.json"
    write_json(out_json, result)
    append_csv(
        args.output_dir / "eval_result_history.csv",
        result,
        ordered_fields=[
            "timestamp",
            "tag",
            "ref_csv",
            "pred_csv",
            "evaluated_samples",
            "missing_or_unaligned",
            "bleu",
            "chrfpp",
            "geom_mean",
            "log_file",
        ],
    )

    logger.info(
        "Eval done | samples=%d missing=%d BLEU=%.4f chrF++=%.4f GM=%.4f",
        len(refs),
        missing,
        bleu,
        chrfpp,
        geom,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
