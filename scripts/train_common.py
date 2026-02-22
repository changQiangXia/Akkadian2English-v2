#!/usr/bin/env python3
"""
Shared utilities for offline ByT5 finetuning and evaluation.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import random
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import ByT5Tokenizer, T5ForConditionalGeneration, get_linear_schedule_with_warmup


BASE_DIR = Path(__file__).resolve().parents[1]
BASE_MODEL_PATH = str(BASE_DIR / "model" / "processed" / "archive" / "byt5-akkadian-optimized-34x")
DEFAULT_PROMPT_PREFIX = "translate Akkadian to English: "


def set_offline_env() -> None:
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def utc_timestamp() -> str:
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logger(output_dir: Path, name: str) -> Tuple[logging.Logger, Path]:
    ensure_dir(output_dir)
    ts = utc_timestamp()
    log_file = output_dir / f"{name}_{ts}.log"
    logger = logging.getLogger(f"{name}_{ts}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for h in list(logger.handlers):
        logger.removeHandler(h)

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger, log_file


def read_parallel_csv(path: Path, src_col: str = "transliteration", tgt_col: str = "translation") -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            src = (row.get(src_col) or "").strip()
            tgt = (row.get(tgt_col) or "").strip()
            if not src or not tgt:
                continue
            rows.append({"id": row.get("oare_id") or row.get("sample_id") or f"row-{i+1}", "src": src, "tgt": tgt})
    return rows


def write_json(path: Path, payload: Dict[str, object]) -> None:
    ensure_dir(path.parent)
    def _to_jsonable(obj):
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, dict):
            return {str(k): _to_jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_to_jsonable(x) for x in obj]
        if isinstance(obj, set):
            return [_to_jsonable(x) for x in sorted(obj, key=lambda x: str(x))]
        return obj

    with path.open("w", encoding="utf-8") as f:
        json.dump(_to_jsonable(payload), f, ensure_ascii=False, indent=2)


def append_jsonl(path: Path, payload: Dict[str, object]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def append_csv(path: Path, row: Dict[str, object], ordered_fields: Sequence[str]) -> None:
    ensure_dir(path.parent)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ordered_fields))
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in ordered_fields})


def split_train_valid(rows: Sequence[Dict[str, str]], valid_ratio: float, seed: int) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    rows = list(rows)
    rnd = random.Random(seed)
    rnd.shuffle(rows)
    valid_size = max(1, int(len(rows) * valid_ratio))
    valid_rows = rows[:valid_size]
    train_rows = rows[valid_size:]
    return train_rows, valid_rows


def build_weighted_mix(
    official_rows: Sequence[Dict[str, str]],
    new_rows: Sequence[Dict[str, str]],
    new_ratio: float,
    seed: int,
    target_total: int | None = None,
) -> List[Dict[str, str]]:
    if not (0.01 <= new_ratio <= 0.99):
        raise ValueError("new_ratio must be in [0.01, 0.99]")
    rnd = random.Random(seed)
    official_rows = list(official_rows)
    new_rows = list(new_rows)
    if not official_rows or not new_rows:
        return new_rows + official_rows
    total = target_total if target_total is not None else (len(official_rows) + len(new_rows))
    want_new = int(total * new_ratio)
    want_off = max(1, total - want_new)
    want_new = max(1, want_new)
    sampled_new = [rnd.choice(new_rows) for _ in range(want_new)]
    sampled_off = [rnd.choice(official_rows) for _ in range(want_off)]
    mixed = sampled_new + sampled_off
    rnd.shuffle(mixed)
    return mixed


class ParallelTextDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, str]]):
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        return self.rows[idx]


def build_collate_fn(
    tokenizer: ByT5Tokenizer,
    max_source_length: int,
    max_target_length: int,
    prompt_prefix: str = DEFAULT_PROMPT_PREFIX,
):
    def _collate(batch: Sequence[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        src_texts = [prompt_prefix + x["src"] for x in batch]
        tgt_texts = [x["tgt"] for x in batch]
        model_inputs = tokenizer(
            src_texts,
            max_length=max_source_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        try:
            labels = tokenizer(
                text_target=tgt_texts,
                max_length=max_target_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
        except TypeError:
            with tokenizer.as_target_tokenizer():
                labels = tokenizer(
                    tgt_texts,
                    max_length=max_target_length,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                )
        label_ids = labels["input_ids"]
        label_ids[label_ids == tokenizer.pad_token_id] = -100
        model_inputs["labels"] = label_ids
        return model_inputs

    return _collate


def load_tokenizer_and_model(model_path: str, device: torch.device) -> Tuple[ByT5Tokenizer, T5ForConditionalGeneration]:
    set_offline_env()
    tokenizer = ByT5Tokenizer.from_pretrained(model_path, local_files_only=True)
    model = T5ForConditionalGeneration.from_pretrained(model_path, local_files_only=True)
    model.to(device)
    return tokenizer, model


def get_gpu_memory_gb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    mem = torch.cuda.max_memory_allocated(device=device) / (1024 ** 3)
    return float(mem)


def ngrams(tokens: Sequence[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(references: Sequence[str], hypotheses: Sequence[str], max_order: int = 4, smooth: bool = True) -> float:
    if not references or not hypotheses or len(references) != len(hypotheses):
        return 0.0
    matches_by_order = [0] * max_order
    possible_by_order = [0] * max_order
    ref_length = 0
    hyp_length = 0

    for ref, hyp in zip(references, hypotheses):
        ref_tokens = ref.split()
        hyp_tokens = hyp.split()
        ref_length += len(ref_tokens)
        hyp_length += len(hyp_tokens)
        for n in range(1, max_order + 1):
            ref_counts = ngrams(ref_tokens, n)
            hyp_counts = ngrams(hyp_tokens, n)
            overlap = hyp_counts & ref_counts
            matches_by_order[n - 1] += sum(overlap.values())
            possible_by_order[n - 1] += max(0, len(hyp_tokens) - n + 1)

    precisions = [0.0] * max_order
    for i in range(max_order):
        if smooth:
            precisions[i] = (matches_by_order[i] + 1.0) / (possible_by_order[i] + 1.0)
        elif possible_by_order[i] > 0:
            precisions[i] = matches_by_order[i] / possible_by_order[i]
        else:
            precisions[i] = 0.0

    if min(precisions) <= 0:
        geo_mean = 0.0
    else:
        geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_order)

    if hyp_length == 0:
        return 0.0
    bp = 1.0 if hyp_length > ref_length else math.exp(1.0 - ref_length / max(hyp_length, 1))
    return 100.0 * bp * geo_mean


def char_ngrams(text: str, n: int) -> Counter:
    if len(text) < n:
        return Counter([text]) if text else Counter()
    return Counter(text[i : i + n] for i in range(len(text) - n + 1))


def corpus_chrfpp(
    references: Sequence[str],
    hypotheses: Sequence[str],
    char_order: int = 6,
    word_order: int = 2,
    beta: float = 2.0,
) -> float:
    if not references or not hypotheses or len(references) != len(hypotheses):
        return 0.0

    char_f_scores: List[float] = []
    for n in range(1, char_order + 1):
        match = 0
        hyp_total = 0
        ref_total = 0
        for ref, hyp in zip(references, hypotheses):
            ref_ng = char_ngrams(ref, n)
            hyp_ng = char_ngrams(hyp, n)
            match += sum((ref_ng & hyp_ng).values())
            hyp_total += sum(hyp_ng.values())
            ref_total += sum(ref_ng.values())
        p = match / max(hyp_total, 1)
        r = match / max(ref_total, 1)
        denom = (beta ** 2) * p + r
        f = ((1 + beta ** 2) * p * r / denom) if denom > 0 else 0.0
        char_f_scores.append(f)

    word_f_scores: List[float] = []
    for n in range(1, word_order + 1):
        match = 0
        hyp_total = 0
        ref_total = 0
        for ref, hyp in zip(references, hypotheses):
            ref_ng = ngrams(ref.split(), n)
            hyp_ng = ngrams(hyp.split(), n)
            match += sum((ref_ng & hyp_ng).values())
            hyp_total += sum(hyp_ng.values())
            ref_total += sum(ref_ng.values())
        p = match / max(hyp_total, 1)
        r = match / max(ref_total, 1)
        denom = (beta ** 2) * p + r
        f = ((1 + beta ** 2) * p * r / denom) if denom > 0 else 0.0
        word_f_scores.append(f)

    score = (sum(char_f_scores) + sum(word_f_scores)) / max(1, len(char_f_scores) + len(word_f_scores))
    return 100.0 * score


def geometric_mean_score(bleu: float, chrfpp: float) -> float:
    return math.sqrt(max(0.0, bleu) * max(0.0, chrfpp))


@dataclass
class EvalResult:
    val_loss: float
    bleu: float
    chrfpp: float
    geom_mean: float
    sample_count: int


def evaluate_generation(
    model: T5ForConditionalGeneration,
    tokenizer: ByT5Tokenizer,
    rows: Sequence[Dict[str, str]],
    device: torch.device,
    max_source_length: int,
    max_target_length: int,
    batch_size: int,
    prompt_prefix: str = DEFAULT_PROMPT_PREFIX,
    eval_max_samples: int = 400,
    num_beams: int = 4,
) -> EvalResult:
    eval_rows = list(rows[:eval_max_samples])
    if not eval_rows:
        return EvalResult(val_loss=0.0, bleu=0.0, chrfpp=0.0, geom_mean=0.0, sample_count=0)

    dataset = ParallelTextDataset(eval_rows)
    collate_fn = build_collate_fn(
        tokenizer=tokenizer,
        max_source_length=max_source_length,
        max_target_length=max_target_length,
        prompt_prefix=prompt_prefix,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model.eval()
    losses: List[float] = []
    preds: List[str] = []
    refs: List[str] = [r["tgt"] for r in eval_rows]

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            if torch.isfinite(outputs.loss):
                losses.append(float(outputs.loss.detach().cpu().item()))

            gen_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_target_length,
                num_beams=num_beams,
                early_stopping=True,
            )
            decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            preds.extend([x.strip() for x in decoded])

    bleu = corpus_bleu(refs, preds)
    chrfpp = corpus_chrfpp(refs, preds)
    gm = geometric_mean_score(bleu, chrfpp)
    val_loss = float(sum(losses) / max(1, len(losses)))
    return EvalResult(val_loss=val_loss, bleu=bleu, chrfpp=chrfpp, geom_mean=gm, sample_count=len(eval_rows))


def save_checkpoint(model: T5ForConditionalGeneration, tokenizer: ByT5Tokenizer, out_dir: Path) -> None:
    ensure_dir(out_dir)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)


def optimizer_and_scheduler(
    model: T5ForConditionalGeneration,
    total_train_steps: int,
    warmup_ratio: float,
    learning_rate: float,
    weight_decay: float,
    eps: float,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        eps=eps,
    )
    warmup_steps = int(total_train_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_train_steps,
    )
    return optimizer, scheduler


def has_finite_loss(loss: torch.Tensor) -> bool:
    return bool(torch.isfinite(loss).all().item())


def format_lr(optimizer: torch.optim.Optimizer) -> float:
    for group in optimizer.param_groups:
        return float(group.get("lr", 0.0))
    return 0.0


def reduce_learning_rate(optimizer: torch.optim.Optimizer, factor: float, min_lr: float) -> float:
    new_lr = min_lr
    for group in optimizer.param_groups:
        old = float(group.get("lr", 0.0))
        updated = max(min_lr, old * factor)
        group["lr"] = updated
        new_lr = updated
    return new_lr
