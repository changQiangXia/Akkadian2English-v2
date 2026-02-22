#!/usr/bin/env python3
"""
Stage-2 anchor finetuning on official train set.

Expected usage:
- Start from Stage-1 checkpoint.
- Train on official train to recover anchor distribution.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from train_common import (
    BASE_DIR,
    BASE_MODEL_PATH,
    DEFAULT_PROMPT_PREFIX,
    ParallelTextDataset,
    append_csv,
    append_jsonl,
    build_collate_fn,
    build_weighted_mix,
    ensure_dir,
    evaluate_generation,
    format_lr,
    get_gpu_memory_gb,
    has_finite_loss,
    load_tokenizer_and_model,
    optimizer_and_scheduler,
    read_parallel_csv,
    reduce_learning_rate,
    save_checkpoint,
    set_offline_env,
    set_seed,
    setup_logger,
    split_train_valid,
    utc_timestamp,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage-2 anchor training on official data.")
    parser.add_argument("--stage1_checkpoint", type=str, default="", help="Path to Stage-1 checkpoint directory.")
    parser.add_argument("--fallback_model_path", type=str, default=BASE_MODEL_PATH)
    parser.add_argument(
        "--official_train_csv",
        type=Path,
        default=BASE_DIR / "official_data" / "deep-past-initiative-machine-translation" / "train.csv",
    )
    parser.add_argument("--replay_new_csv", type=Path, default=BASE_DIR / "artifacts" / "new_data_clean.csv")
    parser.add_argument("--replay_ratio", type=float, default=0.0, help="Optional small replay ratio from new data (e.g. 0.1).")
    parser.add_argument("--output_root", type=Path, default=BASE_DIR / "outputs" / "stage2")
    parser.add_argument("--run_name", type=str, default="")

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--adam_eps", type=float, default=1e-8)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--max_source_length", type=int, default=512)
    parser.add_argument("--max_target_length", type=int, default=512)
    parser.add_argument("--valid_ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--num_workers", type=int, default=2)

    parser.add_argument("--log_every_steps", type=int, default=20)
    parser.add_argument("--eval_every_steps", type=int, default=120)
    parser.add_argument("--save_every_steps", type=int, default=240)
    parser.add_argument("--eval_max_samples", type=int, default=400)
    parser.add_argument("--eval_num_beams", type=int, default=4)

    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--max_consecutive_anomalies", type=int, default=3)
    parser.add_argument("--lr_decay_on_anomaly", type=float, default=0.5)
    parser.add_argument("--min_lr", type=float, default=5e-7)
    parser.add_argument("--oom_skip_limit", type=int, default=50)
    parser.add_argument("--use_bf16", action="store_true", default=False)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=False)
    return parser.parse_args()


def select_anchor_rows(args: argparse.Namespace, logger) -> List[Dict[str, str]]:
    official_rows = read_parallel_csv(args.official_train_csv)
    if args.replay_ratio <= 0.0:
        logger.info("Anchor mode: official-only | rows=%d", len(official_rows))
        return official_rows

    replay_rows = read_parallel_csv(args.replay_new_csv) if args.replay_new_csv.exists() else []
    if not replay_rows:
        logger.warning("Replay requested but replay_new_csv not found or empty. Fallback to official-only.")
        return official_rows

    replay_ratio = min(max(args.replay_ratio, 0.01), 0.45)
    mixed = build_weighted_mix(
        official_rows=official_rows,
        new_rows=replay_rows,
        new_ratio=replay_ratio,
        seed=args.seed,
        target_total=len(official_rows),
    )
    logger.info(
        "Anchor mode: official+replay | official=%d replay=%d replay_ratio=%.3f mixed=%d",
        len(official_rows),
        len(replay_rows),
        replay_ratio,
        len(mixed),
    )
    return mixed


def main() -> None:
    args = parse_args()
    set_offline_env()
    set_seed(args.seed)

    run_tag = args.run_name.strip() or f"stage2_{utc_timestamp()}"
    run_dir = ensure_dir(args.output_root / run_tag)
    logger, log_file = setup_logger(run_dir, "train_stage2")
    metrics_dir = ensure_dir(run_dir / "metrics")
    ckpt_dir = ensure_dir(run_dir / "checkpoints")
    eval_jsonl = metrics_dir / "eval_metrics.jsonl"
    eval_csv = metrics_dir / "eval_metrics.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(args.use_bf16 and device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    start_model = args.stage1_checkpoint.strip() if args.stage1_checkpoint.strip() else args.fallback_model_path
    logger.info("Run directory: %s", run_dir)
    logger.info("Start model path: %s", start_model)
    logger.info("Device: %s | BF16: %s", device, use_bf16)
    logger.info("Log file: %s", log_file)

    train_pool = select_anchor_rows(args, logger)
    train_rows, valid_rows = split_train_valid(train_pool, valid_ratio=args.valid_ratio, seed=args.seed)
    logger.info("Train rows: %d | Eval rows: %d", len(train_rows), len(valid_rows))

    tokenizer, model = load_tokenizer_and_model(start_model, device=device)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled.")

    train_loader = DataLoader(
        ParallelTextDataset(train_rows),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=build_collate_fn(
            tokenizer=tokenizer,
            max_source_length=args.max_source_length,
            max_target_length=args.max_target_length,
            prompt_prefix=DEFAULT_PROMPT_PREFIX,
        ),
        drop_last=False,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, args.grad_accum_steps)))
    total_steps = steps_per_epoch * args.epochs
    optimizer, scheduler = optimizer_and_scheduler(
        model=model,
        total_train_steps=total_steps,
        warmup_ratio=args.warmup_ratio,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        eps=args.adam_eps,
    )

    write_json(
        run_dir / "run_config.json",
        {
            "stage": "stage2",
            "run_tag": run_tag,
            "start_model": start_model,
            "official_train_csv": str(args.official_train_csv),
            "replay_new_csv": str(args.replay_new_csv),
            "replay_ratio": args.replay_ratio,
            "output_dir": str(run_dir),
            "device": str(device),
            "use_bf16": use_bf16,
            "args": vars(args),
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
        },
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)

    global_step = 0
    skipped_batches = 0
    oom_batches = 0
    consecutive_bad = 0
    running_loss = 0.0
    running_updates = 0
    best_geom = -1.0
    best_ckpt_path = ""

    logger.info("Stage-2 training started.")
    for epoch in range(1, args.epochs + 1):
        for batch_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            try:
                use_amp = use_bf16 and device.type == "cuda"
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
            except torch.OutOfMemoryError:
                oom_batches += 1
                skipped_batches += 1
                consecutive_bad += 1
                optimizer.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                logger.warning(
                    "CUDA OOM | epoch=%d batch=%d oom_batches=%d skipped=%d lr=%.8f",
                    epoch,
                    batch_idx,
                    oom_batches,
                    skipped_batches,
                    format_lr(optimizer),
                )
                if oom_batches >= args.oom_skip_limit:
                    raise RuntimeError(
                        f"OOM reached limit ({args.oom_skip_limit}). "
                        "Please reduce --batch_size / --max_source_length / --max_target_length."
                    )
                continue

            if not has_finite_loss(loss):
                skipped_batches += 1
                consecutive_bad += 1
                logger.warning(
                    "Non-finite loss detected | epoch=%d batch=%d skipped=%d consecutive=%d",
                    epoch,
                    batch_idx,
                    skipped_batches,
                    consecutive_bad,
                )
                optimizer.zero_grad(set_to_none=True)
                if consecutive_bad >= args.max_consecutive_anomalies:
                    new_lr = reduce_learning_rate(
                        optimizer=optimizer,
                        factor=args.lr_decay_on_anomaly,
                        min_lr=args.min_lr,
                    )
                    logger.warning("Anomaly fallback triggered. Reduced LR to %.8f", new_lr)
                    consecutive_bad = 0
                continue

            consecutive_bad = 0
            loss = loss / max(1, args.grad_accum_steps)
            loss.backward()

            if batch_idx % args.grad_accum_steps != 0 and batch_idx != len(train_loader):
                continue

            grad_norm = float(clip_grad_norm_(model.parameters(), args.max_grad_norm))
            if not math.isfinite(grad_norm):
                skipped_batches += 1
                consecutive_bad += 1
                logger.warning(
                    "Non-finite grad_norm | epoch=%d batch=%d skipped=%d consecutive=%d",
                    epoch,
                    batch_idx,
                    skipped_batches,
                    consecutive_bad,
                )
                optimizer.zero_grad(set_to_none=True)
                if consecutive_bad >= args.max_consecutive_anomalies:
                    new_lr = reduce_learning_rate(
                        optimizer=optimizer,
                        factor=args.lr_decay_on_anomaly,
                        min_lr=args.min_lr,
                    )
                    logger.warning("Anomaly fallback triggered by grad_norm. Reduced LR to %.8f", new_lr)
                    consecutive_bad = 0
                continue

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            step_loss = float(loss.detach().cpu().item()) * max(1, args.grad_accum_steps)
            running_loss += step_loss
            running_updates += 1

            if global_step % args.log_every_steps == 0:
                avg_loss = running_loss / max(1, running_updates)
                lr = format_lr(optimizer)
                gpu_mem = get_gpu_memory_gb(device)
                logger.info(
                    "epoch=%d step=%d/%d loss=%.6f lr=%.8f grad_norm=%.4f gpu_mem_gb=%.3f skipped=%d",
                    epoch,
                    global_step,
                    total_steps,
                    avg_loss,
                    lr,
                    grad_norm,
                    gpu_mem,
                    skipped_batches,
                )
                running_loss = 0.0
                running_updates = 0

            should_eval = global_step % args.eval_every_steps == 0 or global_step == total_steps
            if should_eval:
                logger.info(
                    "Start eval | step=%d | eval_samples<=%d | beams=%d | this may take a few minutes",
                    global_step,
                    args.eval_max_samples,
                    args.eval_num_beams,
                )
                try:
                    eval_res = evaluate_generation(
                        model=model,
                        tokenizer=tokenizer,
                        rows=valid_rows,
                        device=device,
                        max_source_length=args.max_source_length,
                        max_target_length=args.max_target_length,
                        batch_size=args.eval_batch_size,
                        prompt_prefix=DEFAULT_PROMPT_PREFIX,
                        eval_max_samples=args.eval_max_samples,
                        num_beams=args.eval_num_beams,
                    )
                except torch.OutOfMemoryError:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    smaller_bs = max(1, args.eval_batch_size // 2)
                    logger.warning(
                        "Eval OOM at step=%d, retry with smaller eval_batch_size=%d",
                        global_step,
                        smaller_bs,
                    )
                    eval_res = evaluate_generation(
                        model=model,
                        tokenizer=tokenizer,
                        rows=valid_rows,
                        device=device,
                        max_source_length=args.max_source_length,
                        max_target_length=args.max_target_length,
                        batch_size=smaller_bs,
                        prompt_prefix=DEFAULT_PROMPT_PREFIX,
                        eval_max_samples=args.eval_max_samples,
                        num_beams=args.eval_num_beams,
                    )
                lr = format_lr(optimizer)
                gpu_mem = get_gpu_memory_gb(device)
                row = {
                    "epoch": epoch,
                    "step": global_step,
                    "val_loss": round(eval_res.val_loss, 6),
                    "bleu": round(eval_res.bleu, 4),
                    "chrfpp": round(eval_res.chrfpp, 4),
                    "geom_mean": round(eval_res.geom_mean, 4),
                    "eval_samples": eval_res.sample_count,
                    "lr": lr,
                    "gpu_mem_gb": round(gpu_mem, 3),
                    "skipped_batches": skipped_batches,
                }
                append_jsonl(eval_jsonl, row)
                append_csv(
                    eval_csv,
                    row,
                    ordered_fields=[
                        "epoch",
                        "step",
                        "val_loss",
                        "bleu",
                        "chrfpp",
                        "geom_mean",
                        "eval_samples",
                        "lr",
                        "gpu_mem_gb",
                        "skipped_batches",
                    ],
                )
                logger.info(
                    "[Eval] step=%d val_loss=%.6f BLEU=%.4f chrF++=%.4f GM=%.4f samples=%d",
                    global_step,
                    eval_res.val_loss,
                    eval_res.bleu,
                    eval_res.chrfpp,
                    eval_res.geom_mean,
                    eval_res.sample_count,
                )

                if eval_res.geom_mean > best_geom:
                    best_geom = eval_res.geom_mean
                    best_path = ckpt_dir / f"best_step_{global_step}"
                    save_checkpoint(model, tokenizer, best_path)
                    best_ckpt_path = str(best_path)
                    logger.info("Best checkpoint updated | step=%d | gm=%.4f | path=%s", global_step, best_geom, best_path)

            if global_step % args.save_every_steps == 0:
                save_path = ckpt_dir / f"step_{global_step}"
                save_checkpoint(model, tokenizer, save_path)
                logger.info("Saved checkpoint: %s", save_path)

    final_path = ckpt_dir / "final"
    save_checkpoint(model, tokenizer, final_path)
    logger.info("Saved final checkpoint: %s", final_path)

    if not best_ckpt_path:
        best_ckpt_path = str(final_path)
        best_geom = 0.0

    summary = {
        "stage": "stage2",
        "run_dir": str(run_dir),
        "log_file": str(log_file),
        "metrics_jsonl": str(eval_jsonl),
        "metrics_csv": str(eval_csv),
        "best_checkpoint": best_ckpt_path,
        "final_checkpoint": str(final_path),
        "best_geom_mean": best_geom,
        "total_optimizer_steps": global_step,
        "skipped_batches": skipped_batches,
        "oom_batches": oom_batches,
    }
    write_json(run_dir / "run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
