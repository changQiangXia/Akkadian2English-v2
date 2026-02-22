# 增益微调实验与结果记录（Ablation）

- 生成时间: 2026-02-21
- 评估指标: `BLEU`、`chrF++`、`GM=sqrt(BLEU*chrF++)`（micro-average）
- 基座模型（固定）: `model/processed/archive/byt5-akkadian-optimized-34x`

## 统一约定

- 所有脚本默认离线加载（`local_files_only=True` + `TRANSFORMERS_OFFLINE=1`）。
- 日志: 控制台 + 时间戳日志文件（脚本启动后会打印日志路径）。
- 结构化评估结果:
  - 训练期间: `outputs/<exp>/<run>/metrics/eval_metrics.jsonl` 和 `eval_metrics.csv`
  - 独立评估: `outputs/eval/<exp>/eval_result_<tag>.json` 和 `eval_result_history.csv`
- 2026-02-22 口径修正: `eval_metric_offline.py` 已修复 `id` 对齐逻辑；以下最终对比以 `outputs/eval_fix/*` 为准。

## Exp-0 Baseline（不微调）

可直接执行命令:

```bash
python scripts/eval_metric_offline.py \
  --ref_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --model_path model/processed/archive/byt5-akkadian-optimized-34x \
  --id_col oare_id --src_col transliteration --ref_col translation \
  --split_valid_ratio 0.10 --split_seed 2026 \
  --output_dir outputs/eval/exp0 \
  --tag exp0_baseline
```

产物路径:

- `outputs/eval/exp0/eval_result_exp0_baseline.json`
- `outputs/eval/exp0/predictions_exp0_baseline.csv`
- `outputs/eval/exp0/eval_result_history.csv`

日志查看:

```bash
ls -lt outputs/eval/exp0/eval_offline_*.log | head -n 1
tail -f outputs/eval/exp0/eval_offline_*.log
```

下一步判断条件:

- 记录 Exp-0 的 `geom_mean` 作为基线，若后续实验未超过该值则不接受。

## Exp-1 Naive（官方+new_data_clean 直接混训）

可直接执行命令:

```bash
python scripts/train_stage1_newdata.py \
  --mode naive_mix \
  --base_model_path model/processed/archive/byt5-akkadian-optimized-34x \
  --new_data_csv artifacts/new_data_clean.csv \
  --official_train_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --output_root outputs/exp1_naive \
  --epochs 2 --batch_size 8 --grad_accum_steps 2 \
  --learning_rate 2e-5 --warmup_ratio 0.06 \
  --eval_every_steps 120 --log_every_steps 20 \
  --use_bf16
```

产物路径:

- `outputs/exp1_naive/<run>/run_summary.json`
- `outputs/exp1_naive/<run>/metrics/eval_metrics.jsonl`
- `outputs/exp1_naive/<run>/checkpoints/best_step_*`

日志查看:

```bash
ls -lt outputs/exp1_naive/*/train_stage1_*.log | head -n 1
tail -f outputs/exp1_naive/<run>/train_stage1_*.log
```

下一步判断条件:

- 若 Exp-1 的 `geom_mean <= Exp-0`，确认“直接混训是反例”，转入 Exp-2。

## Exp-2 主方案（Stage1 new_data -> Stage2 官方回锚）

### Stage 1

```bash
python scripts/train_stage1_newdata.py \
  --mode stage1 \
  --base_model_path model/processed/archive/byt5-akkadian-optimized-34x \
  --new_data_csv artifacts/new_data_clean.csv \
  --official_train_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --output_root outputs/exp2_stage1 \
  --epochs 2 --batch_size 8 --grad_accum_steps 2 \
  --learning_rate 1.5e-5 --warmup_ratio 0.06 \
  --eval_every_steps 120 --log_every_steps 20 \
  --use_bf16
```

### Stage 2（把 `<STAGE1_BEST_CKPT>` 替换为 Stage1 最佳 ckpt）

```bash
python scripts/train_stage2_anchor.py \
  --stage1_checkpoint <STAGE1_BEST_CKPT> \
  --official_train_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --output_root outputs/exp2_stage2 \
  --epochs 3 --batch_size 8 --grad_accum_steps 2 \
  --learning_rate 1e-5 --warmup_ratio 0.06 \
  --eval_every_steps 80 --log_every_steps 20 \
  --use_bf16
```

产物路径:

- `outputs/exp2_stage1/<run>/run_summary.json`
- `outputs/exp2_stage2/<run>/run_summary.json`
- `outputs/exp2_stage2/<run>/checkpoints/best_step_*`

日志查看:

```bash
tail -f outputs/exp2_stage1/<run>/train_stage1_*.log
tail -f outputs/exp2_stage2/<run>/train_stage2_*.log
```

下一步判断条件:

- 若 Exp-2 的 `geom_mean` 同时高于 Exp-0 和 Exp-1，则作为当前主推方案。

## Exp-3 可选（加权混合对照）

7:3（new:official）:

```bash
python scripts/train_stage1_newdata.py \
  --mode weighted_mix --new_ratio 0.7 \
  --base_model_path model/processed/archive/byt5-akkadian-optimized-34x \
  --new_data_csv artifacts/new_data_clean.csv \
  --official_train_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --output_root outputs/exp3_mix73 \
  --epochs 2 --batch_size 8 --grad_accum_steps 2 \
  --learning_rate 2e-5 --eval_every_steps 120 --log_every_steps 20 \
  --use_bf16
```

8:2（new:official）:

```bash
python scripts/train_stage1_newdata.py \
  --mode weighted_mix --new_ratio 0.8 \
  --base_model_path model/processed/archive/byt5-akkadian-optimized-34x \
  --new_data_csv artifacts/new_data_clean.csv \
  --official_train_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --output_root outputs/exp3_mix82 \
  --epochs 2 --batch_size 8 --grad_accum_steps 2 \
  --learning_rate 2e-5 --eval_every_steps 120 --log_every_steps 20 \
  --use_bf16
```

下一步判断条件:

- 仅当 Exp-3 明显超过 Exp-2（建议 `geom_mean` 至少 +0.3）时，考虑替换主方案。

## 结果表（待训练后填写）

| Exp | Checkpoint | BLEU | chrF++ | GM | 结论 |
|---|---|---:|---:|---:|---|
| Exp-0 Baseline | `model/processed/archive/byt5-akkadian-optimized-34x` | 18.6096 | 43.8357 | 28.5616 | 基线（修复口径后） |
| Exp-1 Naive | `outputs/exp1_naive/naive_mix_20260221_152123/checkpoints/best_step_600` | 22.1907 | 47.0994 | 32.3290 | 当前最优（+13.19% GM） |
| Exp-2 Stage1+Stage2 | Stage2=`outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240` | 22.2317 | 47.2187 | 32.3999 | 当前最优（较 Exp-1 小幅提升） |
| Exp-3 Mix 7:3 | TBD | TBD | TBD | TBD | 可选 |
| Exp-3 Mix 8:2 | TBD | TBD | TBD | TBD | 可选 |

## 最佳 checkpoint / 推理 / submission（待结果回填）

- 最佳 checkpoint: `TBD`

推理评估命令（在验证集打分）:

```bash
python scripts/eval_metric_offline.py \
  --ref_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --model_path <BEST_CKPT_PATH> \
  --id_col oare_id --src_col transliteration --ref_col translation \
  --split_valid_ratio 0.10 --split_seed 2026 \
  --output_dir outputs/eval/best_ckpt \
  --tag best_ckpt_eval
```

生成 `submission.csv` 命令（test 仅生成，不打分）:

```bash
python scripts/eval_metric_offline.py \
  --predict_only \
  --model_path <BEST_CKPT_PATH> \
  --input_csv official_data/deep-past-initiative-machine-translation/test.csv \
  --id_col id --src_col transliteration \
  --pred_out_csv artifacts/submission.csv \
  --output_dir outputs/eval/submission \
  --tag submission
```
