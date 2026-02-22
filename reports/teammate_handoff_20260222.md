# Teammate Handoff (2026-02-22)

## 1. 目标
- 你只需要做推理并生成 `submission.csv`，不需要重新训练。
- 当前固定方案为：
  - checkpoint: `outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240`
  - inference: `max_source_length=1024`, `max_new_tokens=512`, `num_beams=4`, `batch_size=4`

## 2. 包内文件
- `scripts/eval_metric_offline.py`
- `scripts/train_common.py`（`eval_metric_offline.py` 运行依赖）
- `outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240/*`
- `official_data/deep-past-initiative-machine-translation/test.csv`
- `reports/full_work_record_20260222.md`
- `reports/teammate_handoff_20260222.md`（本说明）
- `artifacts/submission.csv`（参考产物）

## 3. 环境要求
- Python 3.10+（3.11/3.12 也可）
- 可用 CUDA GPU（推荐）
- 依赖建议：
```bash
pip install torch transformers sentencepiece
```

## 4. 运行步骤（生成 submission）
在项目根目录执行：
```bash
FINAL_CKPT=outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240
FINAL_LEN=1024

python scripts/eval_metric_offline.py \
  --predict_only \
  --model_path "$FINAL_CKPT" \
  --input_csv official_data/deep-past-initiative-machine-translation/test.csv \
  --id_col id --src_col transliteration \
  --max_source_length "$FINAL_LEN" --max_new_tokens 512 --num_beams 4 \
  --batch_size 4 \
  --pred_out_csv artifacts/submission.csv \
  --output_dir outputs/eval/submission \
  --tag final_submission_exp2_best240_len1024
```

运行成功后应看到：
- `artifacts/submission.csv`
- `outputs/eval/submission/predict_result_final_submission_exp2_best240_len1024.json`

## 5. 提交前快速校验
```bash
python - <<'PY'
import csv
test_path = "official_data/deep-past-initiative-machine-translation/test.csv"
sub_path = "artifacts/submission.csv"

with open(test_path, encoding="utf-8") as f:
    test_rows = list(csv.DictReader(f))
with open(sub_path, encoding="utf-8") as f:
    sub_rows = list(csv.DictReader(f))

test_ids = {r["id"] for r in test_rows}
sub_ids = {r["id"] for r in sub_rows}

print("test_rows:", len(test_rows))
print("submission_rows:", len(sub_rows))
print("submission_columns:", list(sub_rows[0].keys()) if sub_rows else [])
print("missing_ids:", len(test_ids - sub_ids))
print("extra_ids:", len(sub_ids - test_ids))
print("empty_translation_rows:", sum(1 for r in sub_rows if not (r.get("translation") or "").strip()))
PY
```

期望输出：
- `test_rows == submission_rows`
- `submission_columns == ['id', 'translation']`
- `missing_ids == 0`
- `extra_ids == 0`
- `empty_translation_rows == 0`

## 6. 已验证的关键结论（供参考）
- 推理长度 sweep：`1024` 最优，`2048` 反而回落。
- 多 seed 稳健性（2026/2027/2028）：Exp-2 胜出 `2/3`。
- 最终沿用 Exp-2 `best_step_240` + `len=1024`。
