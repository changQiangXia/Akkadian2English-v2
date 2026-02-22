# Akkadian -> English Offline Finetuning (ByT5)

离线环境下的 Akkadian->English 翻译增益微调项目。  
核心目标：在不更换基座模型的前提下，通过 `new_data` 增益 + official 回锚，提升 BLEU/chrF++ 几何均值（GM）。

> 本仓库发布策略（重要）：**提交数据与代码，不提交模型与训练权重**。  
> 也即：`official_data/`、`new_data/`、`artifacts/new_data_clean.csv` 会保留；`model/`、`outputs/`（含 checkpoint）不入库。  
> 另因 GitHub 单文件 100MB 限制，`official_data/raw/` 和超大辅助文件 `official_data/deep-past-initiative-machine-translation/publications.csv` 不入库。

---

## 目录
1. [项目概览](#项目概览)
2. [最终结论（可直接复用）](#最终结论可直接复用)
3. [仓库结构](#仓库结构)
4. [环境与依赖](#环境与依赖)
5. [数据说明](#数据说明)
6. [训练与评估策略](#训练与评估策略)
7. [端到端复现流程（从零到提交）](#端到端复现流程从零到提交)
8. [关键结果与对比](#关键结果与对比)
9. [产物与日志说明](#产物与日志说明)
10. [队友交接（只做推理）](#队友交接只做推理)
11. [GitHub 提交边界（数据交付 / 模型排除）](#github-提交边界数据交付--模型排除)
12. [常见问题（FAQ）](#常见问题faq)

---

## 项目概览

### 背景
- 任务：Akkadian transliteration -> English translation。
- 训练环境：离线（禁止联网下载）。
- 模型限制：必须使用本地 ByT5 基座模型：
  - `model/processed/archive/byt5-akkadian-optimized-34x`
  - `T5ForConditionalGeneration + ByT5Tokenizer`

### 本项目做了什么
1. 对 official/new_data 做审计与清洗；
2. 实现稳定可观测训练脚本（Stage1 / Stage2 / Eval）；
3. 修复评估对齐口径问题（主键匹配）；
4. 通过推理长度 sweep + 多 seed 稳健性重评，确定最终提交配置。

### 设计目标
- 稳定：防 OOM / NaN / 长时间无日志；
- 可复现：固定 seed、结构化输出（json/csv/log）；
- 可交接：训练与推理链路拆分清晰，队友可只拿 checkpoint 推理。

---

## 最终结论（可直接复用）

- 最终模型：`outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240`
- 最终推理参数：
  - `max_source_length=1024`
  - `max_new_tokens=512`
  - `num_beams=4`
  - `batch_size=4`
- 最终提交文件：`artifacts/submission.csv`

最终提交命令：

```bash
python scripts/eval_metric_offline.py \
  --predict_only \
  --model_path outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240 \
  --input_csv official_data/deep-past-initiative-machine-translation/test.csv \
  --id_col id --src_col transliteration \
  --max_source_length 1024 --max_new_tokens 512 --num_beams 4 \
  --batch_size 4 \
  --pred_out_csv artifacts/submission.csv \
  --output_dir outputs/eval/submission \
  --tag final_submission_exp2_best240_len1024
```

---

## 仓库结构

```text
.
├── scripts/
│   ├── clean_new_data.py
│   ├── train_common.py
│   ├── train_stage1_newdata.py
│   ├── train_stage2_anchor.py
│   └── eval_metric_offline.py
├── official_data/deep-past-initiative-machine-translation/
│   ├── train.csv
│   └── test.csv
├── new_data/
│   └── mined_curated_5000_standardized.csv
├── artifacts/
│   ├── new_data_clean.csv
│   └── submission.csv
├── outputs/
│   ├── exp1_naive/
│   ├── exp2_stage1/
│   ├── exp2_stage2/
│   ├── eval_fix/
│   ├── eval_sweep/
│   └── eval_seed1024/
└── reports/
    ├── official_train_audit.md
    ├── new_data_audit_before.md
    ├── new_data_cleaning_rules.md
    ├── new_data_audit_after.md
    ├── ablation_results.md
    ├── full_work_record_20260222.md
    └── teammate_handoff_20260222.md
```

---

## 环境与依赖

### 推荐硬件
- GPU：RTX 4090（本项目实测环境）
- VRAM 压力较高时建议：
  - `batch_size=2`
  - `grad_accum_steps=8`
  - `--use_bf16`
  - `--gradient_checkpointing`
  - 训练长度先用 `384`

### Python 依赖（已验证版本）
- `torch==2.5.1+cu124`
- `transformers==4.46.3`
- `tokenizers==0.20.3`
- `safetensors==0.4.5`
- `sentencepiece==0.2.0`
- `tqdm==4.67.3`

安装示例（在线环境）：

```bash
pip install \
  torch==2.5.1+cu124 \
  transformers==4.46.3 \
  tokenizers==0.20.3 \
  safetensors==0.4.5 \
  sentencepiece==0.2.0 \
  tqdm==4.67.3
```

> 离线机器请提前准备 wheel 包。  
> 脚本内部已设置 offline 环境变量（`TRANSFORMERS_OFFLINE/HF_HUB_OFFLINE`）。

---

## 数据说明

### 官方数据（训练/评估/提交）
- 路径：`official_data/deep-past-initiative-machine-translation/`
- `train.csv` 列：
  - `oare_id`
  - `transliteration`
  - `translation`
- `test.csv` 列：
  - `id`
  - `transliteration`（及其他元数据列）

### 自有数据
- 原始：`new_data/mined_curated_5000_standardized.csv`
- 清洗后：`artifacts/new_data_clean.csv`

### 清洗脚本
- `scripts/clean_new_data.py`
- 功能：
  - official/new_data 审计
  - gap 标签归一（`<gap>/<big_gap>`）
  - determinative 规范化（`{d}/{f}/{m}`）
  - 花括号平衡
  - 质量过滤与重复去除

运行命令：

```bash
python scripts/clean_new_data.py \
  --official_train_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --new_data_csv new_data/mined_curated_5000_standardized.csv \
  --out_clean_csv artifacts/new_data_clean.csv \
  --report_dir reports
```

执行后产物：
- `reports/official_train_audit.md`
- `reports/new_data_audit_before.md`
- `reports/new_data_cleaning_rules.md`
- `reports/new_data_audit_after.md`
- `artifacts/new_data_clean.csv`

---

## 训练与评估策略

### 总体思路
1. **Exp-0**：基座模型直接评估（不微调）；
2. **Exp-1**：official + new_data_clean 直接混训（naive_mix）；
3. **Exp-2（主方案）**：
   - Stage1：仅 new_data_clean 短训（低学习率）
   - Stage2：official 回锚训练（从 Stage1 best 开始）
4. **推理参数优化**：长度 sweep（512/640/768/1024/2048）；
5. **稳健性验证**：多 seed（2026/2027/2028）比较 Exp-1 vs Exp-2。

### 为什么两阶段（Stage1->Stage2）
- Stage1 让模型快速吸收新数据信号；
- Stage2 用 official 分布回锚，防止偏离目标域；
- 在本任务里，Stage2 后综合指标最优且更稳健。

### 稳定性与防护
- BF16 + 梯度裁剪 + 非有限 loss 检测；
- OOM 捕获并跳过异常 batch；
- 评估前日志提示，避免“卡住错觉”；
- 训练/评估结果统一写 json/csv/log，便于追踪。

### 评估口径
- 使用 `scripts/eval_metric_offline.py`；
- 指标：BLEU、chrF++、几何均值 GM；
- 主键对齐：按 `id_col`（已修复历史对齐 bug）；
- 固定切分：`split_valid_ratio=0.10` + seed（如 2026）。

---

## 端到端复现流程（从零到提交）

以下命令默认在仓库根目录执行。

### Step 0. 预检查

```bash
python -V
nvidia-smi
```

确认关键路径存在：

```bash
ls model/processed/archive/byt5-akkadian-optimized-34x
ls official_data/deep-past-initiative-machine-translation
ls new_data/mined_curated_5000_standardized.csv
```

### Step 1. 数据清洗

```bash
python scripts/clean_new_data.py
```

### Step 2. Exp-0 Baseline（不微调）

```bash
python scripts/eval_metric_offline.py \
  --ref_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --model_path model/processed/archive/byt5-akkadian-optimized-34x \
  --id_col oare_id --src_col transliteration --ref_col translation \
  --split_valid_ratio 0.10 --split_seed 2026 \
  --output_dir outputs/eval_fix/exp0 \
  --tag exp0_baseline_fix
```

### Step 3. Exp-1 Naive Mix（official + new_data_clean）

```bash
python scripts/train_stage1_newdata.py \
  --mode naive_mix \
  --base_model_path model/processed/archive/byt5-akkadian-optimized-34x \
  --new_data_csv artifacts/new_data_clean.csv \
  --official_train_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --output_root outputs/exp1_naive \
  --epochs 2 \
  --batch_size 2 --eval_batch_size 2 --grad_accum_steps 8 \
  --learning_rate 2e-5 \
  --max_source_length 384 --max_target_length 384 \
  --official_eval_ratio 0.10 --official_eval_seed 2026 \
  --seed 42 \
  --eval_every_steps 120 --save_every_steps 400 \
  --use_bf16 --gradient_checkpointing
```

训练完成后，选择 `run_summary.json` 中的 `best_checkpoint` 评估：

```bash
python scripts/eval_metric_offline.py \
  --ref_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --model_path outputs/exp1_naive/naive_mix_20260221_152123/checkpoints/best_step_600 \
  --id_col oare_id --src_col transliteration --ref_col translation \
  --split_valid_ratio 0.10 --split_seed 2026 \
  --output_dir outputs/eval_fix/exp1 \
  --tag exp1_best600_fix
```

### Step 4. Exp-2 主方案（Stage1 -> Stage2）

#### Stage1（new_data 短训）

```bash
python scripts/train_stage1_newdata.py \
  --mode stage1 \
  --base_model_path model/processed/archive/byt5-akkadian-optimized-34x \
  --new_data_csv artifacts/new_data_clean.csv \
  --official_train_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --output_root outputs/exp2_stage1 \
  --epochs 2 \
  --batch_size 2 --eval_batch_size 2 --grad_accum_steps 8 \
  --learning_rate 1.5e-5 \
  --max_source_length 384 --max_target_length 384 \
  --valid_ratio 0.08 \
  --official_eval_ratio 0.10 --official_eval_seed 2026 \
  --seed 42 \
  --eval_every_steps 120 --save_every_steps 400 \
  --use_bf16 --gradient_checkpointing
```

#### Stage2（official 回锚）

```bash
python scripts/train_stage2_anchor.py \
  --stage1_checkpoint outputs/exp2_stage1/stage1_20260221_160307/checkpoints/best_step_572 \
  --official_train_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --replay_new_csv artifacts/new_data_clean.csv \
  --replay_ratio 0.0 \
  --output_root outputs/exp2_stage2 \
  --epochs 3 \
  --batch_size 2 --eval_batch_size 2 --grad_accum_steps 8 \
  --learning_rate 1e-5 \
  --max_source_length 384 --max_target_length 384 \
  --valid_ratio 0.10 \
  --seed 123 \
  --eval_every_steps 80 --save_every_steps 240 \
  --use_bf16 --gradient_checkpointing
```

评估 Stage2 best checkpoint：

```bash
python scripts/eval_metric_offline.py \
  --ref_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --model_path outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240 \
  --id_col oare_id --src_col transliteration --ref_col translation \
  --split_valid_ratio 0.10 --split_seed 2026 \
  --output_dir outputs/eval_fix/exp2_stage2 \
  --tag exp2_stage2_best240_fix
```

### Step 5. 推理长度 sweep（已证实必要）

```bash
CKPT=outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240
for L in 512 640 768 1024 2048; do
  python scripts/eval_metric_offline.py \
    --ref_csv official_data/deep-past-initiative-machine-translation/train.csv \
    --model_path "$CKPT" \
    --id_col oare_id --src_col transliteration --ref_col translation \
    --split_valid_ratio 0.10 --split_seed 2026 \
    --max_source_length "$L" --max_new_tokens 512 --num_beams 4 \
    --batch_size 4 \
    --output_dir "outputs/eval_sweep/exp2_len${L}" \
    --tag "exp2_stage2_best240_len${L}_seed2026"
done
```

### Step 6. 多 seed 稳健性比较（Exp-1 vs Exp-2）

```bash
LEN=1024
EXP1=outputs/exp1_naive/naive_mix_20260221_152123/checkpoints/best_step_600
EXP2=outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240

for S in 2026 2027 2028; do
  python scripts/eval_metric_offline.py \
    --ref_csv official_data/deep-past-initiative-machine-translation/train.csv \
    --model_path "$EXP1" \
    --id_col oare_id --src_col transliteration --ref_col translation \
    --split_valid_ratio 0.10 --split_seed "$S" \
    --max_source_length "$LEN" --max_new_tokens 512 --num_beams 4 \
    --batch_size 4 \
    --output_dir outputs/eval_seed1024/exp1 \
    --tag "exp1_best600_len${LEN}_seed${S}"

  python scripts/eval_metric_offline.py \
    --ref_csv official_data/deep-past-initiative-machine-translation/train.csv \
    --model_path "$EXP2" \
    --id_col oare_id --src_col transliteration --ref_col translation \
    --split_valid_ratio 0.10 --split_seed "$S" \
    --max_source_length "$LEN" --max_new_tokens 512 --num_beams 4 \
    --batch_size 4 \
    --output_dir outputs/eval_seed1024/exp2 \
    --tag "exp2_best240_len${LEN}_seed${S}"
done
```

### Step 7. 生成最终 submission

```bash
python scripts/eval_metric_offline.py \
  --predict_only \
  --model_path outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240 \
  --input_csv official_data/deep-past-initiative-machine-translation/test.csv \
  --id_col id --src_col transliteration \
  --max_source_length 1024 --max_new_tokens 512 --num_beams 4 \
  --batch_size 4 \
  --pred_out_csv artifacts/submission.csv \
  --output_dir outputs/eval/submission \
  --tag final_submission_exp2_best240_len1024
```

提交前校验：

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

---

## 关键结果与对比

### 同口径核心对比（`split_valid_ratio=0.10`, `split_seed=2026`）

| 方案 | BLEU | chrF++ | GM |
|---|---:|---:|---:|
| Exp-0 Baseline | 18.609559 | 43.835675 | 28.561558 |
| Exp-1 Naive Mix (`best_step_600`) | 22.190650 | 47.099383 | 32.329026 |
| Exp-2 Stage1 only (`best_step_572`) | 17.560859 | 42.330682 | 27.264687 |
| Exp-2 Stage2 (`best_step_240`) | 22.231720 | 47.218710 | 32.399895 |

### Exp-2 推理长度 sweep（seed=2026）

| max_source_length | BLEU | chrF++ | GM |
|---|---:|---:|---:|
| 512 | 22.231720 | 47.218710 | 32.399895 |
| 640 | 22.958626 | 48.358458 | 33.320320 |
| 768 | 23.156199 | 48.687548 | 33.577054 |
| 1024 | 23.533348 | 48.890102 | 33.919726 |
| 2048 | 23.241442 | 48.737860 | 33.656175 |

结论：`1024` 最优，`2048` 无额外收益且更慢。

### 多 seed 稳健性（LEN=1024）

| seed | Exp-1 GM | Exp-2 GM | 差值(Exp-2-Exp-1) | 胜出 |
|---|---:|---:|---:|---|
| 2026 | 33.344966 | 33.919726 | +0.574760 | Exp-2 |
| 2027 | 30.996079 | 31.081237 | +0.085158 | Exp-2 |
| 2028 | 32.095583 | 31.782394 | -0.313189 | Exp-1 |

结论：Exp-2 胜场 `2/3`，作为最终方案。

---

## 产物与日志说明

### 训练产物
- 每次训练 run 目录包含：
  - `run_config.json`
  - `run_summary.json`
  - `train_*.log`
  - `metrics/eval_metrics.jsonl`
  - `metrics/eval_metrics.csv`
  - `checkpoints/*`

### 评估产物
- `outputs/eval*/...` 目录包含：
  - `predictions_*.csv`
  - `eval_result_*.json`
  - `eval_result_history.csv`
  - `eval_offline_*.log`

### 日志查看
- 训练日志：
  - `tail -f outputs/exp2_stage2/stage2_20260221_165424/train_stage2_*.log`
- 评估日志：
  - `tail -f outputs/eval/submission/eval_offline_*.log`

---

## 队友交接（只做推理）

最小文件集：
1. `scripts/eval_metric_offline.py`
2. `scripts/train_common.py`（运行依赖）
3. `outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240/`
4. `official_data/deep-past-initiative-machine-translation/test.csv`

交接说明模板见：
- `reports/teammate_handoff_20260222.md`

---

## GitHub 提交边界（数据交付 / 模型排除）

### 本仓库将提交（Include）
1. 代码与文档：
   - `scripts/`
   - `reports/`
   - `README.md`
2. 数据：
   - `official_data/deep-past-initiative-machine-translation/`（除 `publications.csv`）
   - `new_data/mined_curated_5000_standardized.csv`
   - `artifacts/new_data_clean.csv`

### 本仓库不提交（Exclude）
1. 基座模型与任何本地模型目录：
   - `model/`
2. 训练中间产物与权重：
   - `outputs/`（含所有 checkpoint、`model.safetensors`）
3. 本地打包文件与运行噪声：
   - `artifacts/teammate_handoff_*.tar.gz`
   - `.autodl/`、`.Trash-0/`、`__pycache__/` 等
4. 超大官方原始/辅助文件（避免 push 失败）：
   - `official_data/raw/`
   - `official_data/deep-past-initiative-machine-translation/publications.csv`

### 克隆后如何补齐模型（给使用者）
将模型放到以下路径之一：
1. 推荐：`model/processed/archive/byt5-akkadian-optimized-34x`
2. 或运行时通过参数显式指定：
   - Stage1：`--base_model_path <your_model_dir>`
   - Stage2：`--fallback_model_path <your_model_dir>`

> 说明：本仓库不包含模型与权重文件是为了避免大文件 push 失败、减少仓库体积。

### 如需单独发布权重
建议使用以下任一方式：
1. Git LFS
2. 网盘/对象存储 + SHA256 校验值
3. Release 附件（注意大小限制）

示例（使用 Git LFS 发布单独权重）：

```bash
git lfs install
git lfs track "*.safetensors"
git add .gitattributes
```

`.gitignore` 推荐至少包含：

```gitignore
outputs/
model/
artifacts/teammate_handoff_*.tar.gz
```

---

## 常见问题（FAQ）

### 1) 为什么 `eval_metric_offline.py` 不能单独拷贝？
它依赖 `scripts/train_common.py` 中的公共函数（模型加载、指标计算、日志等）。

### 2) 训练 OOM 怎么办？
先尝试：
- `--batch_size 2`
- `--grad_accum_steps 8`
- `--max_source_length 384`
- `--max_target_length 384`
- `--use_bf16 --gradient_checkpointing`

### 3) 为什么 Stage1 的 official 指标可能不高？
Stage1 主要吸收 new_data 信号，真正对 official 分布对齐依赖 Stage2 回锚。

### 4) 为什么最终推理长度用 1024，不是 2048？
实测 `2048` GM 低于 `1024`，且推理更慢、显存更高。

### 5) 如何确认没有 ID 错配？
`eval_metric_offline.py` 已支持按 `id_col` 对齐评分，并在输出中记录 `missing_or_unaligned`。

---

## 参考报告
- `reports/full_work_record_20260222.md`：完整工作记录（最详细）
- `reports/ablation_results.md`：实验对比摘要
- `reports/new_data_cleaning_rules.md`：清洗规则与过滤统计

---

## 致谢与说明
- 本仓库当前定位为工程复现与实战迭代记录。
- 若用于论文/公开基准，请在公开前补充：
  - 数据许可说明
  - 统一评测协议说明
  - 多次独立重复实验统计
