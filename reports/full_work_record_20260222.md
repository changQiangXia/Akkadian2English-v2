# Akkadian->English 增益微调完整工作记录（详细版）

- 记录日期：2026-02-22
- 工作目录：`/root/autodl-tmp`
- 目标文档：`instruct.md`
- 模型基座（强制）：`model/processed/archive/byt5-akkadian-optimized-34x`
- 任务主线：
  1. 数据审计与清洗（official + new_data）
  2. 实验脚本落地（Stage1/Stage2/Eval）
  3. 离线评估与对比（BLEU、chrF++、GM）
  4. 日志与稳定性（BF16、NaN/OOM 防护、结构化产物）

---

## 1. 用户需求拆解（来自 `instruct.md`）

### 1.1 强制约束
- 必须离线训练，不允许联网下载模型/代码/数据。
- 必须使用本地 ByT5 模型路径：`model/processed/archive/byt5-akkadian-optimized-34x`。
- 模型类型：`T5ForConditionalGeneration` + `ByT5Tokenizer`。
- 训练脚本不自动开长训练；给出可直接执行命令。

### 1.2 交付物清单（要求）
- `scripts/clean_new_data.py`
- `scripts/train_stage1_newdata.py`
- `scripts/train_stage2_anchor.py`
- `scripts/eval_metric_offline.py`
- 审计/清洗/ablation 报告共 5 个 md
- 最佳 checkpoint 路径 + 推理命令 + `submission.csv` 生成命令

### 1.3 实验设计（要求）
- Exp-0：Baseline（不微调）
- Exp-1：Naive（official + new_data_clean 混训）
- Exp-2：主方案（Stage1 new_data -> Stage2 official 回锚）
- Exp-3：可选混比（7:3、8:2）

---

## 2. 初始环境与仓库盘点

### 2.1 关键目录确认
- 代码目录：`codes/`
- 官方数据：`official_data/deep-past-initiative-machine-translation/`
- 新数据：`new_data/mined_curated_5000_standardized.csv`
- 模型目录：`model/processed/archive/byt5-akkadian-optimized-34x`

### 2.2 初始问题
- 运行环境最开始缺 `pandas`，因此前期数据探索采用 `csv` 标准库。
- 之后训练依赖检测发现缺：`transformers/tokenizers/safetensors/sentencepiece`。

---

## 3. 新增/修改的脚本与文件

## 3.1 新增脚本
1. `scripts/clean_new_data.py`
- 功能：
  - 官方 train 审计（空值/重复/长度/噪声/重合度）
  - new_data 清洗前审计
  - new_data 清洗（gap 归一、字符归一、determinative、花括号平衡、质量过滤）
  - new_data 清洗后审计
  - 输出 `artifacts/new_data_clean.csv`

2. `scripts/train_common.py`
- 功能：
  - 离线环境变量管理
  - 统一 logger（控制台+文件）
  - 数据读写工具
  - tokenizer/model 加载
  - 训练数据集 collate
  - BLEU / chrF++ / GM 计算
  - 评估函数 `evaluate_generation`
  - checkpoint 保存
  - 优化器和 scheduler

3. `scripts/train_stage1_newdata.py`
- 功能：
  - `stage1` / `naive_mix` / `weighted_mix` 三模式
  - BF16 / grad_accum / 梯度裁剪
  - 非有限 loss 检测与降级
  - 评估和最佳 ckpt 记录（jsonl/csv）
  - 输出 `run_summary.json`

4. `scripts/train_stage2_anchor.py`
- 功能：
  - 从 Stage1 ckpt 接续
  - official 回锚训练（可选 replay）
  - 与 Stage1 同级别日志和评估输出

5. `scripts/eval_metric_offline.py`
- 功能：
  - 生成+评估
  - 仅评估已有预测
  - `predict_only` 只生成 submission
  - 结构化结果 json/csv

## 3.2 新增报告/产物
- `reports/official_train_audit.md`
- `reports/new_data_audit_before.md`
- `reports/new_data_audit_after.md`
- `reports/new_data_cleaning_rules.md`
- `reports/ablation_results.md`
- `artifacts/new_data_clean.csv`

---

## 4. 数据审计与清洗过程（详细）

## 4.1 官方 train 审计结果（`reports/official_train_audit.md`）
- 样本数：1562
- 空值：0
- 重复：src 重复冗余 2
- src 词数分布：p50=48, p95=161, max=592
- `<gap>` 行数：689
- 花括号不平衡：2

## 4.2 new_data 清洗前审计（`reports/new_data_audit_before.md`）
- 样本数：5000
- 空值：0
- 重复：src+tgt 冗余 3, src 冗余 5
- src 词数分布：p50=9, p95=26, max=70
- `<gap>` 行：135；`<big_gap>` 行：83
- 引号噪声：111
- 花括号不平衡：32
- 非常规符号：184
- 与 official exact overlap：0

## 4.3 清洗策略（最终版本）
- Unicode NFKC
- 控制字符/私有区字符清理
- `.../…/[xx]` 等 -> `<big_gap>`
- `x/xx/[x]/(x)` -> `<gap>`
- determinative 归一 `{d}/{f}/{m}`
- 花括号自动平衡
- 质量过滤阈值：
  - src token `<2` 或 `>140`
  - tgt token `<2`
  - bytes ratio 不在 `[0.20, 3.50]`
  - 非常规符号比例 `>2%`

## 4.4 清洗后结果（`reports/new_data_audit_after.md`）
- 保留 4966 / 5000（过滤 34）
- 去噪后：
  - 引号噪声 0
  - 花括号不平衡 0
  - 私有区字符 0
  - 非常规符号降至 18

## 4.5 过滤原因计数（`reports/new_data_cleaning_rules.md`）
- `too_many_unusual_symbols`: 30
- `duplicate_after_clean`: 3
- `too_short_transliteration_tokens_lt2`: 1

## 4.6 清洗中发现并修复的规则问题
1. 初版 determinative 规则误伤：曾把 `DUMU` 这类词误改为 `{d}UMU`。
- 已修复：仅在“裸写 d/f/m 且后续为大写 determinative 场景”才转换。

2. 初版非常规符号判定过严，影响 `<gap>` 类 token。
- 已修复：放宽允许符号集合，减少误过滤。

---

## 5. 依赖安装与版本

后续在用户环境安装并确认可用：
- `torch==2.5.1+cu124`
- `transformers==4.46.3`
- `tokenizers==0.20.3`
- `safetensors==0.4.5`
- `sentencepiece==0.2.0`
- `tqdm==4.67.3`

---

## 6. 训练脚本迭代与故障修复（详细时间线）

## 6.1 第一次 Exp-1 失败：JSON 序列化报错
- 报错：`TypeError: Object of type PosixPath is not JSON serializable`
- 根因：`run_config.json` 写入时 `vars(args)` 包含 `Path`。
- 修复：`train_common.write_json` 增加递归 jsonable 转换（Path->str）。

## 6.2 第二次 Exp-1 失败：OOM
- 现象：训练刚开始大量 `CUDA OOM`。
- 修复：
  - `train_stage1_newdata.py` 增加 OOM try/except，`empty_cache`，跳过计数，`--oom_skip_limit`
  - `train_stage2_anchor.py` 同步加 OOM 防护
- 同时给出稳妥配置：`batch=2, accum=8, bf16, gradient_checkpointing, length=384`

## 6.3 进度可视化
- 用户要求进度条后，`train_stage1_newdata.py` 新增 `tqdm`：
  - epoch 进度条
  - postfix 实时显示 `opt_step/loss/lr/skip`
  - 可 `--disable_tqdm`

## 6.4 “看似卡住”问题
- 原因：到 `eval_every_steps` 时会进入生成评估，日志间隔可达几分钟。
- 修复：在 Stage1/Stage2 脚本 eval 前新增提示日志：
  - `Start eval ... this may take a few minutes`

## 6.5 评估数据泄漏防护
- 在 Stage1 `naive_mix/weighted_mix` 模式中新增逻辑：
  - official eval 子集从 train_rows 中剔除
  - 避免 official train/eval 泄漏

## 6.6 泄漏确认（用户追问）
- 用 `train_stage2_anchor` 默认切分（`seed=123, ratio=0.1`）做 ID 交集检查。
- 结果：`overlap_count=0`。

---

## 7. 离线评估脚本关键修复（指标口径核心）

## 7.1 发现的严重问题
- 早期 `eval_metric_offline.py` 写预测列固定为 `id`，
  但评分时按 `--id_col oare_id` 对齐，会失败并退化到行序对齐。
- 这导致早期部分指标明显偏低且不可信。

## 7.2 修复内容
- `write_predictions` 支持按 `id_col` 写主键，并保留 `id`。
- `score_from_files` 改为：
  - 优先按 `id_col` 匹配
  - 若预测中无 `id_col`，再回退 `id`
- 修复后统一采用 `outputs/eval_fix/*` 口径。

---

## 8. 实验执行与结果（按阶段）

## 8.1 Exp-0 Baseline

### 8.1.1 早期结果（修复前口径，保留作历史）
- `outputs/eval/exp0/eval_result_exp0_baseline.json`
- BLEU 1.7708 / chrF++ 15.7982 / GM 5.2892
- 备注：受旧评估对齐问题影响，不作为最终对比依据。

### 8.1.2 修复后最终口径（可信）
- `outputs/eval_fix/exp0/eval_result_exp0_baseline_fix.json`
- BLEU 18.6096 / chrF++ 43.8357 / GM 28.5616

## 8.2 Exp-1 Naive Mix

### 8.2.1 早期失败 run
- `outputs/exp1_naive/naive_mix_20260221_151738`：中断（JSON 序列化修复前）
- `outputs/exp1_naive/naive_mix_20260221_151911`：中断（OOM 方案落地前）
- `outputs/exp1_naive/naive_mix_20260221_152057`：大量 OOM（修复日志保留）

### 8.2.2 成功 run
- 目录：`outputs/exp1_naive/naive_mix_20260221_152123`
- `run_summary.json`：
  - best ckpt: `.../best_step_600`
  - training 内 best GM: 21.7313
  - skipped=0, oom=0

### 8.2.3 修复后公平评估（可信）
- `outputs/eval_fix/exp1/eval_result_exp1_best600_fix.json`
- BLEU 22.1907 / chrF++ 47.0994 / GM 32.3290

### 8.2.4 上下文长度 A/B（同 ckpt）
- `384 ctx`: `outputs/eval_fix/exp1_384ctx/eval_result_exp1_best600_fix_384ctx.json`
  - GM 28.3094
- `512 ctx`: `outputs/eval_fix/exp1/eval_result_exp1_best600_fix.json`
  - GM 32.3290
- 结论：同模型下 512 相比 384 有明显增益。

## 8.3 Exp-2 Stage1（new_data 适配）
- 目录：`outputs/exp2_stage1/stage1_20260221_160307`
- `run_summary.json`：
  - best ckpt: `.../best_step_572`
  - training 内 best GM: 23.3284
  - skipped=0, oom=0
- 修复后公平评估：
  - `outputs/eval_fix/exp2_stage1/eval_result_exp2_stage1_best572_fix.json`
  - BLEU 17.5609 / chrF++ 42.3307 / GM 27.2647
- 结论：Stage1 单独不如 Exp-1，需 Stage2 回锚。

## 8.4 Exp-2 Stage2（official 回锚）
- 目录：`outputs/exp2_stage2/stage2_20260221_165424`
- `run_summary.json`：
  - best ckpt: `.../best_step_240`
  - training 内 best GM: 26.8396
  - skipped=0, oom=0
- 公平评估（用户已跑完补齐）：
  - `outputs/eval_fix/exp2_stage2/eval_result_exp2_stage2_best240_fix.json`
  - BLEU 22.2317 / chrF++ 47.2187 / GM 32.3999

## 8.5 当前最佳结论
- Exp-2 Stage2 best240（GM 32.3999）
- 比 Exp-1 best600（GM 32.3290）高 `+0.0709`（约 `+0.22%`）
- 提升幅度小，但目前是同口径最优。

---

## 9. 数据长度与“是否加大 max_source_length”分析（已做）

## 9.1 ByT5 token 长度分布（含 prefix）
- official train：
  - p50=438, p95≈1413, max=4507
  - `>384` 占 57.75%
  - `>512` 占 42.38%
- official 验证切分（156条，seed=2026）：
  - `>384` 49.36%
  - `>512` 35.26%
- new_data_clean：
  - p50=90, p95≈213, max=511
  - `>384` 0.64%

## 9.2 含义
- Stage1（new_data）对长输入不敏感（数据本身短）。
- official eval 对 384 截断较重，512 往往更有利。

---

## 10. 关键问题清单与处置记录

1. `pandas` 缺失（初始探索）
- 处置：改用标准库 `csv` 分析，不阻塞任务。

2. `PosixPath` JSON 序列化错误
- 处置：`write_json` 增加通用可序列化转换。

3. OOM 错误
- 处置：脚本级 OOM 捕获 + 参数收敛（2/8/384/bf16/ckpting）。

4. 训练“卡住”感知
- 处置：新增 eval 起始日志提示。

5. 评估口径错误（主键对齐 bug）
- 处置：`eval_metric_offline.py` 主键写入与匹配逻辑修复。

6. Stage1 official 泄漏风险
- 处置：`naive_mix/weighted_mix` 增加 official eval 子集剔除。

7. “Confirming no data leakage”执行慢
- 原因：误触发完整生成评估（耗时操作），非泄漏检查本身。
- 纠正：改为 ID 交集检查，秒级完成。

---

## 11. 当前目录中与本工作相关的核心产物

## 11.1 脚本
- `scripts/clean_new_data.py`
- `scripts/train_common.py`
- `scripts/train_stage1_newdata.py`
- `scripts/train_stage2_anchor.py`
- `scripts/eval_metric_offline.py`

## 11.2 报告
- `reports/official_train_audit.md`
- `reports/new_data_audit_before.md`
- `reports/new_data_audit_after.md`
- `reports/new_data_cleaning_rules.md`
- `reports/ablation_results.md`
- 本文件：`reports/full_work_record_20260222.md`

## 11.3 数据产物
- 清洗数据：`artifacts/new_data_clean.csv`（4966行）
- submission（待最终命令执行后产出）：`artifacts/submission.csv`

## 11.4 训练与评估结果（关键）
- Exp-1 best：
  - ckpt: `outputs/exp1_naive/naive_mix_20260221_152123/checkpoints/best_step_600`
  - eval: `outputs/eval_fix/exp1/eval_result_exp1_best600_fix.json`
- Exp-2 Stage2 best（当前最优）：
  - ckpt: `outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240`
  - eval: `outputs/eval_fix/exp2_stage2/eval_result_exp2_stage2_best240_fix.json`

---

## 12. 复现实验的直接命令（当前推荐）

## 12.1 当前最佳 ckpt 复评（同口径）
```bash
python scripts/eval_metric_offline.py \
  --ref_csv official_data/deep-past-initiative-machine-translation/train.csv \
  --model_path outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240 \
  --id_col oare_id --src_col transliteration --ref_col translation \
  --split_valid_ratio 0.10 --split_seed 2026 \
  --output_dir outputs/eval_fix/exp2_stage2 \
  --tag exp2_stage2_best240_fix
```

## 12.2 生成 submission（以当前最佳 ckpt）
```bash
python scripts/eval_metric_offline.py \
  --predict_only \
  --model_path outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240 \
  --input_csv official_data/deep-past-initiative-machine-translation/test.csv \
  --id_col id --src_col transliteration \
  --max_source_length 512 --max_new_tokens 512 --num_beams 4 \
  --pred_out_csv artifacts/submission.csv \
  --output_dir outputs/eval/submission \
  --tag final_submission
```

---

## 13. 当前状态一句话

- 数据清洗、脚本搭建、稳定性修复、口径修复、Exp0/1/2 全链路已完成；
- 当前最优为 `Exp-2 Stage2 best_step_240`，相对 `Exp-1` 为小幅领先；
- 无数据泄漏，训练稳定（无 OOM/NaN 跳过）。

---

## 14. 下一步建议（可执行）

### 14.1 低成本优先：推理长度 sweep（先做）
- 目的：在不再训练的前提下，验证 `max_source_length` 从 512 提升到 640/768/1024 是否继续涨分。
- 原因：当前最佳仅小幅领先，推理参数优化可能带来更高性价比增益。
- 建议执行：固定当前最佳 checkpoint，逐个长度重评并比较 GM。
- 判定条件：若某长度相对 512 再提升 `>=0.2` GM，则采用该长度作为最终 submission 配置。

### 14.2 稳健性验证：多 seed 小样重评（建议）
- 目的：判断当前“Exp-2 小幅领先”是否稳定，而非单次切分偶然。
- 建议执行：在 `split_valid_ratio=0.10` 下，用不同 `split_seed`（如 2026/2027/2028）重评 Exp-1 与 Exp-2。
- 判定条件：若 Exp-2 在多数 seed 都领先，确认其为稳健最优；否则保留 Exp-1 作为更稳妥方案。

### 14.3 若追求进一步上分：轻量再训练（可选）
- 方向 A：在 Stage2 中加入少量 replay（如 `replay_ratio=0.05~0.10`）再跑 1 轮对照。
- 方向 B：保持训练长度 384 不变，仅提升推理上下文（512+），避免训练成本暴涨。
- 判定条件：仅当新增实验 `GM` 明显超过当前最优（建议 `+0.3` 以上）才替换主方案。

### 14.4 提交前固定清单（必须）
- 固定 checkpoint 路径、推理长度、beam 参数，避免复现偏差。
- 记录最终命令与产物：
  - checkpoint：`outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240`
  - 提交文件：`artifacts/submission.csv`
  - 评估记录：`outputs/eval_fix/.../eval_result_*.json`

---

## 15. 2026-02-22 后续执行结果（已完成）

### 15.1 推理长度 sweep 结果（Exp-2 Stage2 `best_step_240`）
- 评估设置：`split_valid_ratio=0.10`，`split_seed=2026`，其余参数一致。

| max_source_length | BLEU | chrF++ | GM | 相对 512 的 GM 增量 |
|---|---:|---:|---:|---:|
| 512 | 22.231720 | 47.218710 | 32.399895 | +0.000000 |
| 640 | 22.958626 | 48.358458 | 33.320320 | +0.920425 |
| 768 | 23.156199 | 48.687548 | 33.577054 | +1.177159 |
| 1024 | 23.533348 | 48.890102 | 33.919726 | +1.519831 |
| 2048 | 23.241442 | 48.737860 | 33.656175 | +1.256280 |

- 结论：`1024` 为本轮最优；继续增大到 `2048` 未超过 `1024`。

### 15.2 多 seed 稳健性重评（LEN=1024）
- 对比对象：
  - Exp-1：`outputs/exp1_naive/naive_mix_20260221_152123/checkpoints/best_step_600`
  - Exp-2：`outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240`
- 评估设置：`split_valid_ratio=0.10`，`split_seed in {2026,2027,2028}`。

| split_seed | Exp-1 GM | Exp-2 GM | 差值(Exp-2 - Exp-1) | 胜出 |
|---|---:|---:|---:|---|
| 2026 | 33.344966 | 33.919726 | +0.574760 | Exp-2 |
| 2027 | 30.996079 | 31.081237 | +0.085158 | Exp-2 |
| 2028 | 32.095583 | 31.782394 | -0.313189 | Exp-1 |

- 汇总：
  - 胜场：Exp-2 `2/3`，Exp-1 `1/3`
  - 平均 GM：Exp-1 `32.145543`，Exp-2 `32.261119`（Exp-2 平均 `+0.115576`）
- 结论：按“多数 seed 领先”标准，最终模型保持 Exp-2。

### 15.3 最终固定提交配置
- checkpoint：`outputs/exp2_stage2/stage2_20260221_165424/checkpoints/best_step_240`
- 推理参数：
  - `max_source_length=1024`
  - `max_new_tokens=512`
  - `num_beams=4`
  - `batch_size=4`
- 最终命令（已执行）：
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

### 15.4 最终产物与提交前校验
- 预测结果元信息：
  - `outputs/eval/submission/predict_result_final_submission_exp2_best240_len1024.json`
  - `outputs/eval/submission/eval_offline_20260222_010851.log`
- 提交文件：`artifacts/submission.csv`
- 校验结果：
  - `test_rows=4`
  - `submission_rows=4`
  - `missing_ids=0`
  - `extra_ids=0`
  - `empty_translation_rows=0`
