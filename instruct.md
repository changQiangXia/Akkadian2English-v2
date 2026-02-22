你现在是我的离线NLP训练工程师，在当前所在的位置,即~/autodl-tmp工作。

【协作模式（必须遵守）】

1. 你负责：数据分析、清洗规则、训练脚本、评估脚本、实验设计、结果解读。
2. 我负责：在服务器上执行训练与评估命令，并及时把日志/结果反馈给你。
3. 你每一步都要给我“可直接执行命令 + 产物路径 + 日志查看方式 + 下一步判断条件”。

【环境与运行约束】

1. 服务器已配置 Python、PyTorch 等基础环境，GPU 为 RTX 4090。
2. 训练环境离线，禁止联网下载任何模型/数据/代码。
3. 如果需要新增依赖，先给我“包名 + 版本建议 + 用途”，由我手动安装。
4. 训练脚本只负责训练逻辑，不要自动触发长训练；默认输出我可手动执行的命令。

【基座模型（强制使用）】

1. 必须基于以下本地模型继续微调，不允许更换到其他基础模型：
   `model\processed\archive\byt5-akkadian-optimized-34x`
2. 该模型类型是：
   - `T5ForConditionalGeneration`
   - `ByT5Tokenizer`
3. 所有 `from_pretrained` 必须使用本地路径 + 离线模式（不要访问网络）。
4. 若服务器路径不同，请把该目录完整拷贝到服务器，并在配置里统一成 `BASE_MODEL_PATH` 常量。

【官方数据（以更新版为准）】
官方数据目录：
`official_data\deep-past-initiative-machine-translation`

【任务目标】
在不破坏当前最佳推理基线（`codes/chunky_v1_4_0.py` / `codes/akkadian-to-english-v1.ipynb`）前提下，利用
`new_data/mined_curated_5000_standardized.csv`
做增益微调，提升 BLEU/chrF++ 几何均值（micro-average）。

【必须执行流程】
A. 数据审计

- 官方 train 与 new_data 分别审计：空值、重复、长度分布、字符噪声、格式标记、重合度。
- 输出：
  - `reports/official_train_audit.md`
  - `reports/new_data_audit_before.md`

B. 细致清洗 new_data（重点）

- 清洗目标：尽量保留信息，同时对齐官方新版风格（`<gap>`、determinatives 花括号、字符归一化）。
- 处理：去噪、归一、规则化、质量过滤（阈值需在报告中说明依据）。
- 输出：
  - `artifacts/new_data_clean.csv`
  - `reports/new_data_cleaning_rules.md`
  - `reports/new_data_audit_after.md`

C. 训练实验设计（由我执行）

- Exp-0 Baseline：不微调
- Exp-1 Naive：官方train + new_data_clean 直接混训（反例）
- Exp-2 主方案（必须）：
  - Stage 1：new_data_clean 低学习率短训
  - Stage 2：官方 train 回锚再训
- Exp-3 可选：加权混合（7:3 / 8:2）对照

D. 评估

- 离线评估 BLEU、chrF++、几何均值
- 输出 `reports/ablation_results.md`，给出最佳checkpoint与原因

【日志与可观测性（强制）】

1. 训练脚本必须同时输出到控制台 + 日志文件（带时间戳）。
2. 至少记录：epoch/step、loss、lr、grad_norm、GPU显存、eval指标、best ckpt更新。
3. 每 N step 输出进度，不允许长时间无日志。
4. 每次评估写结构化结果文件（json/csv），不依赖手工复制。

【防 NaN（强制）】

1. 优先 BF16（4090）。
2. 每步检查 loss finite；出现 NaN/Inf 时记录告警并跳过异常batch，统计次数。
3. 使用梯度裁剪、数值稳定策略（epsilon）、学习率保护。
4. 连续异常自动触发降级策略并记录日志。

【交付物】

1. `scripts/clean_new_data.py`
2. `scripts/train_stage1_newdata.py`
3. `scripts/train_stage2_anchor.py`
4. `scripts/eval_metric_offline.py`
5. `reports/official_train_audit.md`
6. `reports/new_data_audit_before.md`
7. `reports/new_data_audit_after.md`
8. `reports/new_data_cleaning_rules.md`
9. `reports/ablation_results.md`
10. 最佳checkpoint路径 + 推理命令 + 生成 `submission.csv` 命令