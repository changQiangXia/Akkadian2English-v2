# new_data 清洗规则说明

- 生成时间: 2026-02-21 23:09:47
- 输入样本数: `5000`
- 输出样本数: `4966`
- 过滤样本数: `34`

## 清洗目标

- 尽量保留信息，同时向官方 train 风格对齐。
- 统一 `<gap>` / `<big_gap>` 标记，修复 determinative 花括号格式。
- 做最小必要字符归一，避免把可用的古文字转写特征误删。

## 规则明细

1. Unicode 归一化与字符清理:
- `NFKC` 归一化。
- 处理控制字符、私有区字符、连字（`ﬁ/ﬂ`）与下标数字（`₀-₉`）。
- 统一破折号/下划线到 `-`，统一引号到 `'`。

2. 缺失标记标准化:
- `...`、`…`、`[...]/[xx]` 等统一映射为 `<big_gap>`。
- `x/xx/[x]/(x)` 等占位统一映射为 `<gap>`。
- 连续 `<gap>` 折叠为 `<big_gap>`。

3. determinative 与花括号:
- 统一 `{ D }`/`{d}` 为 `{d}`（`d/f/m` 同理）。
- 对明显裸写 determinative（如 `dUTU`）转为 `{d}UTU`。
- 自动移除不配对花括号（只移除无法配对的括号本身）。

4. 质量过滤阈值（依据: 避免极端异常样本污染微调）:
- transliteration token 数 `<2` 或 `>140` 的样本过滤。
- translation token 数 `<2` 的样本过滤。
- `src_bytes/tgt_bytes` 不在 `[0.20, 3.50]` 的样本过滤。
- 非常规符号占比 `>2%` 的样本过滤。

## 过滤原因计数

- `too_many_unusual_symbols`: `30`
- `duplicate_after_clean`: `3`
- `too_short_transliteration_tokens_lt2`: `1`

## 触发的清洗动作计数

- `removed_noisy_symbols`: `604`
- `normalized_determinatives`: `382`
- `normalized_gap_markers`: `224`
- `normalized_quotes`: `54`
- `balanced_curly_braces`: `32`
- `removed_private_use_chars`: `1`
