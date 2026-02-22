# 官方 train 数据审计

- 生成时间: 2026-02-21 23:09:47
- 生成脚本: `scripts/clean_new_data.py`
- 样本数: `1562`

## 完整性与重复

- transliteration 空值: `0`
- translation 空值: `0`
- 完全重复对 (src+tgt) 冗余行: `0`
- src 重复冗余行: `2`
- 唯一 src+tgt 对: `1562`
- 唯一 src: `1560`

## 长度分布

- src 词数: `min=3.00, p50=48.00, p90=123.00, p95=161.00, p99=280.39, max=592.00`
- src 字符数: `min=21.00, p50=362.00, p90=949.00, p95=1223.80, p99=2111.38, max=4057.00`
- tgt 词数: `min=1.00, p50=69.00, p90=189.00, p95=248.00, p99=470.17, max=746.00`
- tgt 字符数: `min=6.00, p50=388.50, p90=1041.40, p95=1364.10, p99=2544.51, max=3995.00`

## 格式与噪声

- 含 `<gap>` 的行数: `689`
- 含 `<big_gap>` 的行数: `0`
- 含引号类噪声的行数: `0`
- 含控制字符的行数: `0`
- 含私有区字符的行数: `0`
- 花括号不平衡行数: `2`
- 含非常规 Unicode 符号行数: `0`

## 噪声样本示例

- `ša 4 ma-na KÙ.BABBAR ša en-na-sú-in a-na a-bi-ni i-hi-ib-lu-ni 2.5 ma-na KÙ.BABBAR ṣí-ib-tám 0.5 ma-na ma-na-ah-tám ša 5 ma-na KÙ.BABBAR iš-tí en-na-sú-in al-qé 1 ma-na KÙ.BABBAR a`
- `2 {TÚG}ku-ta-ni SIG5 a-na 0.83333 ma-na KÙ.BABBAR ta-dí-in 1 {TÚG}ku-sí-tù lu-bu-ší-im a-na 0.3333 ma-na 8 GÍN KÙ.BABBAR a-na i-dí-a-šùr ta-dí-in a-ha-ma 1 {TÚG}ku-sí-tù a-na a-ša-`
