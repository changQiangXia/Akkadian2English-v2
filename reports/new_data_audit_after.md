# new_data 清洗后 数据审计

- 生成时间: 2026-02-21 23:09:47
- 生成脚本: `scripts/clean_new_data.py`
- 样本数: `4966`

## 完整性与重复

- transliteration 空值: `0`
- translation 空值: `0`
- 完全重复对 (src+tgt) 冗余行: `0`
- src 重复冗余行: `6`
- 唯一 src+tgt 对: `4966`
- 唯一 src: `4960`

## 长度分布

- src 词数: `min=2.00, p50=9.00, p90=19.00, p95=26.00, p99=43.00, max=70.00`
- src 字符数: `min=20.00, p50=55.00, p90=125.00, p95=172.00, p99=293.35, max=441.00`
- tgt 词数: `min=9.00, p50=12.00, p90=26.00, p95=36.00, p99=63.00, max=101.00`
- tgt 字符数: `min=29.00, p50=65.00, p90=138.00, p95=189.00, p99=327.00, max=487.00`

## 格式与噪声

- 含 `<gap>` 的行数: `139`
- 含 `<big_gap>` 的行数: `86`
- 含引号类噪声的行数: `0`
- 含控制字符的行数: `0`
- 含私有区字符的行数: `0`
- 花括号不平衡行数: `0`
- 含非常规 Unicode 符号行数: `18`

## 与官方 train 重合度

- exact source overlap 行数: `0`
- exact source overlap 比例: `0.0000`

## 噪声样本示例

- `mì-ma i-qá-tí-ßu lá i-ba-ßí 1 G√N KÙ.B. ta-da-nam lá i-le-e ma!(ME)-lá-kà`
- `5 íb+III-T∏G gùn 5 dumu-nita Ma-za-ma-ù ne-DI in mar-za-uÔ en ßu-ba'-ti`
- `1 na' siki 1 kù-sal babbar:kù maß-da-bù é ∂Ga-na-na`
- `i-na K har-ri ßá md+AG-MU-DU ßá i-na 50e ßá É ki-din-∂XXX ù 1+en ù meß-li`
- `ßa 10 G√N. KÙ.B. 11 ßa I-na-Sú-in DUMU 12 Za-ar-ni-qí-im ßa 13 be-ú-lá-tí-ßu`
- `4 íb+III-T∏G gùn ne-DI A-mu-du ßu-ba'-ti in ud mar-za-uÔ`
- `ßa 10 G√N KÙ.B. 2 ßa be-ú-lá-at A-bu-ßa-lim 3 DUMU Puzur2-Ißtar`
- `a tablet about 10 G√N KÙ.B. 2 ßa be-ú-lá-at A-bu-ßa-lim 3 DUMU Puzur2-Ißtar`
- `8 G√N KÙ.B. Ωa-ru-pá-am i-Ωé-er I-ku-pí-a DUMU Pí-lá-ah-Ißtar Ku-li-a DUMU A-lá-bi-im i-ßu-ú`
- `i-na Du-ur-hu-mì-it a-na Ißtar-pì-lá-ah ta-ar-gu-me-a-nim a-na 16 G√N KÙ.B.`
