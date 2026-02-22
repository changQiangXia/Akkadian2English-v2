# new_data 清洗前 数据审计

- 生成时间: 2026-02-21 23:09:47
- 生成脚本: `scripts/clean_new_data.py`
- 样本数: `5000`

## 完整性与重复

- transliteration 空值: `0`
- translation 空值: `0`
- 完全重复对 (src+tgt) 冗余行: `3`
- src 重复冗余行: `5`
- 唯一 src+tgt 对: `4997`
- 唯一 src: `4995`

## 长度分布

- src 词数: `min=1.00, p50=9.00, p90=19.00, p95=26.00, p99=44.00, max=70.00`
- src 字符数: `min=20.00, p50=55.00, p90=124.00, p95=173.00, p99=294.01, max=441.00`
- tgt 词数: `min=9.00, p50=12.00, p90=26.00, p95=36.00, p99=63.00, max=101.00`
- tgt 字符数: `min=29.00, p50=65.00, p90=139.00, p95=188.05, p99=327.00, max=487.00`

## 格式与噪声

- 含 `<gap>` 的行数: `135`
- 含 `<big_gap>` 的行数: `83`
- 含引号类噪声的行数: `111`
- 含控制字符的行数: `0`
- 含私有区字符的行数: `1`
- 花括号不平衡行数: `32`
- 含非常规 Unicode 符号行数: `184`

## 与官方 train 重合度

- exact source overlap 行数: `0`
- exact source overlap 比例: `0.0000`

## 噪声样本示例

- `umammaPam na-âs-pè-er-ti '°i-li-kà-kunt is a-ti "a-wa-tant is ti ni (.c) is (.c) (K.) "qâ-ri-ba-ma is lâ-tal-kam 13 a-ni a-ii me-ra-ici (Rs.) 14 i su-ma-ant ta-âs-ku-ni-ma "la tù-l`
- `AN . NA a-na Iju-ra-ma 18 lu-ub-lu-ni-sou-ma lu nu-a-û 19 hu-ra-ma-i-ii kûl` AN . NA 20 r GİJ . TA lu-§é-ri-bu-nim 21 2"ı-lâ ri-ik-si ro ma-na . TA 22 it 15 ma-na . TA li-pu-sou-ma`
- `1 kunuk Enum"m-A-sur 2 mer ga-ba kunuk (I) Ti-bu-la 3 kunuk ti5'i-wa-as-mà-i 4 kunuk Ku-uk-ra-an 5 am-tam Ba-al-ha-zi-a 6 a-na svi-nzi-im 7 a-na G siglt kaspim 8 iš-ti ASi-wa-as-nz`
- `a-ma-la di-in ka-ri-im Ka-ni-is TUR GAL DUB.SAR i~-ba-at-ni-a-ti-ma a-na E Im-di-DINGIR DUMU Su-La-ba-an ne-ru-ub-ma tup-pe nu-ba-ri-ma tup-pa-am sa 24 ma-na KU.BABBAR sa na-ru-qi-`
- `i-dUTU-si tup-pi ta-sa-me-a-ni su-ma a-na be-ti i-tit-ru-ni-ku-nu-ti a-ma-kam a-sa-at DUG-ab-~i-la-A-sur DUMU.SAL A-na-ah-i-li ~a-ab-ta-ma a-na ka-ri-im ~a-he-er GAL ri-a-si-ma a-m`
- `5-10 Şehir’in kararına göre fâizli olarak tüccar evinden Mekân, davet ve ziyafetin zararı (için) aldığımız 10 mina gümüşü 11-16 ve fâizini ödeyelim, gümüşü mühürleyelim, Şehir’e gö`
- `is-tu a-wa-tù-ni 12 gdm-ra-ni lu i s"i-im -13 subeitihi-tz lu i ii-im 14 enxdrhid-a 15 kaspam pd-ni-a-ma 16 10 mane s"é-bi-lû ma 17 2 bilâtim annakam 18 1a-ds-a-ma lu-ké-bi-la-ku-m`
- `têrti sa kÿma jâti assumi té-sú-bu istu ~lim illikam asser té-sú-bu paniutim u anni <gap> kaspam sa kÿma jâti ana sibtim ilqeu—nnimma ana té-sú-bi istaqlu abÿ atta belÿ atta ammaka`
- `1 ma-na s GIN KÙ . BABBAR ni<-is-lıa-sû> 4 DIRIG 3`a-du-a-sû as-bu 5 ku-nu-ki-a Dan A-§ur na-d -a-ki-im 6 lu §L-im 1 T FG ù 2 T FG 3`a q`é! (GA)-bit-ul-tim 7 §a a-na şé-ri-a tù-§é-`
- `a-na b`i-na-hu-tim Pi-la-ah-A-sur ù Sû-na-da u-la .s"a ki-ma Sû-na-da i-lu-ku-ma KUG.BAB-BAR 2 MA.NA i0 u4-me i-na .1i-na-hu-tim i-ma-nu-d-ma Pi-la-ah-A-sur i-sa-qal su-ma la is-qd`
