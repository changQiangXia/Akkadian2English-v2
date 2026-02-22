#!/usr/bin/env python3
"""
Clean and audit mined new data for Akkadian -> English finetuning.

Outputs:
1) artifacts/new_data_clean.csv
2) reports/official_train_audit.md
3) reports/new_data_audit_before.md
4) reports/new_data_cleaning_rules.md
5) reports/new_data_audit_after.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OFFICIAL_TRAIN = BASE_DIR / "official_data" / "deep-past-initiative-machine-translation" / "train.csv"
DEFAULT_NEW_DATA = BASE_DIR / "new_data" / "mined_curated_5000_standardized.csv"
DEFAULT_OUT_CLEAN = BASE_DIR / "artifacts" / "new_data_clean.csv"
DEFAULT_REPORT_DIR = BASE_DIR / "reports"


CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")
PRIVATE_USE_RE = re.compile(r"[\uE000-\uF8FF]")
MULTI_SPACE_RE = re.compile(r"\s+")
QUOTE_NOISE_RE = re.compile(r'["“”„`´‘’]')
NOISY_SYMBOL_RE = re.compile(r"[~@#$%^&*|=§«»¡¿‰‡•◊⌉⸢⸣ℵ]")
BIG_GAP_RE = re.compile(r"(\.{3,}|…+|\[\s*(?:\.|…|x|X){2,}\s*\])")
SMALL_GAP_RE = re.compile(r"(\(\s*x+\s*\)|\[\s*x+\s*\]|(?<![A-Za-z0-9])x{1,2}(?![A-Za-z0-9]))", re.IGNORECASE)
GAP_TAG_VARIANT_RE = re.compile(r"(?i)<\s*big[_\s-]*gap\s*>|<\s*gap\s*>")
BRACED_DET_RE = re.compile(r"\{\s*([dDmMfF])\s*\}")
LEFTOVER_BRACKET_RE = re.compile(r"[<>]")

ALLOWED_SYMBOLIC_CHARS = set("<>{}[]()'\"-.,:;/+?!°¼½⅓⅔⅙⅚⁄")


TRANSLIT_REPLACEMENTS = {
    ord("₀"): "0",
    ord("₁"): "1",
    ord("₂"): "2",
    ord("₃"): "3",
    ord("₄"): "4",
    ord("₅"): "5",
    ord("₆"): "6",
    ord("₇"): "7",
    ord("₈"): "8",
    ord("₉"): "9",
    ord("ﬁ"): "fi",
    ord("ﬂ"): "fl",
    ord("—"): "-",
    ord("–"): "-",
    ord("−"): "-",
    ord("_"): "-",
    ord("“"): "'",
    ord("”"): "'",
    ord("„"): "'",
    ord("`"): "'",
    ord("´"): "'",
    ord("‘"): "'",
    ord("’"): "'",
}


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: (v if v is not None else "") for k, v in row.items()})
    return rows


def write_csv_rows(path: Path, rows: Sequence[Dict[str, str]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def quantiles(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {k: 0.0 for k in ("min", "p50", "p90", "p95", "p99", "max")}
    arr = sorted(values)

    def q(p: float) -> float:
        pos = (len(arr) - 1) * p
        lo = math.floor(pos)
        hi = math.ceil(pos)
        if lo == hi:
            return float(arr[int(pos)])
        return float(arr[lo] * (hi - pos) + arr[hi] * (pos - lo))

    return {
        "min": float(arr[0]),
        "p50": q(0.50),
        "p90": q(0.90),
        "p95": q(0.95),
        "p99": q(0.99),
        "max": float(arr[-1]),
    }


def canonical_text(text: str) -> str:
    out = unicodedata.normalize("NFKC", text or "")
    out = MULTI_SPACE_RE.sub(" ", out).strip().lower()
    return out


def balance_braces(text: str) -> Tuple[str, bool]:
    chars = list(text)
    keep = [True] * len(chars)
    stack: List[int] = []
    changed = False

    for i, ch in enumerate(chars):
        if ch == "{":
            stack.append(i)
        elif ch == "}":
            if stack:
                stack.pop()
            else:
                keep[i] = False
                changed = True

    for idx in stack:
        keep[idx] = False
        changed = True

    if not changed:
        return text, False
    balanced = "".join(ch for i, ch in enumerate(chars) if keep[i])
    return balanced, True


def normalize_gap_tags(text: str) -> str:
    out = text
    out = BIG_GAP_RE.sub(" <big_gap> ", out)
    out = SMALL_GAP_RE.sub(" <gap> ", out)

    def _tag_normalizer(match: re.Match[str]) -> str:
        m = match.group(0).lower()
        return " <big_gap> " if "big" in m else " <gap> "

    out = GAP_TAG_VARIANT_RE.sub(_tag_normalizer, out)
    out = out.replace("< gap >", "<gap>").replace("< big_gap >", "<big_gap>")
    return out


def normalize_determinatives(text: str) -> str:
    out = BRACED_DET_RE.sub(lambda m: "{" + m.group(1).lower() + "}", text)

    tokens = out.split()
    if not tokens:
        return out

    def first_alpha(s: str) -> str:
        for ch in s:
            if ch.isalpha():
                return ch
        return ""

    for i, tok in enumerate(tokens):
        if not tok:
            continue
        lead_idx = 0
        while lead_idx < len(tok) and not tok[lead_idx].isalpha():
            lead_idx += 1
        if lead_idx >= len(tok):
            continue
        lead = tok[lead_idx]
        if lead not in {"d", "f", "m"}:
            continue

        rest = tok[lead_idx + 1 :]
        converted = False
        if rest:
            next_alpha = first_alpha(rest)
            if next_alpha and next_alpha.isupper():
                tokens[i] = tok[:lead_idx] + "{" + lead + "}" + rest
                converted = True
        else:
            # standalone d/f/m before uppercase token
            if i + 1 < len(tokens):
                nxt = tokens[i + 1]
                nxt_alpha = first_alpha(nxt)
                if nxt_alpha and nxt_alpha.isupper():
                    tokens[i] = tok[:lead_idx] + "{" + lead + "}"
                    converted = True

        if converted:
            continue

    return " ".join(tokens)


def normalize_transliteration(text: str) -> Tuple[str, List[str]]:
    notes: List[str] = []
    out = unicodedata.normalize("NFKC", text or "")
    out = out.translate(TRANSLIT_REPLACEMENTS)

    if CONTROL_CHAR_RE.search(out):
        out = CONTROL_CHAR_RE.sub(" ", out)
        notes.append("removed_control_chars")
    if PRIVATE_USE_RE.search(out):
        out = PRIVATE_USE_RE.sub(" ", out)
        notes.append("removed_private_use_chars")

    before_gap = out
    out = normalize_gap_tags(out)
    if out != before_gap:
        notes.append("normalized_gap_markers")

    before_det = out
    out = normalize_determinatives(out)
    if out != before_det:
        notes.append("normalized_determinatives")

    if QUOTE_NOISE_RE.search(out):
        out = QUOTE_NOISE_RE.sub("'", out)
        notes.append("normalized_quotes")
    if NOISY_SYMBOL_RE.search(out):
        out = NOISY_SYMBOL_RE.sub(" ", out)
        notes.append("removed_noisy_symbols")

    # Protect canonical tags before generic bracket cleanup.
    out = out.replace("<big_gap>", " __BIG_GAP__ ").replace("<gap>", " __GAP__ ")
    out = LEFTOVER_BRACKET_RE.sub(" ", out)

    out = re.sub(r"\s*-\s*", "-", out)
    out = re.sub(r"[ \t]+", " ", out)

    balanced, changed = balance_braces(out)
    if changed:
        notes.append("balanced_curly_braces")
    out = balanced

    out = out.replace("__BIG_GAP__", "<big_gap>").replace("__GAP__", "<gap>")
    out = re.sub(r"\s*<big_gap>\s*", " <big_gap> ", out)
    out = re.sub(r"\s*<gap>\s*", " <gap> ", out)

    # Adjacent small gaps collapse to big gap.
    for _ in range(3):
        out = re.sub(r"<gap>\s+<gap>", "<big_gap>", out)
        out = re.sub(r"<big_gap>\s+<big_gap>", "<big_gap>", out)
        out = re.sub(r"<big_gap>\s+<gap>", "<big_gap>", out)
        out = re.sub(r"<gap>\s+<big_gap>", "<big_gap>", out)

    out = MULTI_SPACE_RE.sub(" ", out).strip()
    return out, sorted(set(notes))


def normalize_translation(text: str) -> str:
    out = unicodedata.normalize("NFKC", text or "")
    out = out.translate(TRANSLIT_REPLACEMENTS)
    out = CONTROL_CHAR_RE.sub(" ", out)
    out = PRIVATE_USE_RE.sub(" ", out)
    out = MULTI_SPACE_RE.sub(" ", out).strip()
    return out


def count_weird_symbols(text: str) -> int:
    weird = 0
    for ch in text:
        if ch in ALLOWED_SYMBOLIC_CHARS:
            continue
        category = unicodedata.category(ch)
        if category.startswith("C"):
            weird += 1
            continue
        if category in {"So", "Sm", "Sk"}:
            weird += 1
    return weird


def quality_filter(translit: str, translation: str) -> Tuple[bool, str]:
    if not translit:
        return False, "empty_transliteration_after_clean"
    if not translation:
        return False, "empty_translation_after_clean"

    src_tokens = len(translit.split())
    tgt_tokens = len(translation.split())
    if src_tokens < 2:
        return False, "too_short_transliteration_tokens_lt2"
    if tgt_tokens < 2:
        return False, "too_short_translation_tokens_lt2"
    if src_tokens > 140:
        return False, "too_long_transliteration_tokens_gt140"

    src_bytes = len(translit.encode("utf-8"))
    tgt_bytes = len(translation.encode("utf-8"))
    ratio = src_bytes / max(1, tgt_bytes)
    if ratio < 0.20 or ratio > 3.50:
        return False, "src_tgt_ratio_outlier"

    weird_count = count_weird_symbols(translit)
    if weird_count > 0 and weird_count / max(1, len(translit)) > 0.02:
        return False, "too_many_unusual_symbols"

    if translit.count("{") != translit.count("}"):
        return False, "unbalanced_curly_after_clean"
    return True, ""


def audit_rows(
    rows: Sequence[Dict[str, str]],
    name: str,
    official_source_set: Sequence[str] | None = None,
) -> Dict[str, object]:
    translits = [r.get("transliteration", "") for r in rows]
    translations = [r.get("translation", "") for r in rows]

    pair_counter = Counter(
        (canonical_text(r.get("transliteration", "")), canonical_text(r.get("translation", "")))
        for r in rows
    )
    src_counter = Counter(canonical_text(r.get("transliteration", "")) for r in rows)

    src_word_lens = [len(s.split()) for s in translits if s]
    src_char_lens = [len(s) for s in translits if s]
    tgt_word_lens = [len(s.split()) for s in translations if s]
    tgt_char_lens = [len(s) for s in translations if s]

    noisy_examples: List[str] = []
    rows_quote_noise = 0
    rows_ctrl = 0
    rows_private = 0
    rows_unbalanced = 0
    rows_weird_symbol = 0
    rows_gap = 0
    rows_big_gap = 0

    for s in translits:
        has_issue = False
        if QUOTE_NOISE_RE.search(s):
            rows_quote_noise += 1
            has_issue = True
        if CONTROL_CHAR_RE.search(s):
            rows_ctrl += 1
            has_issue = True
        if PRIVATE_USE_RE.search(s):
            rows_private += 1
            has_issue = True
        if s.count("{") != s.count("}"):
            rows_unbalanced += 1
            has_issue = True
        if count_weird_symbols(s) > 0:
            rows_weird_symbol += 1
            has_issue = True
        if "<gap>" in s.lower():
            rows_gap += 1
        if "<big_gap>" in s.lower():
            rows_big_gap += 1
        if has_issue and len(noisy_examples) < 10:
            noisy_examples.append(s[:180])

    overlap_exact = None
    if official_source_set is not None:
        official = set(official_source_set)
        overlap_exact = sum(1 for s in translits if canonical_text(s) in official)

    return {
        "name": name,
        "rows": len(rows),
        "empty_transliteration": sum(1 for s in translits if not s.strip()),
        "empty_translation": sum(1 for s in translations if not s.strip()),
        "duplicate_pair_rows": sum(v - 1 for v in pair_counter.values() if v > 1),
        "duplicate_source_rows": sum(v - 1 for v in src_counter.values() if v > 1),
        "unique_pairs": len(pair_counter),
        "unique_sources": len(src_counter),
        "src_word_len": quantiles(src_word_lens),
        "src_char_len": quantiles(src_char_lens),
        "tgt_word_len": quantiles(tgt_word_lens),
        "tgt_char_len": quantiles(tgt_char_lens),
        "rows_with_quote_noise": rows_quote_noise,
        "rows_with_control_chars": rows_ctrl,
        "rows_with_private_use_chars": rows_private,
        "rows_with_unbalanced_braces": rows_unbalanced,
        "rows_with_weird_symbol": rows_weird_symbol,
        "rows_with_gap": rows_gap,
        "rows_with_big_gap": rows_big_gap,
        "overlap_with_official_exact_source_rows": overlap_exact,
        "noisy_examples": noisy_examples,
    }


def fmt_stats(stats: Dict[str, float]) -> str:
    return (
        f"min={stats['min']:.2f}, p50={stats['p50']:.2f}, p90={stats['p90']:.2f}, "
        f"p95={stats['p95']:.2f}, p99={stats['p99']:.2f}, max={stats['max']:.2f}"
    )


def write_audit_report(path: Path, audit: Dict[str, object], generated_by: str) -> None:
    lines = [
        f"# {audit['name']} 数据审计",
        "",
        f"- 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 生成脚本: `{generated_by}`",
        f"- 样本数: `{audit['rows']}`",
        "",
        "## 完整性与重复",
        "",
        f"- transliteration 空值: `{audit['empty_transliteration']}`",
        f"- translation 空值: `{audit['empty_translation']}`",
        f"- 完全重复对 (src+tgt) 冗余行: `{audit['duplicate_pair_rows']}`",
        f"- src 重复冗余行: `{audit['duplicate_source_rows']}`",
        f"- 唯一 src+tgt 对: `{audit['unique_pairs']}`",
        f"- 唯一 src: `{audit['unique_sources']}`",
        "",
        "## 长度分布",
        "",
        f"- src 词数: `{fmt_stats(audit['src_word_len'])}`",
        f"- src 字符数: `{fmt_stats(audit['src_char_len'])}`",
        f"- tgt 词数: `{fmt_stats(audit['tgt_word_len'])}`",
        f"- tgt 字符数: `{fmt_stats(audit['tgt_char_len'])}`",
        "",
        "## 格式与噪声",
        "",
        f"- 含 `<gap>` 的行数: `{audit['rows_with_gap']}`",
        f"- 含 `<big_gap>` 的行数: `{audit['rows_with_big_gap']}`",
        f"- 含引号类噪声的行数: `{audit['rows_with_quote_noise']}`",
        f"- 含控制字符的行数: `{audit['rows_with_control_chars']}`",
        f"- 含私有区字符的行数: `{audit['rows_with_private_use_chars']}`",
        f"- 花括号不平衡行数: `{audit['rows_with_unbalanced_braces']}`",
        f"- 含非常规 Unicode 符号行数: `{audit['rows_with_weird_symbol']}`",
    ]

    if audit["overlap_with_official_exact_source_rows"] is not None:
        overlap = int(audit["overlap_with_official_exact_source_rows"])
        ratio = overlap / max(1, int(audit["rows"]))
        lines.extend(
            [
                "",
                "## 与官方 train 重合度",
                "",
                f"- exact source overlap 行数: `{overlap}`",
                f"- exact source overlap 比例: `{ratio:.4f}`",
            ]
        )

    noisy_examples: List[str] = list(audit["noisy_examples"])
    if noisy_examples:
        lines.extend(["", "## 噪声样本示例", ""])
        for ex in noisy_examples:
            lines.append(f"- `{ex}`")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_cleaning_rules_report(
    path: Path,
    total_rows: int,
    kept_rows: int,
    removed_counter: Counter[str],
    notes_counter: Counter[str],
) -> None:
    removed_total = total_rows - kept_rows
    lines = [
        "# new_data 清洗规则说明",
        "",
        f"- 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 输入样本数: `{total_rows}`",
        f"- 输出样本数: `{kept_rows}`",
        f"- 过滤样本数: `{removed_total}`",
        "",
        "## 清洗目标",
        "",
        "- 尽量保留信息，同时向官方 train 风格对齐。",
        "- 统一 `<gap>` / `<big_gap>` 标记，修复 determinative 花括号格式。",
        "- 做最小必要字符归一，避免把可用的古文字转写特征误删。",
        "",
        "## 规则明细",
        "",
        "1. Unicode 归一化与字符清理:",
        "- `NFKC` 归一化。",
        "- 处理控制字符、私有区字符、连字（`ﬁ/ﬂ`）与下标数字（`₀-₉`）。",
        "- 统一破折号/下划线到 `-`，统一引号到 `'`。",
        "",
        "2. 缺失标记标准化:",
        "- `...`、`…`、`[...]/[xx]` 等统一映射为 `<big_gap>`。",
        "- `x/xx/[x]/(x)` 等占位统一映射为 `<gap>`。",
        "- 连续 `<gap>` 折叠为 `<big_gap>`。",
        "",
        "3. determinative 与花括号:",
        "- 统一 `{ D }`/`{d}` 为 `{d}`（`d/f/m` 同理）。",
        "- 对明显裸写 determinative（如 `dUTU`）转为 `{d}UTU`。",
        "- 自动移除不配对花括号（只移除无法配对的括号本身）。",
        "",
        "4. 质量过滤阈值（依据: 避免极端异常样本污染微调）:",
        "- transliteration token 数 `<2` 或 `>140` 的样本过滤。",
        "- translation token 数 `<2` 的样本过滤。",
        "- `src_bytes/tgt_bytes` 不在 `[0.20, 3.50]` 的样本过滤。",
        "- 非常规符号占比 `>2%` 的样本过滤。",
        "",
        "## 过滤原因计数",
        "",
    ]

    if removed_counter:
        for reason, cnt in removed_counter.most_common():
            lines.append(f"- `{reason}`: `{cnt}`")
    else:
        lines.append("- 无过滤样本")

    lines.extend(["", "## 触发的清洗动作计数", ""])
    if notes_counter:
        for note, cnt in notes_counter.most_common():
            lines.append(f"- `{note}`: `{cnt}`")
    else:
        lines.append("- 无清洗动作")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(
    official_train_csv: Path,
    new_data_csv: Path,
    out_clean_csv: Path,
    report_dir: Path,
) -> None:
    official_rows = read_csv_rows(official_train_csv)
    new_rows = read_csv_rows(new_data_csv)

    official_audit = audit_rows(official_rows, "官方 train", official_source_set=None)
    official_source_set = [canonical_text(r.get("transliteration", "")) for r in official_rows]
    new_before_audit = audit_rows(new_rows, "new_data 清洗前", official_source_set=official_source_set)

    cleaned_rows: List[Dict[str, str]] = []
    removed_counter: Counter[str] = Counter()
    notes_counter: Counter[str] = Counter()
    seen_pair = set()

    for idx, row in enumerate(new_rows, start=1):
        src_raw = row.get("transliteration", "")
        tgt_raw = row.get("translation", "")

        src_clean, notes = normalize_transliteration(src_raw)
        tgt_clean = normalize_translation(tgt_raw)
        notes_counter.update(notes)

        ok, reason = quality_filter(src_clean, tgt_clean)
        if not ok:
            removed_counter[reason] += 1
            continue

        pair_key = (canonical_text(src_clean), canonical_text(tgt_clean))
        if pair_key in seen_pair:
            removed_counter["duplicate_after_clean"] += 1
            continue
        seen_pair.add(pair_key)

        src_bytes = len(src_clean.encode("utf-8"))
        tgt_bytes = len(tgt_clean.encode("utf-8"))
        ratio = src_bytes / max(1, tgt_bytes)
        gap_count = src_clean.lower().count("<gap>") + src_clean.lower().count("<big_gap>")
        word_count = len(src_clean.split())

        cleaned_rows.append(
            {
                "sample_id": f"newclean-{idx:05d}",
                "transliteration": src_clean,
                "translation": tgt_clean,
                "src_bytes": str(src_bytes),
                "tgt_bytes": str(tgt_bytes),
                "ratio": f"{ratio:.6f}",
                "gap_count": str(gap_count),
                "word_count": str(word_count),
                "source_dataset": "mined_curated_5000_standardized",
                "cleaning_notes": "|".join(notes),
            }
        )

    write_csv_rows(
        out_clean_csv,
        cleaned_rows,
        [
            "sample_id",
            "transliteration",
            "translation",
            "src_bytes",
            "tgt_bytes",
            "ratio",
            "gap_count",
            "word_count",
            "source_dataset",
            "cleaning_notes",
        ],
    )

    new_after_audit = audit_rows(cleaned_rows, "new_data 清洗后", official_source_set=official_source_set)

    report_dir.mkdir(parents=True, exist_ok=True)
    write_audit_report(
        report_dir / "official_train_audit.md",
        official_audit,
        generated_by="scripts/clean_new_data.py",
    )
    write_audit_report(
        report_dir / "new_data_audit_before.md",
        new_before_audit,
        generated_by="scripts/clean_new_data.py",
    )
    write_audit_report(
        report_dir / "new_data_audit_after.md",
        new_after_audit,
        generated_by="scripts/clean_new_data.py",
    )
    write_cleaning_rules_report(
        report_dir / "new_data_cleaning_rules.md",
        total_rows=len(new_rows),
        kept_rows=len(cleaned_rows),
        removed_counter=removed_counter,
        notes_counter=notes_counter,
    )

    summary = {
        "official_rows": len(official_rows),
        "new_rows_before": len(new_rows),
        "new_rows_after": len(cleaned_rows),
        "removed_rows": len(new_rows) - len(cleaned_rows),
        "removed_by_reason": dict(removed_counter),
        "cleaning_notes_count": dict(notes_counter),
        "output_clean_csv": str(out_clean_csv),
        "report_dir": str(report_dir),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and audit mined Akkadian data.")
    parser.add_argument("--official_train_csv", type=Path, default=DEFAULT_OFFICIAL_TRAIN)
    parser.add_argument("--new_data_csv", type=Path, default=DEFAULT_NEW_DATA)
    parser.add_argument("--out_clean_csv", type=Path, default=DEFAULT_OUT_CLEAN)
    parser.add_argument("--report_dir", type=Path, default=DEFAULT_REPORT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(
        official_train_csv=args.official_train_csv,
        new_data_csv=args.new_data_csv,
        out_clean_csv=args.out_clean_csv,
        report_dir=args.report_dir,
    )


if __name__ == "__main__":
    main()
