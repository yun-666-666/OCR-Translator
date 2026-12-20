"""Repeatable Hy-MT2 English-to-Chinese game/OCR benchmark."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from collections import Counter
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "benchmarks" / "hy_mt2_en_zh_game.jsonl"
PROTECTED_TOKEN_RE = re.compile(
    r"\{[^{}\r\n]+\}|%(?:\d+\$)?[-+#0']*\d*(?:\.\d+)?[diouxXeEfFgGcs]"
    r"|</?[^<>\r\n]+>|\[[A-Z0-9_:-]+\]"
)
MARKER_PREFIX = "ZXQKEEP"
MARKER_SUFFIX = "QXZ"
DETERMINISTIC_PROFILES = ("optimized", "lexicon", "compact", "direct", "minimal")


def load_corpus(path: Path) -> list[dict]:
    samples = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            sample = json.loads(line)
            if not sample.get("source") or not sample.get("reference"):
                raise ValueError(f"Invalid sample at {path}:{line_number}")
            samples.append(sample)
    if not samples:
        raise ValueError(f"No benchmark samples found in {path}")
    return samples


def mask_protected_tokens(text: str) -> tuple[str, list[str]]:
    protected: list[str] = []

    def replace(match: re.Match[str]) -> str:
        marker = f"{MARKER_PREFIX}{len(protected)}{MARKER_SUFFIX}"
        protected.append(match.group(0))
        return marker

    return PROTECTED_TOKEN_RE.sub(replace, text), protected


def restore_protected_tokens(text: str, protected: list[str]) -> str:
    for index, token in enumerate(protected):
        text = text.replace(f"{MARKER_PREFIX}{index}{MARKER_SUFFIX}", token)
    return text


def repair_protected_tokens(source_text: str, translated_text: str) -> str:
    source_tokens = PROTECTED_TOKEN_RE.findall(source_text)
    if not source_tokens:
        return translated_text
    translated_tokens = PROTECTED_TOKEN_RE.findall(translated_text)
    if len(translated_tokens) != len(source_tokens):
        return translated_text

    remaining = Counter(source_tokens)
    replacements: list[str | None] = []
    unmatched_indexes = []
    for token in translated_tokens:
        if remaining[token] > 0:
            remaining[token] -= 1
            replacements.append(token)
        else:
            unmatched_indexes.append(len(replacements))
            replacements.append(None)

    missing_tokens = []
    remaining_copy = remaining.copy()
    for token in source_tokens:
        if remaining_copy[token] > 0:
            missing_tokens.append(token)
            remaining_copy[token] -= 1

    if not unmatched_indexes:
        return translated_text
    if len(unmatched_indexes) != 1 or len(missing_tokens) != 1:
        return translated_text
    replacements[unmatched_indexes[0]] = missing_tokens[0]
    replacement_iter = iter(replacements)
    return PROTECTED_TOKEN_RE.sub(lambda _match: next(replacement_iter), translated_text)


def repair_chinese_placeholder_units(source_text: str, translated_text: str) -> str:
    units = {"ms": "毫秒", "s": "秒"}
    for match in re.finditer(r"(\{[^{}\r\n]+\})(ms|s)\b", source_text):
        token, source_unit = match.groups()
        token_index = translated_text.find(token)
        if token_index < 0:
            continue
        tail_index = token_index + len(token)
        if re.match(r"\s*(?:毫秒|秒)", translated_text[tail_index:]):
            continue
        translated_text = (
            translated_text[:tail_index]
            + units[source_unit]
            + translated_text[tail_index:]
        )
    return translated_text


def terminology_hints(source: str, expanded: bool = False) -> list[tuple[str, str]]:
    hints = []
    lowered = source.casefold()
    if "inventory" in lowered:
        hints.append(("inventory", "物品栏"))
    if "critical hit" in lowered:
        hints.append(("critical hit", "暴击"))
    if "save point" in lowered:
        hints.append(("save point", "存档点"))
    if expanded:
        if "mana" in lowered:
            hints.append(("mana", "法力"))
        if "no signal" in lowered:
            hints.append(("no signal", "无信号"))
        if re.search(r"\bparty\b", lowered):
            hints.append(("party", "队伍"))
    return hints


def build_prompt(source: str, protected: bool, profile: str = "optimized") -> str:
    hints = terminology_hints(source, expanded=profile == "lexicon")
    if profile == "compact":
        parts = []
        if hints:
            parts.append("术语：" + "；".join(f"{source_term}={target_term}" for source_term, target_term in hints))
        requirements = [
            "译成简体中文，只输出译文",
            "自然简洁，使用游戏界面术语",
            "保留占位符、标签、数字、按键和换行",
        ]
        if protected:
            requirements.append("ZXQKEEP数字QXZ 必须原样保留")
        parts.append("；".join(requirements) + "：\n" + source)
        return "\n".join(parts)

    if profile == "direct":
        requirements = (
            "Translate into Simplified Chinese. Output only the translation. "
            "Use concise natural game terminology; preserve placeholders, tags, "
            "numbers, key names, and line breaks."
        )
        if protected:
            requirements += " Keep every ZXQKEEP-number-QXZ marker unchanged."
        if hints:
            requirements += " Use terms: " + "; ".join(
                f"{source_term}={target_term}" for source_term, target_term in hints
            ) + "."
        return f"{requirements}\n\n{source}"

    if profile == "minimal":
        return (
            "Translate the following segment into Simplified Chinese, "
            f"without additional explanation.\n\n{source}"
        )

    requirements = ["使用自然、简洁、符合电子游戏界面的术语"]
    if protected:
        requirements.append("ZXQKEEP数字QXZ 是不可修改的占位符，必须原样保留")
    requirements.append(
        "Translate naturally and concisely. Preserve meaning, tone, names, and terminology; "
        "use context only when needed."
    )
    parts = []
    if hints:
        parts.append(
            "参考下面的翻译：\n"
            + "\n".join(
                f"{source_term} 翻译成 {target_term}"
                for source_term, target_term in hints
            )
        )
    parts.append("额外要求：" + "；".join(requirements) + "。")
    parts.append(
        "将以下文本翻译为Simplified Chinese，注意只需要输出翻译后的结果，不要额外解释："
        f"\n\n{source}"
    )
    return "\n\n".join(parts)


def build_payload(model: str, source: str, profile: str) -> tuple[dict, list[str]]:
    if profile == "baseline":
        prompt_source = source
        protected: list[str] = []
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": build_prompt(prompt_source, False)},
        ]
        generation = {
            "temperature": 0.7,
            "top_k": 20,
            "top_p": 0.6,
            "repeat_penalty": 1.05,
        }
    elif profile in DETERMINISTIC_PROFILES:
        prompt_source = source
        protected = []
        messages = [
            {
                "role": "user",
                "content": build_prompt(prompt_source, False, profile),
            }
        ]
        generation = {
            "temperature": 0,
            "top_k": 1,
            "top_p": 1.0,
            "repeat_penalty": 1.05,
        }
    else:
        raise ValueError(f"Unknown profile: {profile}")

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": min(256, max(32, len(source) * 2)),
        "stream": False,
        **generation,
    }
    return payload, protected


def clean_translation(text: str, protected: list[str], source: str, profile: str) -> str:
    text = restore_protected_tokens(str(text).strip(), protected)
    if profile in DETERMINISTIC_PROFILES:
        text = repair_protected_tokens(source, text)
        text = repair_chinese_placeholder_units(source, text)
    text = re.sub(r"^(?:translation|译文|翻译)\s*[:：]\s*", "", text, flags=re.I)
    for opening, closing in (("\"", "\""), ("'", "'"), ("“", "”"), ("‘", "’")):
        if len(text) >= 2 and text.startswith(opening) and text.endswith(closing):
            text = text[len(opening) : -len(closing)].strip()
            break
    return text


def char_ngram_f1(candidate: str, reference: str, n: int = 2) -> float:
    def ngrams(value: str) -> Counter:
        value = re.sub(r"\s+", "", value)
        return Counter(value[index : index + n] for index in range(max(0, len(value) - n + 1)))

    candidate_ngrams = ngrams(candidate)
    reference_ngrams = ngrams(reference)
    overlap = sum((candidate_ngrams & reference_ngrams).values())
    precision = overlap / max(1, sum(candidate_ngrams.values()))
    recall = overlap / max(1, sum(reference_ngrams.values()))
    return 2 * precision * recall / max(1e-12, precision + recall)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1))
    return ordered[index]


def evaluate_output(sample: dict, output: str) -> dict:
    must_contain = [str(value) for value in sample.get("must_contain", [])]
    protected = PROTECTED_TOKEN_RE.findall(str(sample["source"]))
    term_pass = all(term in output for term in must_contain)
    protected_pass = all(token in output for token in protected)
    has_chinese = bool(re.search(r"[\u3400-\u9fff]", output))
    char_f1 = char_ngram_f1(output, str(sample["reference"]))
    combined = (
        0.70 * char_f1
        + 0.15 * float(term_pass)
        + 0.10 * float(protected_pass)
        + 0.05 * float(has_chinese)
    )
    return {
        "char2_f1": char_f1,
        "term_pass": term_pass,
        "protected_pass": protected_pass,
        "has_chinese": has_chinese,
        "combined": combined,
    }


def run_request(
    session: requests.Session,
    endpoint: str,
    model: str,
    sample: dict,
    profile: str,
    run_number: int,
    timeout: float,
) -> dict:
    payload, protected = build_payload(model, str(sample["source"]), profile)
    started = time.perf_counter()
    response = session.post(endpoint, json=payload, timeout=timeout)
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    response_data = response.json()
    content = response_data["choices"][0]["message"]["content"]
    output = clean_translation(content, protected, str(sample["source"]), profile)
    quality = evaluate_output(sample, output)
    usage = response_data.get("usage") or {}
    return {
        "run": run_number,
        "id": sample["id"],
        "category": sample.get("category"),
        "source": sample["source"],
        "reference": sample["reference"],
        "output": output,
        "seconds": elapsed,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        **quality,
    }


def summarize_profile(profile: str, samples: list[dict], records: list[dict]) -> dict:
    durations = [record["seconds"] for record in records]
    summary = {
        "profile": profile,
        "samples": len(samples),
        "requests": len(records),
        "median_seconds": statistics.median(durations),
        "p90_seconds": percentile(durations, 0.90),
        "mean_seconds": statistics.mean(durations),
        "mean_prompt_tokens": statistics.mean(record["prompt_tokens"] for record in records),
        "mean_completion_tokens": statistics.mean(record["completion_tokens"] for record in records),
        "char2_f1": statistics.mean(record["char2_f1"] for record in records),
        "term_pass_rate": statistics.mean(float(record["term_pass"]) for record in records),
        "protected_pass_rate": statistics.mean(float(record["protected_pass"]) for record in records),
        "combined_quality": statistics.mean(record["combined"] for record in records),
    }
    return {"summary": summary, "records": records}


def run_profile(endpoint: str, model: str, samples: list[dict], profile: str, runs: int, timeout: float) -> dict:
    session = requests.Session()
    records = [
        run_request(session, endpoint, model, sample, profile, run_index + 1, timeout)
        for run_index in range(runs)
        for sample in samples
    ]
    return summarize_profile(profile, samples, records)


def run_profiles_interleaved(
    endpoint: str,
    model: str,
    samples: list[dict],
    profiles: list[str] | tuple[str, ...],
    runs: int,
    timeout: float,
) -> list[dict]:
    session = requests.Session()
    records_by_profile = {profile: [] for profile in profiles}
    for run_index in range(runs):
        ordered_profiles = list(profiles)
        if run_index % 2:
            ordered_profiles.reverse()
        for sample_index, sample in enumerate(samples):
            sample_profiles = ordered_profiles
            if sample_index % 2:
                sample_profiles = list(reversed(ordered_profiles))
            for profile in sample_profiles:
                records_by_profile[profile].append(
                    run_request(
                        session,
                        endpoint,
                        model,
                        sample,
                        profile,
                        run_index + 1,
                        timeout,
                    )
                )
    return [
        summarize_profile(profile, samples, records_by_profile[profile])
        for profile in profiles
    ]


def print_markdown(results: list[dict]) -> None:
    print("\n| Profile | Requests | Prompt tok | Median | P90 | Char-2 F1 | Terms | Protected | Combined |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for result in results:
        summary = result["summary"]
        print(
            f"| {summary['profile']} | {summary['requests']} | "
            f"{summary['mean_prompt_tokens']:.1f} | "
            f"{summary['median_seconds']:.3f}s | {summary['p90_seconds']:.3f}s | "
            f"{summary['char2_f1']:.3f} | {summary['term_pass_rate']:.1%} | "
            f"{summary['protected_pass_rate']:.1%} | {summary['combined_quality']:.3f} |"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8011/v1/chat/completions")
    parser.add_argument("--model", default="hy-mt2-1.8b-q8")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=("baseline", *DETERMINISTIC_PROFILES),
        default=("baseline", "optimized"),
    )
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--interleave",
        action="store_true",
        help="alternate profiles per sample to reduce time/order drift",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    samples = load_corpus(args.corpus)
    if args.interleave:
        results = run_profiles_interleaved(
            args.endpoint,
            args.model,
            samples,
            args.profiles,
            args.runs,
            args.timeout,
        )
    else:
        results = [
            run_profile(args.endpoint, args.model, samples, profile, args.runs, args.timeout)
            for profile in args.profiles
        ]
    resolved_corpus = args.corpus.resolve()
    try:
        corpus_label = str(resolved_corpus.relative_to(ROOT))
    except ValueError:
        corpus_label = str(resolved_corpus)
    payload = {
        "endpoint": args.endpoint,
        "model": args.model,
        "corpus": corpus_label,
        "runs": args.runs,
        "interleaved": args.interleave,
        "generated_at_unix": time.time(),
        "results": results,
    }
    print_markdown(results)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
            newline="\n",
        )
        print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
