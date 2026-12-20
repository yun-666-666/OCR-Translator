"""Benchmark one configured Custom AI profile on an English-to-Chinese corpus."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from custom_ai import CustomAIProfileManager, CustomAIProvider
from tools.benchmark_hy_mt2 import evaluate_output, load_corpus, percentile


DEFAULT_CORPUS = ROOT / "benchmarks" / "hy_mt2_en_zh_game_holdout.jsonl"
DEFAULT_PROFILES = ROOT / "custom_ai_profiles.json"
DEFAULT_CUSTOM_PROMPT = ROOT / "custom_prompt.txt"


def usage_value(usage: dict, *keys: str) -> int:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, (int, float)):
            return int(value)
    return 0


def profile_public_metadata(profile: dict) -> dict:
    return {
        "name": profile.get("name"),
        "model": profile.get("model"),
        "host": urlsplit(str(profile.get("base_url") or "")).hostname or "",
        "wire_api": profile.get("wire_api"),
        "structured_output_mode": profile.get("structured_output_mode"),
        "reasoning_effort": profile.get("reasoning_effort"),
    }


def summarize(records: list[dict]) -> dict:
    durations = [record["seconds"] for record in records]
    return {
        "samples": len(records),
        "median_seconds": statistics.median(durations),
        "p90_seconds": percentile(durations, 0.90),
        "mean_seconds": statistics.mean(durations),
        "char2_f1": statistics.mean(record["char2_f1"] for record in records),
        "term_pass_rate": statistics.mean(float(record["term_pass"]) for record in records),
        "protected_pass_rate": statistics.mean(float(record["protected_pass"]) for record in records),
        "combined_quality": statistics.mean(record["combined"] for record in records),
        "mean_input_tokens": statistics.mean(record["input_tokens"] for record in records),
        "mean_output_tokens": statistics.mean(record["output_tokens"] for record in records),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-file", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--custom-prompt-file", type=Path, default=DEFAULT_CUSTOM_PROMPT)
    parser.add_argument("--source-lang", default="English")
    parser.add_argument("--target-lang", default="Simplified Chinese")
    parser.add_argument("--latency-mode", choices=("none", "safe", "stream"), default="stream")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--offset must be non-negative and --limit must be positive")
    if "chinese" not in args.target_lang.casefold():
        parser.error("the current quality scorer requires a Chinese target language")

    manager = CustomAIProfileManager(args.profile_file)
    profile = next(
        (
            candidate
            for candidate in manager.list_profiles(enabled_only=True)
            if candidate.get("name") == args.profile_name
        ),
        None,
    )
    if not profile:
        raise RuntimeError(f"Enabled Custom AI profile not found: {args.profile_name}")
    if not str(profile.get("api_key") or ""):
        raise RuntimeError(f"Custom AI profile has no readable credential: {args.profile_name}")

    samples = load_corpus(args.corpus)
    selected = samples[args.offset :]
    if args.limit is not None:
        selected = selected[: args.limit]
    if not selected:
        raise RuntimeError("The selected corpus slice is empty")

    custom_prompt = args.custom_prompt_file.read_text(encoding="utf-8-sig").strip()
    provider = CustomAIProvider(timeout=args.timeout)
    records = []
    for sample_index, sample in enumerate(selected, args.offset + 1):
        started = time.perf_counter()
        translation, usage, provider_seconds = provider.translate(
            profile,
            str(sample["source"]),
            args.source_lang,
            args.target_lang,
            custom_prompt=custom_prompt,
            context=None,
            keep_linebreaks=False,
            latency_mode=args.latency_mode,
            timeout_seconds=args.timeout,
        )
        wall_seconds = time.perf_counter() - started
        quality = evaluate_output(sample, translation)
        records.append(
            {
                "sample_index": sample_index,
                "id": sample["id"],
                "category": sample.get("category"),
                "source": sample["source"],
                "reference": sample["reference"],
                "output": translation,
                "seconds": wall_seconds,
                "provider_seconds": provider_seconds,
                "input_tokens": usage_value(usage, "input_tokens", "prompt_tokens"),
                "output_tokens": usage_value(usage, "output_tokens", "completion_tokens"),
                **quality,
            }
        )
        print(
            f"[{sample_index}/{len(samples)}] {sample['id']}: "
            f"{wall_seconds:.3f}s quality={quality['combined']:.3f}"
        )

    result = {
        "generated_at_unix": time.time(),
        "profile": profile_public_metadata(profile),
        "source_lang": args.source_lang,
        "target_lang": args.target_lang,
        "latency_mode": args.latency_mode,
        "corpus": str(args.corpus.resolve()),
        "offset": args.offset,
        "limit": args.limit,
        "summary": summarize(records),
        "records": records,
    }
    summary = result["summary"]
    print(
        "Summary: "
        f"samples={summary['samples']} median={summary['median_seconds']:.3f}s "
        f"p90={summary['p90_seconds']:.3f}s quality={summary['combined_quality']:.3f} "
        f"terms={summary['term_pass_rate']:.1%} protected={summary['protected_pass_rate']:.1%}"
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
            newline="\n",
        )
        print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
