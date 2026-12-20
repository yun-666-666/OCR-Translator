"""Benchmark the local screenshot -> RapidOCR -> Hy-MT2 -> display path."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rapid_ocr_backend import RapidOCRSettings, get_rapidocr_engine, recognize_with_rapidocr
from translation_utils import post_process_translation_text
from worker_ocr import OcrStabilityGate


SAMPLES = (
    "Press E to open your inventory.",
    "Critical hit chance increased by 15%.",
    "The gate won't open until all enemies are defeated.",
    "Are you sure you want to overwrite Slot 2?",
    "No signal. Reconnecting...",
    "We should head back before nightfall.",
)
FONT_CANDIDATES = (
    Path(r"C:\Windows\Fonts\segoeui.ttf"),
    Path(r"C:\Windows\Fonts\arial.ttf"),
)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1))
    return ordered[index]


def summarize(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "median_seconds": None, "p90_seconds": None, "mean_seconds": None}
    return {
        "count": len(values),
        "median_seconds": statistics.median(values),
        "p90_seconds": percentile(values, 0.90),
        "mean_seconds": statistics.mean(values),
    }


def load_font(size: int) -> ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def build_game_frame(text: str, style_index: int) -> tuple[Image.Image, tuple[int, int, int, int]]:
    desktop = Image.new("RGB", (1280, 720), color=(18, 22, 30))
    draw = ImageDraw.Draw(desktop)
    region = (170, 445, 1110, 625)
    palettes = (
        ((5, 8, 14), (245, 245, 245)),
        ((22, 18, 8), (255, 221, 90)),
        ((8, 18, 28), (185, 232, 255)),
    )
    background, foreground = palettes[style_index % len(palettes)]
    draw.rounded_rectangle(region, radius=18, fill=background, outline=(95, 105, 120), width=2)
    font = load_font(34 if len(text) < 45 else 29)
    draw.text((region[0] + 34, region[1] + 60), text, font=font, fill=foreground)
    return desktop, region


def normalize_ocr_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().casefold()


def ocr_similarity(source: str, recognized: str) -> float:
    return SequenceMatcher(None, normalize_ocr_text(source), normalize_ocr_text(recognized)).ratio()


def translation_payload(source_text: str) -> dict:
    return {
        "model": "hy-mt2-1.8b-q8-fast",
        "messages": [
            {
                "role": "system",
                "content": "Translate from English to Simplified Chinese.\nPreserve line breaks: no.",
            },
            {
                "role": "system",
                "content": (
                    "User custom instruction:\nTranslate naturally and concisely. "
                    "Preserve meaning, tone, names, and terminology; use context only when needed."
                ),
            },
            {"role": "user", "content": source_text},
        ],
        "stream": False,
    }


def endpoint_available(session: requests.Session, endpoint: str) -> bool:
    health_url = endpoint.split("/v1/", 1)[0].rstrip("/") + "/health"
    try:
        response = session.get(health_url, timeout=2)
        return response.ok and response.json().get("status") == "ok"
    except Exception:
        return False


def run_pipeline(samples: tuple[str, ...], repeat: int, endpoint: str, require_translation: bool) -> dict:
    settings = RapidOCRSettings()
    frames = [build_game_frame(text, index) for index, text in enumerate(samples)]

    cold_started = time.perf_counter()
    get_rapidocr_engine()
    cold_engine_seconds = time.perf_counter() - cold_started
    warm_crop = frames[0][0].crop(frames[0][1])
    recognize_with_rapidocr(warm_crop, settings)

    session = requests.Session()
    translation_ready = endpoint_available(session, endpoint)
    if require_translation and not translation_ready:
        raise RuntimeError(f"Translation endpoint is unavailable: {endpoint}")

    records = []
    for run_index in range(repeat):
        for sample_index, source in enumerate(samples):
            desktop, region = frames[sample_index]
            total_started = time.perf_counter()

            stage_started = time.perf_counter()
            screenshot = desktop.crop(region)
            capture_seconds = time.perf_counter() - stage_started

            stage_started = time.perf_counter()
            recognized, lines = recognize_with_rapidocr(screenshot, settings)
            ocr_seconds = time.perf_counter() - stage_started

            stage_started = time.perf_counter()
            gate = OcrStabilityGate()
            decision = gate.evaluate(recognized, now=0.0)
            stability_seconds = time.perf_counter() - stage_started

            translation = None
            translation_seconds = None
            display_seconds = None
            if translation_ready and recognized.strip():
                stage_started = time.perf_counter()
                response = session.post(
                    endpoint,
                    json=translation_payload(recognized),
                    timeout=30,
                )
                translation_seconds = time.perf_counter() - stage_started
                response.raise_for_status()
                translation = response.json()["choices"][0]["message"]["content"]

                stage_started = time.perf_counter()
                translation = post_process_translation_text(translation)
                display_seconds = time.perf_counter() - stage_started

            total_seconds = time.perf_counter() - total_started
            records.append(
                {
                    "run": run_index + 1,
                    "sample": sample_index + 1,
                    "source": source,
                    "recognized": recognized,
                    "translation": translation,
                    "ocr_lines": len(lines),
                    "ocr_similarity": ocr_similarity(source, recognized),
                    "stability_action": decision.action,
                    "capture_seconds": capture_seconds,
                    "ocr_seconds": ocr_seconds,
                    "stability_seconds": stability_seconds,
                    "translation_seconds": translation_seconds,
                    "display_seconds": display_seconds,
                    "total_seconds": total_seconds,
                }
            )

    stage_fields = (
        "capture_seconds",
        "ocr_seconds",
        "stability_seconds",
        "translation_seconds",
        "display_seconds",
        "total_seconds",
    )
    summary = {
        "cold_engine_seconds": cold_engine_seconds,
        "translation_ready": translation_ready,
        "ocr_similarity_mean": statistics.mean(record["ocr_similarity"] for record in records),
        "stages": {
            field: summarize([record[field] for record in records if record[field] is not None])
            for field in stage_fields
        },
    }
    return {"summary": summary, "records": records}


def measure_preview_contention(frame: Image.Image, settings: RapidOCRSettings, formal_calls: int) -> dict:
    def formal_run(with_preview: bool) -> list[float]:
        stop = threading.Event()
        preview_thread = None
        if with_preview:
            def preview_loop() -> None:
                while not stop.is_set():
                    recognize_with_rapidocr(frame, settings)
                    stop.wait(0.5)

            preview_thread = threading.Thread(target=preview_loop, name="BenchmarkPreviewOCR", daemon=True)
            preview_thread.start()

        durations = []
        try:
            for _ in range(formal_calls):
                started = time.perf_counter()
                recognize_with_rapidocr(frame, settings)
                durations.append(time.perf_counter() - started)
                time.sleep(0.05)
        finally:
            stop.set()
            if preview_thread is not None:
                preview_thread.join(timeout=5)
        return durations

    formal_only = formal_run(False)
    with_preview = formal_run(True)
    return {
        "formal_only": summarize(formal_only),
        "with_preview": summarize(with_preview),
    }


def analyze_debug_log(path: Path) -> dict:
    resolved_path = path.resolve()
    try:
        path_label = str(resolved_path.relative_to(ROOT))
    except ValueError:
        path_label = str(resolved_path)
    if not path.exists():
        return {"path": path_label, "present": False}
    text = path.read_text(encoding="utf-8", errors="replace")
    patterns = {
        "capture_seconds": r"LATENCY: capture backend=.*? took ([0-9.]+)s",
        "rapidocr_seconds": r"RapidOCR OCR took ([0-9.]+)s",
        "local_translation_seconds": r"custom_ai post provider=本地 Hy-MT2 .*?duration=([0-9.]+)s",
    }
    result = {"path": path_label, "present": True}
    for key, pattern in patterns.items():
        values = [float(value) for value in re.findall(pattern, text)]
        result[key] = summarize(values)
    result["unified_cache_hits"] = len(re.findall(r"Unified cache HIT: custom_ai", text))
    result["duplicate_inflight_skips"] = len(re.findall(r"duplicate[/ -]in[- ]?flight", text, flags=re.I))
    return result


def print_summary(result: dict) -> None:
    summary = result["pipeline"]["summary"]
    print("| Stage | Count | Median | P90 | Mean |")
    print("|---|---:|---:|---:|---:|")
    for field, values in summary["stages"].items():
        if not values["count"]:
            continue
        print(
            f"| {field} | {values['count']} | {values['median_seconds']:.4f}s | "
            f"{values['p90_seconds']:.4f}s | {values['mean_seconds']:.4f}s |"
        )
    contention = result["preview_contention"]
    print("\nPreview contention:")
    for name, values in contention.items():
        print(
            f"- {name}: median={values['median_seconds']:.4f}s "
            f"p90={values['p90_seconds']:.4f}s"
        )
    print(f"- OCR similarity mean: {summary['ocr_similarity_mean']:.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--translation-endpoint", default="http://127.0.0.1:8012/v1/chat/completions")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--formal-calls", type=int, default=8)
    parser.add_argument("--require-translation", action="store_true")
    parser.add_argument("--debug-log", type=Path, default=ROOT / "translator_debug.log")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeat < 1 or args.formal_calls < 1:
        parser.error("--repeat and --formal-calls must be at least 1")

    pipeline = run_pipeline(SAMPLES, args.repeat, args.translation_endpoint, args.require_translation)
    # Use a fresh deterministic frame for the lock-contention comparison.
    desktop, region = build_game_frame(SAMPLES[2], 0)
    contention = measure_preview_contention(
        desktop.crop(region),
        RapidOCRSettings(),
        args.formal_calls,
    )
    result = {
        "generated_at_unix": time.time(),
        "pipeline": pipeline,
        "preview_contention": contention,
        "debug_log": analyze_debug_log(args.debug_log),
    }
    print_summary(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
            newline="\n",
        )
        print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
