# HY-MT2 and OCR pipeline optimization report (2026-08-24)

## Scope

This work completed two connected goals:

1. Turn the current local Hy-MT2 optimization into a repeatable benchmark with an explicit accepted configuration.
2. Measure the screenshot -> RapidOCR -> stability gate -> Hy-MT2 -> display path and make the smallest measured optimization.

The active deployment is the local `Hy-MT2-1.8B-Q8_0.gguf` llama.cpp service. No game window was launched or controlled.

## Reproducible commands

Start the existing Hy-MT2 backend and adapter, then run:

```powershell
python tools\benchmark_hy_mt2.py --runs 1 --output benchmarks\results\hy_mt2_q8_baseline_vs_optimized.json
python tools\benchmark_ocr_pipeline.py --repeat 1 --formal-calls 8 --require-translation --output benchmarks\results\ocr_pipeline_rapidocr_hymt2.json
```

The translation corpus is `benchmarks/hy_mt2_en_zh_game.jsonl`. It contains 22 English-to-Simplified-Chinese game/OCR samples covering UI text, dialogue, combat terminology, placeholders, markup, printf tokens, and line breaks.

## Hy-MT2 result

Final three-trial comparison on the same Q8 model and local backend (66 requests per configuration):

| Configuration | Median | P90 | Char-2 F1 | Required terms | Protected tokens | Combined quality |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 0.412s | 0.630s | 0.726 | 81.8% | 98.5% | 0.779 |
| Accepted | 0.393s | 0.630s | 0.774 | 86.4% | 100.0% | 0.822 |

The accepted configuration was about 4.5% faster at the median, held P90 effectively unchanged, raised the combined quality score by 0.042, and made protected-token handling deterministic. The sampling baseline varied materially between trials; the accepted deterministic configuration remained stable.

### Accepted prompt and inference configuration

- Use a user message only. Hy-MT2 has no required default system prompt.
- Keep the existing concise game-translation instruction and small terminology hints.
- `temperature = 0`
- `top_k = 1`
- `top_p = 1.0`
- `repeat_penalty = 1.05`
- `max_tokens = min(256, max(32, len(source_text) * 2))`
- After non-stream generation, restore source placeholders/tags by ordinal position when the output contains the same number of protected tokens, and restore Chinese `秒`/`毫秒` units following brace placeholders.
- Keep marker-based protection on the streaming path, where post-generation repair cannot safely be applied before partial output is displayed.

An intermediate strategy that replaced every placeholder and markup tag with long marker tokens reached 100% protected-token retention, but increased P90 from 0.647s to 0.997s. It was rejected and is recorded in `benchmarks/results/hy_mt2_q8_marker_strategy_rejected.json`.

## LoRA decision

LoRA was not started because the completion gate was not met:

- The official Hy-MT2 guide lists a 24GB+ GPU for the standard 1.8B LoRA configuration at 8192 sequence length; this machine has a 4GB RTX 3050 Ti.
- The existing translation cache has 931 entries but stores source hashes rather than source text, so it cannot produce training pairs.
- There are currently zero verified human-corrected source/translation pairs available for supervised training.

For a useful first domain LoRA experiment, use an operational minimum of 2,000 high-quality game/OCR pairs, preferably 5,000 or more, with 200-500 held out for evaluation. The current shortfall is therefore at least 2,000 verified pairs. This is an engineering threshold for this project, not an official Hy-MT2 requirement.

## End-to-end OCR pipeline result

Six generated game-subtitle frames were processed through real RapidOCR, the real stability gate, the local Hy-MT2 adapter, and translation display post-processing.

| Stage | Median | P90 |
|---|---:|---:|
| Screenshot crop | 0.0002s | 0.0005s |
| RapidOCR | 0.0372s | 0.0385s |
| Stability gate | 0.0001s | 0.0003s |
| Hy-MT2 request | 0.3862s | 0.6136s |
| Display post-processing | below 0.0001s | 0.0002s |
| Total | 0.4222s | 0.6525s |

Mean OCR similarity against the rendered source was 0.994.

Historical real-workload log samples give a broader picture:

| Logged stage | Samples | Median | P90 |
|---|---:|---:|---:|
| MSS capture | 463 | 0.015s | 0.016s |
| RapidOCR | 436 | 0.1955s | 0.235s |
| Local Hy-MT2 request | 2,350 | 0.391s | 0.578s |

The debug log also contains 30 unified translation-cache hits and 277 duplicate/in-flight skips. Because hot-path logging is coalesced and spans multiple sessions, those counts demonstrate that both paths are active but are not a valid hit-rate denominator.

## Measured bottleneck and change

The OCR Preview window refreshed every 500ms and submitted a separate local OCR job even while the main translation worker was already recognizing the same live frame. RapidOCR serializes all inference through a process-wide lock.

Direct contention benchmark:

| Formal RapidOCR mode | Median | P90 |
|---|---:|---:|
| Formal worker only | 0.0402s | 0.0433s |
| Formal worker plus Preview OCR | 0.0396s | 0.0766s |

Preview contention increased formal OCR P90 by about 77%. The application now shows the current screenshot and reuses the main worker's latest OCR text while translation is running. Independent Preview OCR remains available when translation is stopped.

No cache, duplicate-suppression, prompt-concurrency, or stability-gate change was made because the benchmark did not identify those paths as the current bottleneck and the existing test suite already covers their intended behavior.

## Frozen holdout and online GPT comparison

The original 22 samples are now treated as a development set only. A separate frozen holdout file, `benchmarks/hy_mt2_en_zh_game_holdout.jsonl`, adds 30 previously unseen samples across seven categories. It includes new UI, dialogue, multiplayer, status-effect, placeholder, markup, and multiline cases. The holdout sources, references, and required terms remained unchanged after outputs were observed; one general placeholder-detector bug was corrected and affected stored outputs were rescored.

The holdout found two format-handling defects that the development set missed:

- The printf detector treated ordinary text such as `8% for` as a `% f` format placeholder. The detector no longer accepts a space as a printf flag; `%s`, `%d`, and width forms such as `%02d` remain supported.
- Ordinal placeholder repair could corrupt a correct translation when target-language grammar reordered two placeholders. Exact source placeholders are now retained in any order. Repair occurs only when exactly one translated placeholder is unmatched and exactly one source placeholder is missing; ambiguous multi-token rewrites are left unchanged.

Three small game-domain hints (`mana=法力`, `no signal=无信号`, and `party=队伍`) generalized to the frozen holdout. With the corrected placeholder handling, the accepted local configuration reached:

| Local Hy-MT2 holdout | Median | P90 | Strict combined quality | Required terms | Protected tokens |
|---|---:|---:|---:|---:|---:|
| Final lexicon profile | 0.362s | 0.469s | 0.745 | 63.3% | 100.0% |

The user's real Custom AI profile named `GPT-Test2` was then tested without changing the active application profile. It uses `gpt-5.6-luna` through `relay.example`, Chat Completions, streaming transport, automatic structured output, and no reasoning effort. All 30 requests completed.

| Frozen holdout provider | Median | P90 | Mean | Strict combined quality | Required terms | Protected tokens |
|---|---:|---:|---:|---:|---:|---:|
| Local Hy-MT2 final | 0.362s | 0.469s | 0.367s | 0.745 | 63.3% | 100.0% |
| Online `GPT-Test2` | 2.070s | 2.871s | 3.010s | 0.847 | 73.3% | 100.0% |

The online route was about 5.7 times slower at the median and 6.1 times slower at P90. One multiline request took 25.28 seconds, which raised its mean. It was more accurate overall, but not infallible: the boss-save sample lost the word “boss” and became the more general “战斗期间无法保存”. The local model's remaining visible weaknesses are game-specific reload wording, markup scope, quest aspect, and the distinction between permanent damage and destruction.

Required-term rate is deliberately strict and penalizes acceptable synonyms such as `装填弹药` versus `装弹`, `手柄` versus `控制器`, and `稍后再试` versus `稍后重试`. It should be read alongside Char-2 similarity, protected-token retention, and direct output review rather than as a semantic accuracy percentage.

## Bounded prompt-prefix reuse follow-up

The llama.cpp global prompt cache remains disabled with `--cache-ram 0`, but the single 2048-token server slot can safely reuse the matching prefix from its immediately preceding request. An isolated direct-backend comparison on port 8013 tested `--no-cache-prompt` against `--cache-prompt` with two corpora and reversed order:

| Corpus | Prompt reuse | Median | P90 | Combined quality | Protected tokens |
|---|---|---:|---:|---:|---:|
| 22-sample development set | off | 0.208s | 0.326s | 0.864 | 100% |
| 22-sample development set | on | 0.198s | 0.306s | 0.864 | 100% |
| 30-sample frozen holdout | on | 0.201s | 0.265s | 0.762 | 100% |
| 30-sample frozen holdout | off | 0.216s | 0.278s | 0.745 | 100% |

Prompt reuse reduced median latency by 4.8-6.9% and P90 by 4.7-6.1%. The development outputs were identical. Two holdout outputs differed under deterministic GPU inference and both scored higher with reuse; this is treated as no quality regression, not as evidence that caching intrinsically improves translation quality.

A separate 300-request stress pass used unique game-style source strings. With `--cache-prompt --cache-ram 0`, median latency was 0.313s, P90 was 0.541s, and both Private Memory and Working Set changed by 0.0 MB at 0.1 MB resolution. The accepted startup configuration therefore enables single-slot prompt reuse while keeping the unbounded global cache disabled.
