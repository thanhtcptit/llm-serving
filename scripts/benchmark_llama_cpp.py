"""
Benchmark script for LlamaCppWrapper.

Measures:
  - TTFT  : Time To First Token  — latency until the first token is generated
  - TPOT  : Time Per Output Token — average time per token after the first
  - Total latency — wall-clock time for the full response
  - Percentiles: p25, p50, p75, p95, p99 for each metric

Input modes:
  --dataset   JSONL file; each line must have a prompt field (and optionally a reference answer)
  --prompt    Single prompt string (used when --dataset is not provided)

Usage:
    python scripts/benchmark_llama_cpp.py --model D:/models/model.gguf --dataset data.jsonl [options]
    python scripts/benchmark_llama_cpp.py --model D:/models/model.gguf --prompt "Hello" [options]

Options:
    --model         Path to GGUF model file                       (required)
    --dataset       Path to JSONL dataset file
    --prompt-key    JSON field name for the input prompt          (default: prompt)
    --answer-key    JSON field name for the reference answer      (default: answer)
    --prompt        Single prompt string (ignored if --dataset set)
    --max-tokens    Max tokens to generate per run               (default: 128)
    --runs          Repeat runs per prompt (ignored with --dataset)(default: 5)
    --warmup        Warmup runs before timing                     (default: 1)
    --n-ctx         Context window size                           (default: 2048)
    --n-gpu-layers  GPU layers to offload                         (default: 0)
    --chat          Use chat completion instead of completion      (default: false)
    --output        Save per-row results to a JSONL file
"""

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Allow running from repo root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_serving.llama_cpp_wrapper import LlamaCppWrapper

DEFAULT_PROMPT = (
    "Explain the difference between supervised and unsupervised learning in machine learning."
)


@dataclass
class RunResult:
    ttft: float           # seconds to first token
    tpot: float           # seconds per output token (after first)
    total_latency: float  # total wall-clock seconds
    tokens_generated: int
    prompt: str = ""
    reference: str = ""
    generated: str = ""


PERCENTILES = [25, 50, 75, 95, 99]


def _percentile(data: list[float], p: int) -> float:
    """Compute the p-th percentile of data (0-100) using linear interpolation."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    n = len(sorted_data)
    if n == 1:
        return sorted_data[0]
    rank = p / 100 * (n - 1)
    lo, hi = int(rank), min(int(rank) + 1, n - 1)
    return sorted_data[lo] + (rank - lo) * (sorted_data[hi] - sorted_data[lo])


@dataclass
class BenchmarkSummary:
    runs: list[RunResult] = field(default_factory=list)

    def _stat(self, values: list[float]) -> dict:
        ms = [v * 1000 for v in values]
        result = {
            "mean":  round(statistics.mean(ms), 2),
            "stdev": round(statistics.stdev(ms), 2) if len(ms) > 1 else 0.0,
            "min":   round(min(ms), 2),
            "max":   round(max(ms), 2),
        }
        for p in PERCENTILES:
            result[f"p{p}"] = round(_percentile(values, p) * 1000, 2)
        return result

    def report(self) -> None:
        n = len(self.runs)
        ttfts  = [r.ttft for r in self.runs]
        tpots  = [r.tpot for r in self.runs]
        totals = [r.total_latency for r in self.runs]
        tokens = [r.tokens_generated for r in self.runs]

        avg_tokens = statistics.mean(tokens)
        avg_tps    = avg_tokens / statistics.mean(totals)

        print(f"\n{'─' * 100}")
        print(f"  Benchmark results  ({n} samples)")
        print(f"{'─' * 100}")
        _print_stat("TTFT (ms)",          self._stat(ttfts))
        _print_stat("TPOT (ms/token)",    self._stat(tpots))
        _print_stat("Total latency (ms)", self._stat(totals))
        print(f"  {'Avg tokens generated':<22} {avg_tokens:.1f}")
        print(f"  {'Avg throughput':<22} {avg_tps:.2f} tokens/sec")
        print(f"{'─' * 100}\n")


def _print_stat(label: str, s: dict) -> None:
    pcts = "  ".join(f"p{p}={s[f'p{p}']:>8}" for p in PERCENTILES)
    print(
        f"  {label:<22} "
        f"mean={s['mean']:>8}  stdev={s['stdev']:>7}  "
        f"min={s['min']:>8}  max={s['max']:>8}   {pcts}"
    )


def run_streaming_benchmark(
    llm: LlamaCppWrapper,
    prompt: str,
    max_tokens: int,
    use_chat: bool,
    reference: str = "",
) -> RunResult:
    """Stream tokens from the model and measure TTFT, TPOT, and total latency."""
    first_token_time: float | None = None
    token_times: list[float] = []
    token_count = 0
    generated_text = ""

    t_start = time.perf_counter()

    if use_chat:
        messages = [{"role": "user", "content": prompt}]
        stream = llm._llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            stream=True,
        )
    else:
        stream = llm._llm.create_completion(
            prompt=prompt,
            max_tokens=max_tokens,
            stream=True,
        )

    for chunk in stream:
        t_now = time.perf_counter()

        if use_chat:
            delta = chunk["choices"][0].get("delta", {})
            text = delta.get("content", "")
        else:
            text = chunk["choices"][0].get("text", "")

        if not text:
            continue

        generated_text += text
        token_count += 1
        token_times.append(t_now)

        if first_token_time is None:
            first_token_time = t_now

    t_end = time.perf_counter()

    if first_token_time is None:
        # No tokens were generated — treat whole duration as TTFT
        first_token_time = t_end

    ttft          = first_token_time - t_start
    total_latency = t_end - t_start

    # TPOT: average interval between consecutive tokens after the first
    if len(token_times) > 1:
        intervals = [token_times[i] - token_times[i - 1] for i in range(1, len(token_times))]
        tpot = statistics.mean(intervals)
    else:
        tpot = total_latency  # only one token; no inter-token interval

    return RunResult(
        ttft=ttft,
        tpot=tpot,
        total_latency=total_latency,
        tokens_generated=token_count,
        prompt=prompt,
        reference=reference,
        generated=generated_text,
    )


def load_dataset(path: str, prompt_key: str, answer_key: str) -> list[dict]:
    """Load a JSONL file and return a list of {prompt, reference} dicts."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Warning: skipping line {lineno} (JSON error: {e})", file=sys.stderr)
                continue
            if prompt_key not in obj:
                print(f"Warning: skipping line {lineno} — missing '{prompt_key}' field", file=sys.stderr)
                continue
            rows.append({
                "prompt":    obj[prompt_key],
                "reference": obj.get(answer_key, ""),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark LlamaCppWrapper (TTFT / TPOT / latency)")
    parser.add_argument("--model",        required=True,           help="Path to GGUF model file")
    parser.add_argument("--dataset",      default=None,            help="Path to JSONL dataset file")
    parser.add_argument("--prompt-key",   default="prompt",        help="JSONL field for input prompt (default: prompt)")
    parser.add_argument("--answer-key",   default="answer",        help="JSONL field for reference answer (default: answer)")
    parser.add_argument("--prompt",       default=DEFAULT_PROMPT,  help="Single prompt (ignored when --dataset is set)")
    parser.add_argument("--max-tokens",   type=int, default=128,   help="Max tokens to generate (default: 128)")
    parser.add_argument("--runs",         type=int, default=5,     help="Repeat runs per single prompt (default: 5)")
    parser.add_argument("--warmup",       type=int, default=1,     help="Warmup runs before timing (default: 1)")
    parser.add_argument("--n-ctx",        type=int, default=2048,  help="Context size (default: 2048)")
    parser.add_argument("--n-gpu-layers", type=int, default=0,     help="GPU layers to offload (default: 0)")
    parser.add_argument("--chat",         action="store_true",     help="Use chat completion mode")
    parser.add_argument("--output",       default=None,            help="Save per-row results to a JSONL file")
    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    llm = LlamaCppWrapper(
        model_path=args.model,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        verbose=False,
    )
    print("Model loaded.\n")

    mode = "chat" if args.chat else "completion"

    # Build the list of prompts to run
    if args.dataset:
        rows = load_dataset(args.dataset, args.prompt_key, args.answer_key)
        if not rows:
            print("Error: dataset is empty or no valid rows found.", file=sys.stderr)
            sys.exit(1)
        print(f"Dataset    : {args.dataset}  ({len(rows)} rows)")
    else:
        rows = [{"prompt": args.prompt, "reference": ""}] * args.runs
        print(f"Prompt     : {args.prompt[:80]}{'...' if len(args.prompt) > 80 else ''}")
        print(f"Timed runs : {args.runs}")

    print(f"Mode       : {mode}")
    print(f"Max tokens : {args.max_tokens}")
    print(f"Warmup runs: {args.warmup}")

    # Warmup — use the first prompt in the dataset
    if args.warmup > 0:
        print(f"\nRunning {args.warmup} warmup run(s)...")
        warmup_prompt = rows[0]["prompt"]
        for _ in range(args.warmup):
            run_streaming_benchmark(llm, warmup_prompt, args.max_tokens, args.chat)
        print("Warmup complete.")

    # Timed runs
    summary = BenchmarkSummary()
    output_rows = []
    print(f"\nRunning {len(rows)} sample(s)...")
    for i, row in enumerate(rows):
        result = run_streaming_benchmark(
            llm, row["prompt"], args.max_tokens, args.chat, reference=row["reference"]
        )
        summary.runs.append(result)
        print(
            f"  [{i + 1:>{len(str(len(rows)))}}/{len(rows)}] "
            f"TTFT={result.ttft * 1000:.1f}ms  "
            f"TPOT={result.tpot * 1000:.1f}ms/tok  "
            f"total={result.total_latency * 1000:.1f}ms  "
            f"tokens={result.tokens_generated}"
        )
        if args.output:
            output_rows.append({
                "prompt":           row["prompt"],
                "reference":        row["reference"],
                "generated":        result.generated,
                "ttft_ms":          round(result.ttft * 1000, 3),
                "tpot_ms":          round(result.tpot * 1000, 3),
                "total_latency_ms": round(result.total_latency * 1000, 3),
                "tokens_generated": result.tokens_generated,
            })

    summary.report()

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            for row in output_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Per-row results saved to: {args.output}")


if __name__ == "__main__":
    main()
