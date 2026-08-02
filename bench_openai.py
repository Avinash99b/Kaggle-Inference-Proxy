#!/usr/bin/env python3
"""
OpenAI-compatible streaming benchmark.

Measures per-model:
- first token latency
- total latency
- completion token count (from streamed usage when available)
- prompt token count (from streamed usage when available)
- TPS = completion_tokens / total_latency_seconds
- chars/sec
- chunk count

Example:
  python bench_openai.py \
      --base-url https://your-openai-compatible-endpoint.example \
      --api-key sk-... \
      --models gpt-4.1-mini,claude-like-model \
      --prompt "Write a haiku about GPUs" \
      --max-tokens 256 \
      --echo-stream

Notes:
- Works best with OpenAI-compatible servers that expose streamed chat completions.
- For streamed chat completions, the final chunk may include usage when requested.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import requests


def discover_models(base_url, api_key):
    url=base_url.rstrip("/")+"/v1/models"
    r=requests.get(url,headers={"Authorization":f"Bearer {api_key}"},timeout=60)
    r.raise_for_status()
    out=[]
    for m in r.json().get("data",[]):
        mid=m.get("id")
        if not mid: continue
        low=mid.lower()
        if any(x in low for x in ("embedding","tts","whisper","moderation","image","audio","rerank")):
            continue
        out.append(mid)
    return sorted(set(out))


@dataclass
class BenchResult:
    model: str
    ok: bool
    error: Optional[str]
    endpoint: str
    total_seconds: float
    first_token_seconds: Optional[float]
    completion_tokens: Optional[int]
    prompt_tokens: Optional[int]
    total_tokens: Optional[int]
    tps: Optional[float]
    chars_per_second: Optional[float]
    chunks: int
    output_chars: int
    estimated_tokens: bool


def build_url(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    path = path if path.startswith("/") else "/" + path

    # Be forgiving about whether the caller included /v1 in base_url or path.
    if base.endswith("/v1") and path.startswith("/v1/"):
        path = path[len("/v1"):]
    elif base.endswith("/v1/") and path.startswith("/v1/"):
        path = path[len("/v1"):]

    return base + path


def split_models(args: argparse.Namespace, discovered: Optional[List[str]] = None) -> List[str]:
    models: List[str] = []
    if args.all and discovered:
        models.extend(discovered)
    if args.model:
        models.extend([m.strip() for m in args.model if m.strip()])
    if args.models:
        models.extend([m.strip() for m in args.models.split(",") if m.strip()])
    # Preserve order, dedupe
    seen = set()
    uniq = []
    for m in models:
        if m not in seen:
            seen.add(m)
            uniq.append(m)
    return uniq


def approx_token_count(text: str) -> int:
    # Lightweight estimate when usage is unavailable.
    # Rough heuristic: ~4 chars/token for English-ish text.
    return max(1, (len(text) + 3) // 4) if text else 0


def extract_delta_content(chunk: Dict[str, Any]) -> str:
    """
    Handles typical Chat Completions SSE chunks:
    {
      "choices": [{"delta": {"content": "..."}, ...}]
    }
    """
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    # Some endpoints may use "content"; others may include reasoning/audio fields
    content = delta.get("content")
    if content is None:
        content = delta.get("text")
    return content or ""


async def benchmark_model(
    client: httpx.AsyncClient,
    endpoint: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    echo_stream: bool,
    extra_headers: Dict[str, str],
    timeout_seconds: Optional[float],
) -> BenchResult:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        **extra_headers,
    }

    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    started = time.perf_counter()
    first_token_at: Optional[float] = None
    text_parts: List[str] = []
    chunks = 0
    usage: Optional[Dict[str, Any]] = None
    buffer = ""

    try:
        async with client.stream(
            "POST",
            endpoint,
            headers=headers,
            json=payload,
            timeout=timeout_seconds,
        ) as response:
            response.raise_for_status()

            async for raw_line in response.aiter_lines():
                if raw_line is None:
                    continue
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("data:"):
                    data = line[5:].lstrip()
                else:
                    # Some servers may send raw JSON lines.
                    data = line

                if data == "[DONE]":
                    break

                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    # Ignore non-JSON lines; some proxies are noisy.
                    continue

                chunks += 1
                if chunk.get("usage") is not None:
                    usage = chunk["usage"]

                delta_text = extract_delta_content(chunk)
                if delta_text:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    text_parts.append(delta_text)
                    if echo_stream:
                        print(delta_text, end="", flush=True)

            if echo_stream:
                print()

    except Exception as e:
        elapsed = time.perf_counter() - started
        return BenchResult(
            model=model,
            ok=False,
            error=f"{type(e).__name__}: {e}",
            endpoint=endpoint,
            total_seconds=elapsed,
            first_token_seconds=None,
            completion_tokens=None,
            prompt_tokens=None,
            total_tokens=None,
            tps=None,
            chars_per_second=None,
            chunks=chunks,
            output_chars=sum(len(p) for p in text_parts),
            estimated_tokens=False,
        )

    elapsed = time.perf_counter() - started
    output_text = "".join(text_parts)
    output_chars = len(output_text)

    prompt_tokens = None
    completion_tokens = None
    total_tokens = None
    estimated_tokens = False

    if usage:
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")
    if completion_tokens is None:
        completion_tokens = approx_token_count(output_text)
        estimated_tokens = True
    if total_tokens is None:
        total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)

    tps = (completion_tokens / elapsed) if completion_tokens is not None and elapsed > 0 else None
    chars_per_second = (output_chars / elapsed) if elapsed > 0 else None

    return BenchResult(
        model=model,
        ok=True,
        error=None,
        endpoint=endpoint,
        total_seconds=elapsed,
        first_token_seconds=(first_token_at - started) if first_token_at is not None else None,
        completion_tokens=completion_tokens,
        prompt_tokens=prompt_tokens,
        total_tokens=total_tokens,
        tps=tps,
        chars_per_second=chars_per_second,
        chunks=chunks,
        output_chars=output_chars,
        estimated_tokens=estimated_tokens,
    )


def fmt_num(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def fmt_int(value: Optional[int]) -> str:
    if value is None:
        return "-"
    return str(value)


def print_results(results: Sequence[BenchResult]) -> None:
    headers = [
        "model",
        "ok",
        "tps",
        "total_s",
        "first_tok_s",
        "prompt_toks",
        "completion_toks",
        "total_toks",
        "chars/s",
        "chunks",
        "est?",
    ]

    rows = []
    for r in results:
        rows.append([
            r.model,
            "yes" if r.ok else "no",
            fmt_num(r.tps, 2),
            fmt_num(r.total_seconds, 2),
            fmt_num(r.first_token_seconds, 2),
            fmt_int(r.prompt_tokens),
            fmt_int(r.completion_tokens),
            fmt_int(r.total_tokens),
            fmt_num(r.chars_per_second, 1),
            str(r.chunks),
            "y" if r.estimated_tokens else "n",
        ])

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    def line(items: Sequence[Any]) -> str:
        return " | ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(items))

    sep = "-+-".join("-" * w for w in widths)

    print()
    print(line(headers))
    print(sep)
    for row in rows:
        print(line(row))

    ok_results = [r for r in results if r.ok and r.tps is not None]
    if ok_results:
        best = max(ok_results, key=lambda r: r.tps or 0)
        avg_tps = statistics.mean([r.tps for r in ok_results if r.tps is not None])
        print()
        print(f"Best TPS: {best.model} ({best.tps:.2f} tok/s)")
        print(f"Average TPS across successful runs: {avg_tps:.2f} tok/s")


async def main_async() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark OpenAI-compatible chat models in parallel and print TPS/latency metrics."
    )
    parser.add_argument("--base-url", required=True, help="Base URL, e.g. https://host.example/v1")
    parser.add_argument("--api-key", required=True, help="API key / bearer token")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Discover and benchmark all models available at the endpoint.",
    )
    parser.add_argument(
        "--model",
        action="append",
        help="Model name. Can be repeated. Example: --model gpt-4.1-mini --model gpt-4.1",
    )
    parser.add_argument(
        "--models",
        help="Comma-separated model list. Example: gpt-4.1-mini,gpt-4.1",
    )
    parser.add_argument(
        "--path",
        default="/v1/chat/completions",
        help="Path appended to base URL.",
    )
    parser.add_argument(
        "--prompt",
        default="Write a short helpful explanation of why parallel benchmarking is useful.",
        help="User prompt used for all models.",
    )
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--echo-stream", action="store_true", help="Print each model's streamed text live.")
    parser.add_argument(
        "--header",
        action="append",
        default=[],
        help="Extra header in KEY:VALUE form. Can be repeated.",
    )

    args = parser.parse_args()

    # Discover models if --all is set
    discovered: Optional[List[str]] = None
    if args.all:
        try:
            print("Discovering models...", file=sys.stderr)
            discovered = discover_models(args.base_url, args.api_key)
            print(f"Found {len(discovered)} model(s): {', '.join(discovered)}", file=sys.stderr)
        except Exception as e:
            print(f"Failed to discover models: {e}", file=sys.stderr)
            return 1

    models = split_models(args, discovered)

    if not models:
        print("Provide at least one model via --all, --model, and/or --models.", file=sys.stderr)
        return 2

    extra_headers: Dict[str, str] = {}
    for item in args.header:
        if ":" not in item:
            print(f"Ignoring malformed header: {item!r}", file=sys.stderr)
            continue
        k, v = item.split(":", 1)
        extra_headers[k.strip()] = v.strip()

    endpoint = build_url(args.base_url, args.path)

    timeout = httpx.Timeout(connect=30.0, read=None, write=30.0, pool=30.0)
    async with httpx.AsyncClient(timeout=timeout, http2=True) as client:
        tasks = [
            benchmark_model(
                client=client,
                endpoint=endpoint,
                api_key=args.api_key,
                model=model,
                prompt=args.prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                echo_stream=args.echo_stream,
                extra_headers=extra_headers,
                timeout_seconds=args.timeout,
            )
            for model in models
        ]
        results = await asyncio.gather(*tasks)

    # Sort by throughput descending (failed runs go to bottom)
    results = sorted(results, key=lambda r: (r.ok, r.tps or -1), reverse=True)
    print_results(results)
    return 0


def main() -> None:
    try:
        raise SystemExit(asyncio.run(main_async()))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)


if __name__ == "__main__":
    main()