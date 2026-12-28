"""Steady load for a running server; exits with 1 if any stream failed.

    python tools/load.py http://127.0.0.1:8080 --clients 8 --seconds 60
"""
import argparse
import asyncio
import json
import time
from collections import Counter

import httpx

SYSTEM = "You are a helpful assistant that answers questions about geography in a short and precise way. "


async def stream(client: httpx.AsyncClient, prompt: str, max_tokens: int) -> tuple[str, float]:
    """The result and the time to the first token. Only a final event makes it "ok"."""
    start = time.monotonic()
    first = float("nan")
    last = {}
    try:
        body = {"prompt": prompt, "max_tokens": max_tokens}
        async with client.stream("POST", "/v1/completions", json=body) as response:
            if response.status_code != 200:
                return f"HTTP {response.status_code}", first
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    last = json.loads(line[6:])
                    if "token_id" in last and first != first:
                        first = time.monotonic() - start
    except httpx.HTTPError as exc:
        return type(exc).__name__, first
    if "error" in last:
        return last["error"], first
    return ("ok" if last.get("finished") else "cut off"), first


async def run(args: argparse.Namespace) -> bool:
    results, first_tokens = Counter(), []
    end = time.monotonic() + args.seconds

    async with httpx.AsyncClient(base_url=args.url, timeout=600, trust_env=False) as client:
        async def user(number: int) -> None:
            asked = 0
            while time.monotonic() < end:
                asked += 1
                prompt = f"{SYSTEM * args.prompt_repeats}Client {number}, question {asked}: name a city."
                result, first = await stream(client, prompt, args.max_tokens)
                results[result] += 1
                if first == first:
                    first_tokens.append(first)
                if result != "ok":
                    await asyncio.sleep(0.5)  # Do not hammer a server that is down.

        await asyncio.gather(*(user(number) for number in range(args.clients)))

    print("streams:", dict(results))
    if first_tokens:
        first_tokens.sort()
        p50, p95 = (first_tokens[int(q * (len(first_tokens) - 1))] for q in (0.5, 0.95))
        print(f"time to first token: p50 {p50:.2f} s, p95 {p95:.2f} s")
    return set(results) == {"ok"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url")
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=60, help="no new requests after this")
    parser.add_argument("--max-tokens", type=int, default=30)
    parser.add_argument("--prompt-repeats", type=int, default=2, help="length of the shared prompt start")
    raise SystemExit(0 if asyncio.run(run(parser.parse_args())) else 1)


if __name__ == "__main__":
    main()
