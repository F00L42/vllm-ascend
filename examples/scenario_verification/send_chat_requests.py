# SPDX-License-Identifier: Apache-2.0

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

PROMPT = "Write a Python function that parses CSV. Explain edge cases and provide tests."


def generate(url: str, model: str, max_tokens: int, width: int | None) -> tuple[int | None, list[int]]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if width is not None:
        payload["expected_verify_tokens"] = width

    request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        choice = json.load(response)["choices"][0]
    return width, choice["token_ids"]


def parse_width(value: str) -> int | None:
    return None if value == "default" else int(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Send concurrent chat requests with mixed verification widths.")
    parser.add_argument("--port", type=int, default=43118)
    parser.add_argument("--model", default="qwen")
    parser.add_argument("--q-num", "--q_num", type=int, default=16)
    parser.add_argument("--widths", type=parse_width, nargs="+", default=[1, 3, 5, 8, None])
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--token-ids-file", help="Write the request budgets and generated token IDs as JSON.")
    args = parser.parse_args()
    if args.q_num < 1:
        parser.error("--q-num must be positive")

    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    widths = [args.widths[i % len(args.widths)] for i in range(args.q_num)]
    with ThreadPoolExecutor(max_workers=args.q_num) as pool:
        futures = [pool.submit(generate, url, args.model, args.max_tokens, width) for width in widths]
        results = [future.result() for future in futures]
    for width, token_ids in results:
        print(f"expected_verify_tokens={width if width is not None else 'default'} output_tokens={len(token_ids)}")
    if args.token_ids_file:
        with open(args.token_ids_file, "w", encoding="utf-8") as output:
            json.dump([{"width": width, "token_ids": ids} for width, ids in results], output, indent=2)


if __name__ == "__main__":
    main()
