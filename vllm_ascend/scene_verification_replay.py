# SPDX-License-Identifier: Apache-2.0

"""Replay labeled Chat Completions requests that are eligible for automatic matching."""

import argparse
import json
from pathlib import Path

from vllm_ascend.scene_verification_rules import load_scene_rules


def replay(requests_path, rules, default_budget, default_category=None):
    summary = {}
    decisions = []
    with requests_path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                messages, tools = row.get("messages"), row.get("tools")
                if not isinstance(messages, list) or not all(isinstance(message, dict) for message in messages):
                    raise ValueError("messages must be a list of objects")
                if tools is not None and not isinstance(tools, list):
                    raise ValueError("tools must be a list or null")
                xargs = row.get("vllm_xargs")
                if xargs is not None and not isinstance(xargs, dict):
                    raise ValueError("vllm_xargs must be an object or null")
                if "expected_verify_tokens" in row or "expected_verify_tokens" in (xargs or {}):
                    raise ValueError("replay requires requests without an explicit budget")
                if row.get("use_beam_search"):
                    raise ValueError("replay requires requests without beam search")
                category = row.get("category", default_category)
                if category is not None and (not isinstance(category, str) or not category.strip()):
                    raise ValueError("category must be a non-empty string or null")
                request_id = row.get("request_id", row.get("id", line_number))
                if type(request_id) not in (str, int):
                    raise ValueError("request_id or id must be a string or integer")
            except ValueError as exc:
                raise ValueError(f"{requests_path}:{line_number}: {exc}") from exc

            decision = rules.match(messages, tools, default_budget)
            if decision.scene is None:
                outcome = "defaulted"
            elif decision.scene == category:
                outcome = "correct"
            else:
                outcome = "misclassified"
            counts = summary.setdefault(category, {"correct": 0, "misclassified": 0, "defaulted": 0})
            counts[outcome] += 1
            decisions.append(
                {
                    "request_id": request_id,
                    "category": category,
                    "scene": decision.scene,
                    "expected_verify_tokens": decision.budget,
                    "source": decision.source,
                    "fallback_reason": decision.reason,
                    "outcome": outcome,
                }
            )
    return {
        "summary": [{"category": category, **counts} for category, counts in summary.items()],
        "decisions": decisions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--num-speculative-tokens", type=int, required=True)
    parser.add_argument("--default-verify-tokens", type=int)
    parser.add_argument("--category", help="Label for rows that omit category")
    args = parser.parse_args()
    if args.num_speculative_tokens < 1:
        parser.error("--num-speculative-tokens must be positive")
    max_width = args.num_speculative_tokens + 1
    default_budget = max_width if args.default_verify_tokens is None else args.default_verify_tokens
    if not 1 <= default_budget <= max_width:
        parser.error(f"--default-verify-tokens must be in 1..{max_width}")
    try:
        rules = load_scene_rules(args.rules, max_width)
        result = replay(args.requests, rules, default_budget, args.category)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
