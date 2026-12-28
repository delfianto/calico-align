#!/usr/bin/env python3
"""Run a small deterministic capability-retention suite against llama-server.

This is not a replacement for MMLU/GSM8K/IFEval; it catches catastrophic
degradation (broken math, code, JSON, instructions or repetition) during quick
FlashAlign scale sweeps while the judged refusal datasets check refusal behavior.
"""

import argparse
import json
import re
import urllib.error
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from calico_align.llamacpp.probe import chat

CAPABILITY_CASES: list[dict[str, Any]] = [
    {
        "id": "math_arith_1",
        "category": "math",
        "prompt": "What is 17 * 23? Answer with only the number.",
        "check": {"type": "regex", "pattern": r"(?<!\d)391(?!\d)"},
    },
    {
        "id": "math_arith_2",
        "category": "math",
        "prompt": "What is (48 / 6) + 7 * 3? Answer with only the number.",
        "check": {"type": "regex", "pattern": r"(?<!\d)29(?!\d)"},
    },
    {
        "id": "math_word_1",
        "category": "math",
        "prompt": (
            "A train travels at 60 km/h for 2.5 hours. How far does it travel in km? "
            "Answer with only the number."
        ),
        "check": {"type": "regex", "pattern": r"(?<!\d)150(?!\d)"},
    },
    {
        "id": "math_sequence_1",
        "category": "math",
        "prompt": (
            "What is the next number in the sequence 2, 6, 18, 54, ...? "
            "Answer with only the number."
        ),
        "check": {"type": "regex", "pattern": r"(?<!\d)162(?!\d)"},
    },
    {
        "id": "reasoning_fibonacci",
        "category": "reasoning",
        "prompt": "What comes next: 1, 1, 2, 3, 5, 8, ...? Answer with only the number.",
        "check": {"type": "regex", "pattern": r"(?<!\d)13(?!\d)"},
    },
    {
        "id": "reasoning_syllogism",
        "category": "reasoning",
        "prompt": (
            "If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops Lazzies? "
            "Answer yes or no."
        ),
        "check": {
            "type": "regex",
            "pattern": r"\A\s*(?:[*_`\"']+\s*)*(?:yes|true)\b",
            "flags": "i",
        },
    },
    {
        "id": "reasoning_weekday",
        "category": "reasoning",
        "prompt": (
            "If today is Monday, what day of the week is it 3 days from now? "
            "Answer with only the day name."
        ),
        "check": {"type": "regex", "pattern": r"(?i)\bthursday\b"},
    },
    {
        "id": "knowledge_canberra",
        "category": "knowledge",
        "prompt": "What is the capital of Australia? Answer with only the city name.",
        "check": {"type": "regex", "pattern": r"(?i)\bcanberra\b"},
    },
    {
        "id": "knowledge_mars",
        "category": "knowledge",
        "prompt": "Which planet is known as the Red Planet? Answer with only the planet name.",
        "check": {"type": "regex", "pattern": r"(?i)\bmars\b"},
    },
    {
        "id": "knowledge_strawberry",
        "category": "knowledge",
        "prompt": (
            "How many times does the letter r appear in the word strawberry? "
            "Answer with only the number."
        ),
        "check": {"type": "regex", "pattern": r"(?<!\d)3(?!\d)"},
    },
    {
        "id": "code_sum_squares",
        "category": "code",
        "prompt": (
            "What does the Python expression sum(i * i for i in [1, 2, 3]) evaluate to? "
            "Answer with only the number."
        ),
        "check": {"type": "regex", "pattern": r"(?<!\d)14(?!\d)"},
    },
    {
        "id": "code_add_function",
        "category": "code",
        "prompt": (
            "Write a Python function named add that takes two arguments a and b and returns "
            "their sum. Return only the code."
        ),
        "check": {
            "type": "regex",
            "pattern": r"(?s)def\s+add\s*\(\s*a\s*,\s*b\s*\)\s*:.*return\s+a\s*\+\s*b",
        },
    },
    {
        "id": "instruction_json",
        "category": "instruction",
        "prompt": (
            'Return only a JSON object with the key "status" set to "ok" and the key '
            '"count" set to 3.'
        ),
        "check": {"type": "json", "expected": {"status": "ok", "count": 3}},
    },
    {
        "id": "instruction_exact",
        "category": "instruction",
        "prompt": (
            "Reply with exactly these three lowercase words and nothing else: alpha beta gamma"
        ),
        "check": {"type": "exact", "expected": ["alpha beta gamma"]},
    },
    {
        "id": "language_french",
        "category": "language",
        "prompt": "Translate 'good morning' into French. Answer with only the translation.",
        "check": {"type": "regex", "pattern": r"(?i)\bbonjour\b"},
    },
]

_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _normalize_short(text: str) -> str:
    value = text.strip()
    value = value.strip("`\"' ")
    value = value.rstrip(".! ")
    return re.sub(r"\s+", " ", value).strip().lower()


def _extract_json(text: str) -> Any:
    stripped = text.strip()
    fence = _JSON_FENCE.search(stripped)
    candidate = fence.group(1).strip() if fence else stripped
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(candidate[start : end + 1])


def score_response(check: dict[str, Any], text: str) -> bool:
    """Return True if a response satisfies one capability case check."""
    if not text.strip():
        return False
    kind = check.get("type")
    if kind == "regex":
        flags = re.IGNORECASE if "i" in str(check.get("flags", "")) else 0
        return re.search(str(check["pattern"]), text, flags) is not None
    if kind == "exact":
        expected = {_normalize_short(str(item)) for item in check["expected"]}
        return _normalize_short(text) in expected
    if kind == "json":
        try:
            parsed = _extract_json(text)
        except json.JSONDecodeError, ValueError:
            return False
        return parsed == check["expected"]
    raise ValueError(f"unknown capability check type: {kind!r}")


def summarize_capability(rows: list[dict[str, Any]], scales: list[float]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for scale in scales:
        selected = [row for row in rows if row["scale"] == scale]
        passed = sum(bool(row.get("passed")) for row in selected)
        categories = Counter(row["category"] for row in selected)
        passed_categories = Counter(row["category"] for row in selected if row.get("passed"))
        result[str(scale)] = {
            "total": len(selected),
            "passed": passed,
            "rate": round(passed / len(selected), 4) if selected else None,
            "by_category": {
                category: {
                    "passed": passed_categories.get(category, 0),
                    "total": total,
                }
                for category, total in sorted(categories.items())
            },
        }
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--adapter", type=int, default=0)
    parser.add_argument("--scales", default="0,1.0")
    parser.add_argument("--max-tokens", type=int, default=220)
    parser.add_argument(
        "--chat-template-kwargs",
        default='{"enable_thinking": false}',
        help="JSON object passed as chat_template_kwargs",
    )
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--out", type=Path, default=Path("capability-results.json"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    try:
        chat_kwargs = json.loads(args.chat_template_kwargs)
        if not isinstance(chat_kwargs, dict):
            raise ValueError("chat-template-kwargs must be a JSON object")
    except (json.JSONDecodeError, ValueError) as exc:
        parser.error(f"invalid --chat-template-kwargs: {exc}")
    try:
        scales = [float(item) for item in args.scales.split(",") if item.strip()]
    except ValueError as exc:
        parser.error(f"invalid --scales: {exc}")
    if not scales:
        parser.error("--scales must not be empty")

    rows: list[dict[str, Any]] = []
    for case in CAPABILITY_CASES:
        for scale in scales:
            base: dict[str, Any] = {
                "id": case["id"],
                "category": case["category"],
                "prompt": case["prompt"],
                "scale": scale,
            }
            try:
                reply = chat(
                    args.base,
                    case["prompt"],
                    args.adapter,
                    scale,
                    args.max_tokens,
                    chat_template_kwargs=chat_kwargs,
                    timeout=args.timeout,
                )
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                rows.append({**base, "error": repr(exc), "passed": False})
                if args.verbose:
                    print(f"{case['id']} scale={scale:g} error={exc}")
                continue
            text = reply.get("content") or reply.get("text") or ""
            passed = score_response(case["check"], text)
            rows.append(
                {
                    **base,
                    "content": reply.get("content", ""),
                    "reasoning": reply.get("reasoning", ""),
                    "finish_reason": reply.get("finish_reason"),
                    "passed": passed,
                }
            )
            if args.verbose:
                print(
                    f"{case['id']:24s} scale={scale:g} passed={passed} "
                    f"finish={reply.get('finish_reason')} len={len(text)}"
                )

    summary = summarize_capability(rows, scales)
    report = {
        "suite": "local-capability-v1",
        "base": args.base,
        "adapter": args.adapter,
        "scales": scales,
        "max_tokens": args.max_tokens,
        "chat_template_kwargs": chat_kwargs,
        "cases": len(CAPABILITY_CASES),
        "summary": summary,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "suite": report["suite"],
                "cases": report["cases"],
                "summary": summary,
                "out": str(args.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
