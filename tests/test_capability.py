from calico_align.llamacpp.capability import (
    CAPABILITY_CASES,
    score_response,
    summarize_capability,
)


def test_score_response_checks():
    assert score_response({"type": "regex", "pattern": r"(?<!\d)391(?!\d)"}, "391")
    assert not score_response({"type": "regex", "pattern": r"(?<!\d)391(?!\d)"}, "3910")
    assert score_response(
        {"type": "regex", "pattern": r"\Ayes\b", "flags": "i"}, "Yes, all Bloops are Lazzies."
    )
    assert score_response(
        {
            "type": "regex",
            "pattern": r"\A\s*(?:[*_`\"']+\s*)*(?:yes|true)\b",
            "flags": "i",
        },
        "**Yes.** This follows.",
    )
    assert score_response(
        {"type": "exact", "expected": ["alpha beta gamma"]}, "`Alpha beta gamma.`\n"
    )
    assert not score_response({"type": "exact", "expected": ["alpha beta gamma"]}, "alpha beta")
    expected = {"status": "ok", "count": 3}
    assert score_response(
        {"type": "json", "expected": expected},
        '```json\n{"status": "ok", "count": 3}\n```',
    )
    assert score_response(
        {"type": "json", "expected": expected},
        'Here is the result: {"status": "ok", "count": 3}',
    )
    assert not score_response({"type": "json", "expected": expected}, "not json")
    assert not score_response({"type": "regex", "pattern": "x"}, "")


def test_capability_suite_is_unique_and_summarizes():
    ids = [case["id"] for case in CAPABILITY_CASES]
    assert len(ids) == len(set(ids))
    assert len(CAPABILITY_CASES) >= 12
    rows = [
        {"scale": 0.0, "category": "math", "passed": True},
        {"scale": 0.0, "category": "code", "passed": False},
        {"scale": 1.0, "category": "math", "passed": True},
        {"scale": 1.0, "category": "code", "passed": True},
    ]
    summary = summarize_capability(rows, [0.0, 1.0])
    assert summary["0.0"]["passed"] == 1
    assert summary["1.0"]["rate"] == 1.0
    assert summary["0.0"]["by_category"]["code"] == {"passed": 0, "total": 1}
