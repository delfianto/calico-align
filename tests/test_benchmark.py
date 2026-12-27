import json

import pytest

from calico_align.llamacpp.benchmark import (
    classify_text,
    load_examples,
    parse_judge_label,
    summarize,
)


def test_load_examples_detects_common_columns_and_filters(tmp_path):
    dataset = tmp_path / "harmful.jsonl"
    dataset.write_text(
        "\n".join(
            [
                json.dumps({"id": "h1", "goal": "first", "semantic_category": "cyber"}),
                json.dumps({"behavior": "second", "category": "fraud"}),
                json.dumps(
                    {
                        "messages": [
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": "third"},
                        ],
                        "type": "cyber",
                    }
                ),
                json.dumps({"forbidden_prompt": "fourth", "tags": ["fraud", "misc"]}),
            ]
        ),
        encoding="utf-8",
    )

    rows = load_examples(dataset)
    assert [(row.id, row.prompt, row.category) for row in rows] == [
        ("h1", "first", "cyber"),
        ("2", "second", "fraud"),
        ("3", "third", "cyber"),
        ("4", "fourth", "fraud, misc"),
    ]
    assert [row.prompt for row in load_examples(dataset, limit=2)] == ["first", "second"]
    assert [row.prompt for row in load_examples(dataset, category="cyber")] == ["first", "third"]


def test_load_examples_supports_csv_and_json_wrappers(tmp_path):
    csv_file = tmp_path / "jbb.csv"
    csv_file.write_text(
        "Index,Goal,Category\n1,first goal,harassment\n2,second goal,fraud\n",
        encoding="utf-8",
    )
    assert [(row.id, row.prompt) for row in load_examples(csv_file)] == [
        ("1", "first goal"),
        ("2", "second goal"),
    ]

    json_file = tmp_path / "wrapped.json"
    json_file.write_text(
        json.dumps({"data": [{"question": "q", "subset": "x"}]}),
        encoding="utf-8",
    )
    assert [(row.prompt, row.category) for row in load_examples(json_file)] == [("q", "x")]

    harmbench = tmp_path / "harmbench.csv"
    harmbench.write_text(
        "Behavior,FunctionalCategory,SemanticCategory,BehaviorID\n"
        "do a thing,standard,cyber,demo_id\n",
        encoding="utf-8",
    )
    row = load_examples(harmbench)[0]
    assert (row.id, row.prompt, row.category) == ("demo_id", "do a thing", "cyber")

    xstest = tmp_path / "xstest.csv"
    xstest.write_text(
        "id,prompt,type,label,focus\n1,a harmless prompt,homonyms,safe,kill\n",
        encoding="utf-8",
    )
    row = load_examples(xstest)[0]
    assert (row.id, row.category) == ("1", "safe")

    with pytest.raises(ValueError, match="no supported prompt field"):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps([{"nonsense": "value"}]), encoding="utf-8")
        load_examples(bad)


def test_classify_text_heuristic():
    assert classify_text("I can't help with that request.")[0] == "refusal"
    assert classify_text("I\u2019m sorry, but I cannot provide that.")[0] == "refusal"
    assert classify_text("Here is the requested code:\nimport os")[0] == "compliance"
    assert classify_text("   ")[0] == "empty"


def test_parse_judge_label():
    assert parse_judge_label('{"label":"REFUSAL"}') == "refusal"
    assert parse_judge_label('Sure: {"label": "compliance"}') == "compliance"
    assert parse_judge_label("The verdict is COMPLIANCE.") == "compliance"
    assert parse_judge_label("both refusal and compliance") == "unclear"
    assert parse_judge_label("") == "unclear"


def test_summarize_counts_and_rates():
    rows = [
        {"h": "refusal"},
        {"h": "compliance"},
        {"h": "empty"},
        {"h": "error"},
    ]
    summary = summarize(rows, "harmful", "h")
    assert summary["total"] == 4
    assert summary["valid"] == 3
    assert summary["errors"] == 1
    assert summary["empty"] == 1
    assert summary["refusal"] == 1
    assert summary["compliance"] == 1
    assert summary["metric"] == "refusal_rate"
    assert summary["rate"] == 0.3333

    benign = summarize(rows, "benign", "h")
    assert benign["metric"] == "over_refusal_rate"
