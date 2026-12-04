# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from vllm_ascend.scene_verification_replay import replay
from vllm_ascend.scene_verification_rules import load_scene_rules

RULES = """
scenes:
  - scene: identity
    expected_verify_tokens: 5
    identity:
      system_prefix: "Agent: Example"
      first_user_prefix: "Task:"
      tools_empty: true
  - scene: report
    expected_verify_tokens: 4
    text:
      required_all: ["Report format"]
      required_any: ["root cause", "故障原因"]
      strong: ["incident summary"]
      weak: ["timeline"]
  - scene: code
    expected_verify_tokens: 6
    text:
      strong: ["function"]
      weak: ["variable"]
      structures: ["numbered_steps"]
"""


def message(role, content):
    return {"role": role, "content": content}


@pytest.fixture
def rules(tmp_path):
    path = tmp_path / "scenes.yaml"
    path.write_text(RULES, encoding="utf-8")
    return load_scene_rules(path, 8)


def test_system_prefix_wins_and_keeps_exact_whitespace(rules):
    messages = [
        message("system", [{"type": "text", "text": "Ignored system block"}]),
        message("system", "  "),
        message("system", "Agent: Example with suffix"),
        message("system", "Another identity"),
        message("user", "Task: run diagnostics"),
        message("user", "REPORT FORMAT: 故障原因"),
    ]
    decision = rules.match(messages, [], 8)
    assert (decision.scene, decision.budget, decision.source) == ("identity", 5, "system_prefix")
    assert rules.match(messages, ["tool"], 8).scene == "report"
    messages[4]["content"] = " Task: run diagnostics"
    assert rules.match(messages, [], 8).scene == "report"
    messages[4]["content"] = "Task: run diagnostics"
    messages[2]["content"] = "agent: Example"
    assert rules.match(messages, [], 8).scene == "report"


@pytest.mark.parametrize(
    ("content", "scene", "reason"),
    [
        ("Report format ROOT\tCAUSE; Function", "report", None),
        ("Report format查找故障原因", None, "below_min_score"),
        ("Report format: 设备故障原因分析", "report", None),
        ("Report format: incident summary", None, "below_min_score"),
        ("root cause: incident summary", None, "below_min_score"),
        ("multifunction variable", None, "below_min_score"),
        ("Step 1 variable", "code", None),
        ("Step 1", None, "below_min_score"),
        ("def demo(): pass", None, "below_min_score"),
        ("  ", None, "no_user_text"),
    ],
)
def test_required_gates_keywords_and_configured_structure(rules, content, scene, reason):
    decision = rules.match([message("user", content)], None, 7)
    assert (decision.scene, decision.reason) == (scene, reason)
    assert decision.budget == {"report": 4, "code": 6, None: 7}[scene]


def test_latest_nonempty_user_parts_skip_images_and_other_roles(rules):
    messages = [
        message("user", "Report format: root cause"),
        message("user", [{"type": "image_url", "image_url": {"url": "image"}}]),
        message("user", [{"type": "text", "text": "function"}]),
        message("user", " "),
        message("assistant", "Report format: root cause"),
    ]
    assert rules.match(messages, None, 8).scene == "code"


def test_ties_and_minimum_margin(tmp_path):
    path = tmp_path / "scenes.yaml"
    path.write_text(
        """
min_margin: 2
scenes:
  - scene: one
    expected_verify_tokens: 3
    text: {strong: [alpha], weak: [extra]}
  - scene: two
    expected_verify_tokens: 4
    text: {strong: [beta]}
""",
        encoding="utf-8",
    )
    rules = load_scene_rules(path, 8)
    assert rules.match([message("user", "alpha beta")], None, 8).reason == "text_tie"
    assert rules.match([message("user", "alpha beta extra")], None, 8).reason == "below_min_margin"
    assert rules.match([message("user", "alpha extra")], None, 8).scene == "one"


@pytest.mark.parametrize(
    ("config", "field"),
    [
        ("null", "rules"),
        ("unexpected: true\n" + RULES, "unexpected"),
        ("scenes: []", "scenes"),
        ("scenes: []\nscenes: []", "duplicate field 'scenes'"),
        ("scenes: [", "scenes.yaml"),
        ("min_margin: -1\n" + RULES, "min_margin"),
        ("min_score: .inf\n" + RULES, "min_score"),
        ("min_score: true\n" + RULES, "min_score"),
        (RULES.replace("tokens: 5", "tokens: 9"), "scenes[0].expected_verify_tokens"),
        (RULES.replace("tokens: 5", "tokens: true"), "scenes[0].expected_verify_tokens"),
        (RULES.replace("scene: code", "scene: report"), "scenes[2].scene"),
        (RULES.replace("tools_empty: true", "tools_empty: yes, maybe"), "scenes[0].identity.tools_empty"),
        (RULES.replace("tools_empty: true", "other: true"), "scenes[0].identity"),
        (RULES.replace('system_prefix: "Agent: Example"', 'system_prefix: " "'), "scenes[0].identity.system_prefix"),
        (RULES.replace("scene: report\n", 'scene: report\n    identity: {system_prefix: "Agent"}\n'), "overlaps"),
        (RULES.replace('required_all: ["Report format"]', "required_all: []"), "scenes[1].text.required_all"),
        (RULES.replace('structures: ["numbered_steps"]', "structures: [unknown]"), "scenes[2].text.structures"),
        ("scenes: [{scene: empty, expected_verify_tokens: 1, text: {}}]", "scenes[0].text"),
        ("scenes: [{scene: empty, expected_verify_tokens: 1}]", "scenes[0]"),
    ],
)
def test_load_errors_include_path_and_field(tmp_path, config, field):
    path = tmp_path / "scenes.yaml"
    path.write_text(config, encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        load_scene_rules(path, 8)
    assert repr(str(path)) in str(exc.value)
    assert field in str(exc.value)


def test_replay_counts_correct_misclassified_and_default(rules, tmp_path):
    path = tmp_path / "requests.jsonl"
    rows = [
        {"id": "a", "category": "code", "messages": [message("user", "write a function")]},
        {"id": "b", "category": "code", "messages": [message("user", "Report format: root cause")]},
        {"id": "c", "category": "code", "messages": [message("user", "hello")]},
        {"id": "d", "category": None, "messages": [message("user", "hello")]},
    ]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    result = replay(path, rules, 8)
    assert result["summary"] == [
        {"category": "code", "correct": 1, "misclassified": 1, "defaulted": 1},
        {"category": None, "correct": 0, "misclassified": 0, "defaulted": 1},
    ]
    assert [(row["request_id"], row["expected_verify_tokens"], row["source"]) for row in result["decisions"]] == [
        ("a", 6, "text"),
        ("b", 4, "text"),
        ("c", 8, "default"),
        ("d", 8, "default"),
    ]
