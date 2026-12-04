# SPDX-License-Identifier: Apache-2.0

"""Compile scene rules at startup and classify raw Chat Completions input."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from math import isfinite
from pathlib import Path

import regex as re
import yaml

_CJK = re.compile(r"[\u3400-\u9fff]")
_STRUCTURES = {
    "code_block": (re.compile(r"\x60{3}[\s\S]*?\x60{3}"), 4, 1),
    "code_signature": (re.compile(r"(?m)^\s*(?:def|class|import|from)\s+[A-Za-z_]"), 3, 1),
    "latex": (re.compile(r"\$\$[\s\S]*?\$\$|\$[^$\n]+\$|\\(?:frac|sum|int|sqrt|prod)\b"), 3, 1),
    "numbered_steps": (re.compile(r"(?:第[一二三四五六七八九十\d]+步|step\s*\d+|phase\s*\d+)", re.I), 2, 3),
    "choice_list": (re.compile(r"(?mi)^\s*([A-H])[.)、:：]\s*\S+"), 3, 1),
    "count_fields": (re.compile(r"\b[A-Za-z][A-Za-z0-9_]*_count\b"), 3, 1),
    "sql_statement": (re.compile(r"(?i)\b(?:select|insert|update|delete)\s+(?:from|into|set|\*)?"), 3, 1),
}
_KEYWORD_FIELDS = ("required_all", "required_any", "strong", "weak")
Keyword = str | re.Pattern[str]


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        keys = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node)
            if not isinstance(key, str):
                raise yaml.constructor.ConstructorError(None, None, "expected a string field name", key_node.start_mark)
            if key in keys:
                raise yaml.constructor.ConstructorError(None, None, f"duplicate field {key!r}", key_node.start_mark)
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


@dataclass(frozen=True)
class IdentityConditions:
    system_prefix: str
    first_user_prefix: str | None
    tools_empty: bool | None


@dataclass(frozen=True)
class TextConditions:
    required_all: tuple[Keyword, ...]
    required_any: tuple[Keyword, ...]
    strong: tuple[Keyword, ...]
    weak: tuple[Keyword, ...]
    structures: tuple[str, ...]

    def score(self, text: str, folded: str, structure_scores: Mapping[str, int]) -> int | None:
        def matches(keyword: Keyword) -> bool:
            if isinstance(keyword, str):
                return keyword in folded
            return keyword.search(text) is not None

        if not all(map(matches, self.required_all)) or (self.required_any and not any(map(matches, self.required_any))):
            return None
        score = 100 if self.required_all or self.required_any else 0
        score += 3 * sum(map(matches, self.strong)) + sum(map(matches, self.weak))
        return score + sum(structure_scores[name] for name in self.structures)


@dataclass(frozen=True)
class SceneRule:
    scene: str
    budget: int
    identity: IdentityConditions | None
    text: TextConditions | None


@dataclass(frozen=True)
class SceneDecision:
    scene: str | None
    budget: int
    source: str
    reason: str | None = None


@dataclass(frozen=True)
class SceneRules:
    rules: tuple[SceneRule, ...]
    min_score: float
    min_margin: float
    structures: tuple[str, ...]

    def match(self, messages: Sequence[Mapping], tools: Sequence | None, default_budget: int) -> SceneDecision:
        system = next(
            (
                message["content"]
                for message in messages
                if message.get("role") == "system"
                and isinstance(message.get("content"), str)
                and message["content"].strip()
            ),
            "",
        )
        first_user = next((m.get("content") for m in messages if m.get("role") == "user"), None)
        for rule in self.rules:
            identity = rule.identity
            if identity is None or not system.startswith(identity.system_prefix):
                continue
            if identity.first_user_prefix is not None and (
                not isinstance(first_user, str) or not first_user.startswith(identity.first_user_prefix)
            ):
                continue
            if identity.tools_empty is not None and (not tools) != identity.tools_empty:
                continue
            # The loader rejects overlapping prefixes.
            return SceneDecision(rule.scene, rule.budget, "system_prefix")

        for message in reversed(messages):
            if message.get("role") != "user":
                continue
            text = _user_text(message.get("content"))
            if text.strip():
                return self._match_text(text, default_budget)
        return SceneDecision(None, default_budget, "default", "no_user_text")

    def _match_text(self, text: str, default_budget: int) -> SceneDecision:
        folded = text.casefold()
        structure_scores = {name: _structure_score(name, text) for name in self.structures}
        candidates = []
        for rule in self.rules:
            if rule.text is not None:
                score = rule.text.score(text, folded, structure_scores)
                if score is not None:
                    candidates.append((score, rule))

        if not candidates:
            return SceneDecision(None, default_budget, "default", "no_text_candidate")
        candidates.sort(key=lambda candidate: candidate[0], reverse=True)
        best_score, best = candidates[0]
        if best_score < self.min_score:
            return SceneDecision(None, default_budget, "default", "below_min_score")
        if len(candidates) > 1:
            margin = best_score - candidates[1][0]
            if margin == 0:
                return SceneDecision(None, default_budget, "default", "text_tie")
            if margin < self.min_margin:
                return SceneDecision(None, default_budget, "default", "below_min_margin")
        return SceneDecision(best.scene, best.budget, "text")


def _user_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, Mapping) and part.get("type") == "text" and isinstance(part.get("text"), str)
        )
    return ""


def _structure_score(name: str, text: str) -> int:
    pattern, points, cap = _STRUCTURES[name]
    if name == "choice_list":
        return points if len({label.upper() for label in pattern.findall(text)}) >= 3 else 0
    if name == "count_fields":
        return points if sum(1 for _ in islice(pattern.finditer(text), 2)) == 2 else 0
    return points * sum(1 for _ in islice(pattern.finditer(text), cap))


def _compile_keyword(keyword: str) -> Keyword:
    if _CJK.search(keyword) or not any(char.isalnum() for char in keyword):
        return keyword.casefold()
    phrase = r"\s+".join(re.escape(part) for part in keyword.split())
    if keyword[0].isalnum():
        phrase = r"(?<![\p{L}\p{N}_])" + phrase
    if keyword[-1].isalnum():
        phrase += r"(?![\p{L}\p{N}_])"
    return re.compile(phrase, re.IGNORECASE)


def _fields(value, field: str, *allowed: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a mapping")
    unknown = value.keys() - set(allowed)
    if unknown:
        raise ValueError(f"{field} has unknown fields: {', '.join(sorted(unknown))}")
    return value


def _string(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _strings(value, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list")
    strings = tuple(_string(item, f"{field}[{index}]").strip() for index, item in enumerate(value))
    if len({" ".join(item.casefold().split()) for item in strings}) != len(strings):
        raise ValueError(f"{field} has duplicate values")
    return strings


def _threshold(value, field: str, *, allow_zero: bool = False) -> float:
    if (
        type(value) not in (int, float)
        or not 0 <= value <= float("inf")
        or value == 0
        and not allow_zero
        or not isfinite(value)
    ):
        minimum = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{field} must be a finite {minimum} number")
    return float(value)


def _identity(value, field: str) -> IdentityConditions:
    raw = _fields(value, field, "system_prefix", "first_user_prefix", "tools_empty")
    prefix = _string(raw.get("system_prefix"), f"{field}.system_prefix")
    first_user = _string(raw["first_user_prefix"], f"{field}.first_user_prefix") if "first_user_prefix" in raw else None
    tools_empty = raw.get("tools_empty")
    if "tools_empty" in raw and type(tools_empty) is not bool:
        raise ValueError(f"{field}.tools_empty must be a boolean")
    return IdentityConditions(prefix, first_user, tools_empty)


def _text(value, field: str) -> TextConditions:
    raw = _fields(value, field, *_KEYWORD_FIELDS, "structures")
    if not raw:
        raise ValueError(f"{field} must define at least one condition")
    keywords = {
        key: tuple(map(_compile_keyword, _strings(raw[key], f"{field}.{key}"))) if key in raw else ()
        for key in _KEYWORD_FIELDS
    }
    structures = _strings(raw["structures"], f"{field}.structures") if "structures" in raw else ()
    if unknown := set(structures) - _STRUCTURES.keys():
        raise ValueError(f"{field}.structures has unknown features: {', '.join(sorted(unknown))}")
    return TextConditions(**keywords, structures=structures)


def _compile_rules(raw, max_width: int) -> SceneRules:
    root = _fields(raw, "rules", "scenes", "min_score", "min_margin")
    min_score = _threshold(root.get("min_score", 3), "min_score")
    min_margin = _threshold(root.get("min_margin", 1), "min_margin", allow_zero=True)
    scenes = root.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("scenes must be a non-empty list")
    names = set()
    prefixes = []
    structures = set()
    rules = []
    for index, item in enumerate(scenes):
        field = f"scenes[{index}]"
        raw_rule = _fields(item, field, "scene", "expected_verify_tokens", "identity", "text")
        scene = _string(raw_rule.get("scene"), f"{field}.scene").strip()
        if scene in names:
            raise ValueError(f"{field}.scene duplicates {scene!r}")
        names.add(scene)
        budget = raw_rule.get("expected_verify_tokens")
        if type(budget) is not int or not 1 <= budget <= max_width:
            raise ValueError(f"{field}.expected_verify_tokens must be an integer in 1..{max_width}")
        identity = _identity(raw_rule["identity"], f"{field}.identity") if "identity" in raw_rule else None
        text = _text(raw_rule["text"], f"{field}.text") if "text" in raw_rule else None
        if identity is None and text is None:
            raise ValueError(f"{field} must define identity or text conditions")
        if identity is not None:
            prefixes.append((identity.system_prefix, field))
        if text is not None:
            structures.update(text.structures)
        rules.append(SceneRule(scene, budget, identity, text))

    prefixes.sort()
    for (previous, previous_field), (current, field) in zip(prefixes, prefixes[1:]):
        if current.startswith(previous):
            raise ValueError(f"{field}.identity.system_prefix overlaps {previous_field}.identity.system_prefix")
    return SceneRules(tuple(rules), min_score, min_margin, tuple(sorted(structures)))


def load_scene_rules(path: str | Path, max_width: int) -> SceneRules:
    """Load and validate the YAML before serving traffic."""
    try:
        with Path(path).open(encoding="utf-8-sig") as handle:
            return _compile_rules(yaml.load(handle, Loader=_UniqueKeyLoader), max_width)
    except (OSError, ValueError, yaml.YAMLError, OverflowError, RecursionError) as exc:
        raise ValueError(f"scenario_verification_config.scene_rules_path {str(path)!r}: {exc}") from exc
