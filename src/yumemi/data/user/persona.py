from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PRESETS_DIR = Path(__file__).parent / "presets"

DEFAULT_PREFIX_SLANG = ("ngl", "tbh", "lowkey", "honestly", "omg", "wait", "kurde", "serio", "btw")

DEFAULT_FACT_PROBES: dict[str, tuple[str, str]] = {
    "cat_name": ("my cat is named", "what is my cat's name?"),
    "university": ("i study at", "which university do i go to?"),
    "city": ("i live in", "what city do i live in?"),
    "favorite_food": ("my favorite food is", "what is my favorite food?"),
    "hobby": ("my favorite hobby is", "what is my favorite hobby?"),
    "favorite_drink": ("my favorite drink is", "what is my favorite drink?"),
}


@dataclass(frozen=True, slots=True)
class PunctuationHabits:
    drop_period_prob: float = 0.0
    exclamation_rate: float = 0.05
    ellipsis_rate: float = 0.03
    question_repeat_rate: float = 0.0


@dataclass(frozen=True, slots=True)
class StyleTraits:
    lowercase_prob: float = 0.5
    slang: dict[str, float] = field(default_factory=dict)
    prefix_slang: tuple[str, ...] = DEFAULT_PREFIX_SLANG
    emoji_rate: float = 0.0
    emojis: tuple[str, ...] = ()
    typo_rate: float = 0.0
    punctuation: PunctuationHabits = field(default_factory=PunctuationHabits)
    length_weights: dict[str, float] = field(default_factory=lambda: {"short": 0.4, "medium": 0.4, "long": 0.2})
    burstiness: float = 0.2
    max_burst: int = 3
    active_hours: tuple[int, int] = (9, 23)


@dataclass(frozen=True, slots=True)
class TopicBank:
    user: tuple[str, ...]
    burst: tuple[str, ...]
    elaborations: tuple[str, ...]
    partner: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Persona:
    name: str
    author: str
    partner_name: str
    style: StyleTraits
    facts: dict[str, str]
    fact_mention_prob: float
    fact_templates: dict[str, tuple[str, ...]]
    fact_probes: dict[str, tuple[str, str]]
    topics: dict[str, TopicBank]


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def list_presets() -> list[str]:
    return sorted(p.stem for p in PRESETS_DIR.glob("*.yaml"))


def load_preset_raw(name: str) -> dict[str, Any]:
    path = PRESETS_DIR / f"{name}.yaml"
    if not path.is_file():
        raise KeyError(f"unknown persona preset '{name}', known: {list_presets()}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"invalid preset file: {path}")
    return data


def persona_from_dict(data: dict[str, Any]) -> Persona:
    style_raw = dict(data.get("style", {}))
    punct_raw = style_raw.pop("punctuation", {})
    punctuation = PunctuationHabits(
        drop_period_prob=float(punct_raw.get("drop_period_prob", 0.0)),
        exclamation_rate=float(punct_raw.get("exclamation_rate", 0.05)),
        ellipsis_rate=float(punct_raw.get("ellipsis_rate", 0.03)),
        question_repeat_rate=float(punct_raw.get("question_repeat_rate", 0.0)),
    )
    hours_raw = style_raw.get("active_hours", [9, 23])
    style = StyleTraits(
        lowercase_prob=float(style_raw.get("lowercase_prob", 0.5)),
        slang={str(k): float(v) for k, v in style_raw.get("slang", {}).items()},
        prefix_slang=tuple(style_raw.get("prefix_slang", DEFAULT_PREFIX_SLANG)),
        emoji_rate=float(style_raw.get("emoji_rate", 0.0)),
        emojis=tuple(style_raw.get("emojis", ())),
        typo_rate=float(style_raw.get("typo_rate", 0.0)),
        punctuation=punctuation,
        length_weights={
            str(k): float(v)
            for k, v in style_raw.get("length_weights", {"short": 0.4, "medium": 0.4, "long": 0.2}).items()
        },
        burstiness=float(style_raw.get("burstiness", 0.2)),
        max_burst=max(2, int(style_raw.get("max_burst", 3))),
        active_hours=(int(hours_raw[0]), int(hours_raw[1])),
    )
    topics = {
        str(topic): TopicBank(
            user=tuple(bank.get("user", ())),
            burst=tuple(bank.get("burst", ())),
            elaborations=tuple(bank.get("elaborations", ())),
            partner=tuple(bank.get("partner", ())),
        )
        for topic, bank in data.get("topics", {}).items()
    }
    if not topics:
        raise ValueError("persona must define at least one topic")
    fact_templates = {str(k): tuple(v) for k, v in data.get("fact_templates", {}).items()}
    fact_probes = {str(k): (str(v[0]), str(v[1])) for k, v in data.get("fact_probes", {}).items()}
    name = str(data["name"])
    return Persona(
        name=name,
        author=str(data.get("author", name)),
        partner_name=str(data.get("partner_name", "friend")),
        style=style,
        facts={str(k): str(v) for k, v in data.get("facts", {}).items()},
        fact_mention_prob=float(data.get("fact_mention_prob", 0.14)),
        fact_templates=fact_templates,
        fact_probes=fact_probes,
        topics=topics,
    )


def load_persona(name: str = "lab", overrides: dict[str, Any] | None = None) -> Persona:
    raw = load_preset_raw(name)
    if overrides:
        raw = deep_merge(raw, overrides)
    return persona_from_dict(raw)


def fact_probe_prompts(persona: Persona, fact_key: str) -> tuple[str, str]:
    if fact_key in persona.fact_probes:
        return persona.fact_probes[fact_key]
    if fact_key in DEFAULT_FACT_PROBES:
        return DEFAULT_FACT_PROBES[fact_key]
    label = fact_key.replace("_", " ")
    return (f"my {label} is", f"what is my {label}?")


def fact_templates_for(persona: Persona, fact_key: str) -> tuple[str, ...]:
    if templates := persona.fact_templates.get(fact_key):
        return templates
    label = fact_key.replace("_", " ")
    return (
        f"My {label} is {{value}}.",
        f"Was just thinking about my {label}, {{value}}.",
        f"Someone asked about my {label} and I told them {{value}}.",
        f"Pretty sure {{value}} will always be my {label}.",
    )
