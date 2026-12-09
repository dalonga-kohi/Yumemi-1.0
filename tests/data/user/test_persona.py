import pytest

from yumemi.data.user import deep_merge, fact_probe_prompts, list_presets, load_persona


def test_presets_available_and_loadable():
    presets = list_presets()
    assert {"lab", "formal", "bursty", "pl_en_student"}.issubset(presets)
    for name in presets:
        persona = load_persona(name)
        assert persona.name == name
        assert persona.facts
        assert persona.topics


def test_lab_preset_matches_spec():
    lab = load_persona("lab")
    assert lab.facts["cat_name"] == "pixel"
    assert {"cat_name", "university", "city", "favorite_food"}.issubset(lab.facts)
    assert lab.style.lowercase_prob >= 0.8
    assert "ngl" in lab.style.slang
    assert "xd" in lab.style.slang


def test_persona_overrides_deep_merge():
    merged = deep_merge({"a": {"x": 1, "y": 2}, "b": 3}, {"a": {"y": 99}})
    assert merged == {"a": {"x": 1, "y": 99}, "b": 3}

    custom = load_persona(
        "lab",
        {
            "facts": {"cat_name": "nova", "favorite_color": "teal"},
            "style": {"typo_rate": 0.0, "lowercase_prob": 0.0},
        },
    )
    assert custom.facts["cat_name"] == "nova"
    assert custom.facts["favorite_color"] == "teal"
    assert custom.facts["favorite_food"] == "ramen"
    assert custom.style.typo_rate == 0.0
    assert custom.style.lowercase_prob == 0.0
    assert "ngl" in custom.style.slang

    completion, question = fact_probe_prompts(custom, "favorite_color")
    assert completion == "my favorite color is"
    assert question == "what is my favorite color?"


def test_unknown_preset_raises():
    with pytest.raises(KeyError):
        load_persona("nonexistent_preset")
