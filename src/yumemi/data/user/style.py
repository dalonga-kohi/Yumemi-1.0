import random
import re

from yumemi.data.user.persona import PunctuationHabits, StyleTraits

_WORD_RE = re.compile(r"[A-Za-z]+|[^A-Za-z]+")

_QWERTY_ADJACENT: dict[str, str] = {
    "a": "qwsz",
    "b": "vghn",
    "c": "xdfv",
    "d": "serfcx",
    "e": "wsdr",
    "f": "drtgvc",
    "g": "ftyhbv",
    "h": "gyujnb",
    "i": "ujko",
    "j": "huikmn",
    "k": "jiolm",
    "l": "kop",
    "m": "njk",
    "n": "bhjm",
    "o": "iklp",
    "p": "ol",
    "q": "wa",
    "r": "edft",
    "s": "awedxz",
    "t": "rfgy",
    "u": "yhji",
    "v": "cfgb",
    "w": "qase",
    "x": "zsdc",
    "y": "tghu",
    "z": "asx",
}


def _mutate_word(word: str, rng: random.Random) -> str:
    op = rng.random()
    idx = rng.randint(1, len(word) - 2)
    if op < 0.4:
        ch = word[idx]
        neighbors = _QWERTY_ADJACENT.get(ch.lower())
        if neighbors:
            replacement = rng.choice(neighbors)
            if ch.isupper():
                replacement = replacement.upper()
            return word[:idx] + replacement + word[idx + 1 :]
    if op < 0.72:
        return word[:idx] + word[idx + 1] + word[idx] + word[idx + 2 :]
    return word[:idx] + word[idx + 1 :]


def apply_typos(text: str, rate: float, rng: random.Random, protected: set[str] | None = None) -> str:
    if rate <= 0.0:
        return text
    skip = protected or set()
    parts = _WORD_RE.findall(text)
    out: list[str] = []
    for part in parts:
        if len(part) >= 4 and part.isalpha() and part.lower() not in skip and rng.random() < rate:
            out.append(_mutate_word(part, rng))
        else:
            out.append(part)
    return "".join(out)


def apply_punctuation(text: str, habits: PunctuationHabits, rng: random.Random) -> str:
    result = text.strip()
    if not result:
        return result
    if result.endswith(".") and not result.endswith("..."):
        if rng.random() < habits.drop_period_prob:
            result = result[:-1]
            if rng.random() < habits.ellipsis_rate:
                result = f"{result}..."
        elif rng.random() < habits.exclamation_rate:
            result = f"{result[:-1]}!"
        elif rng.random() < habits.ellipsis_rate:
            result = f"{result[:-1]}..."
    elif result.endswith("?"):
        if rng.random() < habits.question_repeat_rate:
            result = f"{result}{'?' * rng.randint(1, 2)}"
    elif result.endswith("!"):
        if rng.random() < habits.exclamation_rate:
            result = f"{result}!"
    elif rng.random() < habits.ellipsis_rate:
        result = f"{result}..."
    return result


def apply_slang(text: str, style: StyleTraits, rng: random.Random) -> str:
    if not style.slang:
        return text
    lower_words = set(re.findall(r"[a-zA-Z]+", text.lower()))
    prefix_set = set(style.prefix_slang)
    prefixes: list[str] = []
    suffixes: list[str] = []
    for token, prob in style.slang.items():
        if token.lower() in lower_words:
            continue
        if rng.random() < prob:
            if token in prefix_set:
                prefixes.append(token)
            else:
                suffixes.append(token)
    result = text
    if prefixes:
        result = f"{rng.choice(prefixes)} {result}"
    if suffixes:
        result = f"{result} {rng.choice(suffixes)}"
    return result


def apply_emoji(text: str, style: StyleTraits, rng: random.Random) -> str:
    if not style.emojis or style.emoji_rate <= 0.0:
        return text
    if rng.random() >= style.emoji_rate:
        return text
    count = 2 if style.emoji_rate >= 0.5 and rng.random() < 0.25 else 1
    chosen = "".join(rng.choice(style.emojis) for _ in range(count))
    return f"{text} {chosen}"


def apply_style(
    text: str,
    style: StyleTraits,
    rng: random.Random,
    protected: set[str] | None = None,
) -> str:
    result = apply_punctuation(text, style.punctuation, rng)
    if rng.random() < style.lowercase_prob:
        result = result.lower()
    skip = set(protected or ())
    skip.update(token.lower() for token in style.slang)
    result = apply_typos(result, style.typo_rate, rng, protected=skip)
    result = apply_slang(result, style, rng)
    result = apply_emoji(result, style, rng)
    return result
