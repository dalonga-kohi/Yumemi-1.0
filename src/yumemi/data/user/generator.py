import random
import re
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime, timedelta

from yumemi.data.records import ChatMessage, Role
from yumemi.data.user.persona import Persona, TopicBank, fact_templates_for
from yumemi.data.user.style import apply_style
from yumemi.tracing import Level, tracer

_TOKEN_RE = re.compile(r"[A-Za-z]+")


def partition_templates[T](
    items: Sequence[T],
    holdout_fraction: float,
) -> tuple[list[tuple[int, T]], list[tuple[int, T]]]:
    indexed = list(enumerate(items))
    if holdout_fraction <= 0.0 or len(indexed) < 2:
        return indexed, indexed
    n_holdout = max(1, min(len(indexed) - 1, round(len(indexed) * holdout_fraction)))
    split_at = len(indexed) - n_holdout
    return indexed[:split_at], indexed[split_at:]


def compute_session_cutoff(num_sessions: int, holdout_fraction: float) -> int:
    if holdout_fraction <= 0.0 or num_sessions < 2:
        return num_sessions
    n_holdout = max(1, min(num_sessions - 1, round(num_sessions * holdout_fraction)))
    return num_sessions - n_holdout


def _parse_start(start: str) -> datetime:
    dt = datetime.fromisoformat(start)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


def _plan_session_counts(
    n_user_messages: int,
    holdout_fraction: float,
    rng: random.Random,
) -> list[int]:
    if n_user_messages <= 0:
        return []
    target = max(1, round(n_user_messages / 12))
    num_sessions = min(n_user_messages, target)
    if holdout_fraction > 0.0 and n_user_messages >= 2:
        num_sessions = max(2, num_sessions)
    counts = [1] * num_sessions
    remaining = n_user_messages - num_sessions
    weights = [rng.uniform(0.6, 1.4) for _ in range(num_sessions)]
    total_w = sum(weights)
    for i, w in enumerate(weights):
        extra = int(remaining * (w / total_w))
        counts[i] += extra
    leftover = n_user_messages - sum(counts)
    indices = list(range(num_sessions))
    rng.shuffle(indices)
    for i in range(leftover):
        counts[indices[i % num_sessions]] += 1
    return counts


def _plan_session_starts(
    start_dt: datetime,
    days: int,
    num_sessions: int,
    active_hours: tuple[int, int],
    rng: random.Random,
) -> list[datetime]:
    start_hour, end_hour = active_hours
    if end_hour <= start_hour:
        end_hour = min(23, start_hour + 1)
    starts: list[datetime] = []
    for i in range(num_sessions):
        lo = (i / num_sessions) * days
        hi = ((i + 1) / num_sessions) * days
        day_float = rng.uniform(lo, hi)
        day_offset = min(days - 1, int(day_float))
        hour = rng.randint(start_hour, end_hour - 1)
        minute = rng.randint(0, 59)
        second = rng.randint(0, 59)
        ts = start_dt + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)
        starts.append(ts)
    starts.sort()
    return starts


def _sample_length_bucket(weights: dict[str, float], rng: random.Random) -> str:
    buckets = ("short", "medium", "long")
    probs = [max(0.0, float(weights.get(b, 0.0))) for b in buckets]
    total = sum(probs)
    if total <= 0.0:
        return "medium"
    r = rng.random() * total
    acc = 0.0
    for bucket, weight in zip(buckets, probs, strict=True):
        acc += weight
        if r <= acc:
            return bucket
    return buckets[-1]


class SyntheticUserGenerator:
    def __init__(
        self,
        persona: Persona,
        n_user_messages: int = 300,
        days: int = 30,
        start: str = "2026-01-01",
        template_holdout_fraction: float = 0.0,
        seed_offset: int = 0,
        fact_mention_prob: float | None = None,
    ):
        if n_user_messages < 0:
            raise ValueError("n_user_messages must be >= 0")
        if days < 1:
            raise ValueError("days must be >= 1")
        if not 0.0 <= template_holdout_fraction < 1.0:
            raise ValueError("template_holdout_fraction must be in [0.0, 1.0)")
        self.persona = persona
        self.n_user_messages = n_user_messages
        self.days = days
        self.start = start
        self.template_holdout_fraction = template_holdout_fraction
        self.seed_offset = seed_offset
        self.fact_mention_prob = persona.fact_mention_prob if fact_mention_prob is None else fact_mention_prob

    def _partitioned_topics(
        self,
    ) -> dict[str, dict[str, tuple[list[tuple[int, str]], list[tuple[int, str]]]]]:
        out: dict[str, dict[str, tuple[list[tuple[int, str]], list[tuple[int, str]]]]] = {}
        for name, bank in self.persona.topics.items():
            out[name] = self._partition_bank(bank)
        return out

    def _partition_bank(
        self,
        bank: TopicBank,
    ) -> dict[str, tuple[list[tuple[int, str]], list[tuple[int, str]]]]:
        frac = self.template_holdout_fraction
        return {
            "user": partition_templates(bank.user, frac),
            "burst": partition_templates(bank.burst, frac),
            "elaborations": partition_templates(bank.elaborations, frac),
            "partner": partition_templates(bank.partner, frac),
        }

    def _partitioned_facts(self) -> dict[str, tuple[list[tuple[int, str]], list[tuple[int, str]]]]:
        frac = self.template_holdout_fraction
        return {
            key: partition_templates(fact_templates_for(self.persona, key), frac)
            for key in self.persona.facts
        }

    def generate(self, seed: int) -> Iterator[ChatMessage]:
        effective_seed = seed + self.seed_offset
        rng = random.Random(effective_seed)
        t = tracer()
        source_name = f"synthetic_user:{self.persona.name}"
        session_counts = _plan_session_counts(self.n_user_messages, self.template_holdout_fraction, rng)
        num_sessions = len(session_counts)
        cutoff = compute_session_cutoff(num_sessions, self.template_holdout_fraction)
        start_dt = _parse_start(self.start)
        session_starts = _plan_session_starts(start_dt, self.days, num_sessions, self.persona.style.active_hours, rng)

        topic_parts = self._partitioned_topics()
        fact_parts = self._partitioned_facts()
        topic_names = sorted(topic_parts)
        fact_keys = sorted(self.persona.facts)
        unmentioned_facts = list(fact_keys)
        rng.shuffle(unmentioned_facts)

        msg_index = 0
        remaining_total_user = self.n_user_messages
        prev_session_end: datetime | None = None
        pools: dict[tuple[str, int], list[tuple[int, str]]] = {}

        def draw(pool_key: str, items: list[tuple[int, str]], part_idx: int) -> tuple[int, str]:
            key = (pool_key, part_idx)
            deck = pools.get(key)
            if not deck:
                deck = list(items)
                rng.shuffle(deck)
                pools[key] = deck
            return deck.pop()

        def make_msg(
            session_id: str,
            role: Role,
            text: str,
            meta: dict[str, object],
            current_ts: datetime,
        ) -> ChatMessage:
            nonlocal msg_index
            msg_id = f"{self.persona.name}-{effective_seed}-{msg_index:06d}"
            msg_index += 1
            author = self.persona.author if role is Role.USER else self.persona.partner_name
            msg = ChatMessage(
                id=msg_id,
                session_id=session_id,
                timestamp=current_ts,
                author=author,
                role=role,
                text=text,
                source=source_name,
                meta=meta,
            )
            t.count(f"synthetic_user.messages.{role.value}")
            facts = meta.get("facts")
            if isinstance(facts, list) and facts:
                t.count("synthetic_user.facts_mentioned", len(facts))
            t.sample("synthetic_user.messages", msg.to_dict(), level=Level.TRACE)
            return msg

        with t.span(
            "synthetic_user.generate",
            Level.INFO,
            persona=self.persona.name,
            n_user_messages=self.n_user_messages,
            days=self.days,
            sessions=num_sessions,
            seed=effective_seed,
            holdout_fraction=self.template_holdout_fraction,
        ):
            for session_idx, (user_budget, planned_start) in enumerate(
                zip(session_counts, session_starts, strict=True)
            ):
                is_holdout = session_idx >= cutoff
                part_idx = 1 if is_holdout else 0
                session_id = f"{self.persona.name}-s{session_idx + 1:04d}"
                t.count("synthetic_user.sessions")

                ts = planned_start
                if prev_session_end is not None and ts <= prev_session_end:
                    ts = prev_session_end + timedelta(minutes=rng.randint(15, 90))

                topic_name = rng.choice(topic_names)
                bank = topic_parts[topic_name]

                if rng.random() < 0.5 and bank["partner"][part_idx]:
                    p_idx, p_text = draw(f"topic:{topic_name}:partner", bank["partner"][part_idx], part_idx)
                    yield make_msg(
                        session_id,
                        Role.OTHER,
                        p_text,
                        {
                            "session_index": session_idx,
                            "holdout": is_holdout,
                            "topic": topic_name,
                            "template_id": f"topic:{topic_name}:partner:{p_idx}",
                            "facts": [],
                        },
                        ts,
                    )
                    ts = ts + timedelta(seconds=rng.randint(12, 120))

                user_left = user_budget
                while user_left > 0:
                    if rng.random() < 0.15 and len(topic_names) > 1:
                        topic_name = rng.choice(topic_names)
                        bank = topic_parts[topic_name]

                    burst_size = 1
                    if user_left > 1 and rng.random() < self.persona.style.burstiness:
                        burst_size = rng.randint(2, min(self.persona.style.max_burst, user_left))

                    for burst_pos in range(burst_size):
                        must_mention = (
                            self.fact_mention_prob > 0.0
                            and bool(unmentioned_facts)
                            and remaining_total_user <= len(unmentioned_facts)
                        )
                        mention_fact = bool(fact_keys) and (
                            must_mention
                            or (burst_pos == 0 and rng.random() < self.fact_mention_prob)
                        )

                        if mention_fact:
                            if unmentioned_facts and (must_mention or rng.random() < 0.75):
                                fact_key = unmentioned_facts.pop()
                            else:
                                fact_key = rng.choice(fact_keys)
                            f_idx, f_tpl = draw(f"fact:{fact_key}", fact_parts[fact_key][part_idx], part_idx)
                            fact_value = self.persona.facts[fact_key]
                            raw_text = f_tpl.format(value=fact_value)
                            protected = {w.lower() for w in _TOKEN_RE.findall(fact_value)}
                            styled = apply_style(raw_text, self.persona.style, rng, protected=protected)
                            meta: dict[str, object] = {
                                "session_index": session_idx,
                                "holdout": is_holdout,
                                "topic": topic_name,
                                "template_id": f"fact:{fact_key}:{f_idx}",
                                "facts": [fact_key],
                            }
                        else:
                            if burst_pos > 0 and bank["burst"][part_idx]:
                                t_idx, raw_text = draw(f"topic:{topic_name}:burst", bank["burst"][part_idx], part_idx)
                                tpl_id = f"topic:{topic_name}:burst:{t_idx}"
                            else:
                                u_idx, base_text = draw(f"topic:{topic_name}:user", bank["user"][part_idx], part_idx)
                                tpl_id = f"topic:{topic_name}:user:{u_idx}"
                                bucket = _sample_length_bucket(self.persona.style.length_weights, rng)
                                elabs = bank["elaborations"][part_idx]
                                raw_text = base_text
                                if bucket == "medium" and elabs and rng.random() < 0.45:
                                    _, elab = draw(f"topic:{topic_name}:elab", elabs, part_idx)
                                    raw_text = f"{base_text} {elab}"
                                elif bucket == "long" and elabs:
                                    k = min(len(elabs), rng.randint(1, 2))
                                    chosen = [
                                        draw(f"topic:{topic_name}:elab", elabs, part_idx)[1] for _ in range(k)
                                    ]
                                    raw_text = " ".join([base_text, *chosen])
                            styled = apply_style(raw_text, self.persona.style, rng)
                            meta = {
                                "session_index": session_idx,
                                "holdout": is_holdout,
                                "topic": topic_name,
                                "template_id": tpl_id,
                                "facts": [],
                            }

                        yield make_msg(session_id, Role.USER, styled, meta, ts)
                        user_left -= 1
                        remaining_total_user -= 1
                        if burst_pos < burst_size - 1:
                            ts = ts + timedelta(seconds=rng.randint(2, 18))

                    if bank["partner"][part_idx] and (user_left > 0 or rng.random() < 0.7):
                        ts = ts + timedelta(seconds=rng.randint(15, 210))
                        p_idx, p_text = draw(f"topic:{topic_name}:partner", bank["partner"][part_idx], part_idx)
                        yield make_msg(
                            session_id,
                            Role.OTHER,
                            p_text,
                            {
                                "session_index": session_idx,
                                "holdout": is_holdout,
                                "topic": topic_name,
                                "template_id": f"topic:{topic_name}:partner:{p_idx}",
                                "facts": [],
                            },
                            ts,
                        )
                    if user_left > 0:
                        ts = ts + timedelta(seconds=rng.randint(15, 240))

                prev_session_end = ts
