from collections.abc import Iterator
from typing import Any

from yumemi.data.context import SourceContext
from yumemi.data.records import ChatMessage, Probe
from yumemi.data.sources.base import chat_sources, probe_sources
from yumemi.data.user.generator import SyntheticUserGenerator
from yumemi.data.user.persona import Persona, fact_probe_prompts, load_persona
from yumemi.tracing import Level, tracer


class SyntheticUserSource:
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
        self.persona = persona
        self.name = f"synthetic_user:{persona.name}"
        self.generator = SyntheticUserGenerator(
            persona=persona,
            n_user_messages=n_user_messages,
            days=days,
            start=start,
            template_holdout_fraction=template_holdout_fraction,
            seed_offset=seed_offset,
            fact_mention_prob=fact_mention_prob,
        )

    def messages(self, ctx: SourceContext) -> Iterator[ChatMessage]:
        yield from self.generator.generate(ctx.seed)


class SyntheticUserFactProbes:
    def __init__(self, persona: Persona):
        self.persona = persona
        self.name = f"synthetic_user_facts:{persona.name}"

    def probes(self, ctx: SourceContext) -> Iterator[Probe]:
        t = tracer()
        with t.span("probes.synthetic_user_facts", Level.INFO, persona=self.persona.name):
            for fact_key, value in self.persona.facts.items():
                completion_prompt, question_prompt = fact_probe_prompts(self.persona, fact_key)
                completion = Probe(
                    id=f"{self.persona.name}-fact-{fact_key}-completion",
                    kind="fact_completion",
                    prompt=completion_prompt,
                    answers=(value,),
                    meta={"persona": self.persona.name, "fact_key": fact_key},
                )
                t.count("probes.synthetic_user_facts")
                t.sample("probes.synthetic_user_facts", completion.to_dict(), level=Level.TRACE)
                yield completion

                question = Probe(
                    id=f"{self.persona.name}-fact-{fact_key}-question",
                    kind="fact_question",
                    prompt=question_prompt,
                    answers=(value,),
                    meta={"persona": self.persona.name, "fact_key": fact_key},
                )
                t.count("probes.synthetic_user_facts")
                t.sample("probes.synthetic_user_facts", question.to_dict(), level=Level.TRACE)
                yield question


@chat_sources.register("synthetic_user")
def build_synthetic_user(
    persona: str = "lab",
    persona_overrides: dict[str, Any] | None = None,
    n_user_messages: int = 300,
    days: int = 30,
    start: str = "2026-01-01",
    template_holdout_fraction: float = 0.0,
    seed_offset: int = 0,
    fact_mention_prob: float | None = None,
) -> SyntheticUserSource:
    resolved = load_persona(persona, persona_overrides)
    return SyntheticUserSource(
        persona=resolved,
        n_user_messages=n_user_messages,
        days=days,
        start=start,
        template_holdout_fraction=template_holdout_fraction,
        seed_offset=seed_offset,
        fact_mention_prob=fact_mention_prob,
    )


@probe_sources.register("synthetic_user_facts")
def build_synthetic_user_facts(
    persona: str = "lab",
    persona_overrides: dict[str, Any] | None = None,
) -> SyntheticUserFactProbes:
    resolved = load_persona(persona, persona_overrides)
    return SyntheticUserFactProbes(persona=resolved)
