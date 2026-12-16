from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from yumemi.paths import datasets_dir
from yumemi.registry import ComponentSpec


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TraceConfig(Strict):
    level: Literal["off", "info", "debug", "trace"] = "info"
    sample_capacity: int = 32
    resource_interval_s: float | None = 5.0


class CorpusConfig(Strict):
    kind: Literal["text", "chat"]
    sources: list[ComponentSpec]
    steps: list[ComponentSpec] = Field(default_factory=list)
    splitter: ComponentSpec = Field(
        default_factory=lambda: ComponentSpec(kind="hash", params={"fractions": {"train": 0.95, "val": 0.05}})
    )
    token_roles: list[str] = Field(default_factory=lambda: ["user"])
    tokenize: bool = True


class TokenizerConfig(Strict):
    spec: ComponentSpec
    fit_corpora: list[str] | None = None


class DataConfig(Strict):
    name: str
    seed: int = 1337
    offline: bool = False
    output_dir: Path | None = None
    tokenizer: TokenizerConfig
    shard_tokens: int = 2**26
    encode_batch: int = 1024
    corpora: dict[str, CorpusConfig]
    probes: dict[str, ComponentSpec] = Field(default_factory=dict)
    trace: TraceConfig = Field(default_factory=TraceConfig)

    def resolved_output_dir(self) -> Path:
        return self.output_dir or datasets_dir() / self.name
