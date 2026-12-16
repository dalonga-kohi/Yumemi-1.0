from collections.abc import Iterable, Iterator
from itertools import batched

import numpy as np

from yumemi.config import CorpusConfig
from yumemi.data.pipeline import stamps
from yumemi.data.pipeline import tokenizer as tokenizer_builder
from yumemi.data.pipeline.codec import read_records
from yumemi.data.pipeline.context import StageContext
from yumemi.data.records import ChatMessage, Record
from yumemi.data.shards import ShardWriter
from yumemi.data.tokenization import Tokenizer
from yumemi.tracing import Level, tracer
from yumemi.tracing.progress import track


def _trainable(records: Iterable[Record], cfg: CorpusConfig) -> Iterator[Record]:
    roles = set(cfg.token_roles)
    for record in records:
        if isinstance(record, ChatMessage) and record.role.value not in roles:
            continue
        yield record


def _percentiles(lengths: list[int]) -> dict[str, float]:
    if not lengths:
        return {}
    values = np.percentile(np.asarray(lengths), [0, 50, 90, 99, 100])
    return dict(zip(["min", "p50", "p90", "p99", "max"], (round(float(v), 1) for v in values), strict=True))


def _encode_split(ctx: StageContext, tokenizer: Tokenizer, corpus: str, split: str, cfg: CorpusConfig) -> dict:
    trace = tracer()
    writer = ShardWriter(ctx.layout.tokens(corpus, split), tokenizer.vocab_size, tokenizer.eos_id,
                         ctx.config.shard_tokens, meta={"corpus": corpus, "split": split, "tokenizer": tokenizer.name})
    lengths: list[int] = []
    chars = 0
    records = _trainable(read_records(ctx.layout.split(corpus, split), cfg.kind), cfg)
    for batch in batched(track(records, f"tokenize.{corpus}.{split}"), ctx.config.encode_batch):
        encoded = tokenizer.encode_batch([r.text for r in batch])
        for record, ids in zip(batch, encoded, strict=True):
            writer.add(ids)
            lengths.append(len(ids))
            chars += len(record.text)
            trace.sample(f"tokens.{corpus}.{split}", {"id": record.id, "text": record.text[:200], "ids": ids[:64]},
                         Level.TRACE)
    manifest = writer.close()
    return {"docs": manifest["docs"], "tokens": manifest["tokens"], "chars": chars,
            "chars_per_token": round(chars / max(manifest["tokens"], 1), 3), "doc_tokens": _percentiles(lengths)}


def run(ctx: StageContext) -> None:
    trace = tracer()
    tokenizer, tokenizer_key = tokenizer_builder.build(ctx)
    for corpus, cfg in ctx.config.corpora.items():
        if not cfg.tokenize:
            continue
        for split in ctx.layout.split_names(corpus):
            output = ctx.layout.tokens(corpus, split) / "manifest.json"
            key = stamps.fingerprint(tokenizer_key, stamps.read(ctx.layout.split(corpus, split)), cfg.token_roles,
                                     ctx.config.shard_tokens)
            if not ctx.force and stamps.is_fresh(output, key):
                trace.event("stage.skip", stage="tokenize", corpus=corpus, split=split, reason="fresh")
                continue
            with trace.span(f"tokenize.{corpus}.{split}") as info:
                stats = _encode_split(ctx, tokenizer, corpus, split, cfg)
                info.update(stats)
            trace.count(f"tokens.{corpus}.{split}", stats["tokens"])
            stamps.mark(output, key, stats)
