import hashlib
from collections.abc import Iterator

from yumemi.data.pipeline import stamps
from yumemi.data.pipeline.codec import read_records
from yumemi.data.pipeline.context import StageContext
from yumemi.data.tokenization import CharTokenizer, Tokenizer, tokenizers
from yumemi.tracing import tracer


def _needs_fit(ctx: StageContext) -> bool:
    spec = ctx.config.tokenizer.spec
    return spec.kind == "char" and "path" not in spec.params and "alphabet" not in spec.params


def _fit_texts(ctx: StageContext) -> Iterator[str]:
    for corpus in ctx.config.tokenizer.fit_corpora or list(ctx.config.corpora):
        kind = ctx.config.corpora[corpus].kind
        for split in ctx.layout.split_names(corpus):
            for record in read_records(ctx.layout.split(corpus, split), kind):
                yield record.text


def _fit_char(ctx: StageContext) -> CharTokenizer:
    output = ctx.layout.tokenizer / "char_vocab.json"
    inputs = [
        stamps.read(ctx.layout.split_index(corpus))
        for corpus in ctx.config.tokenizer.fit_corpora or ctx.config.corpora
    ]
    key = stamps.fingerprint(inputs)
    if not ctx.force and stamps.is_fresh(output, key):
        return CharTokenizer.load(ctx.layout.tokenizer)
    with tracer().span("tokenizer.fit_char") as info:
        tokenizer = CharTokenizer.fit(_fit_texts(ctx))
        info.update(vocab_size=tokenizer.vocab_size)
    tokenizer.save(ctx.layout.tokenizer)
    stamps.mark(output, key)
    return tokenizer


def build(ctx: StageContext) -> tuple[Tokenizer, str]:
    if _needs_fit(ctx):
        tokenizer = _fit_char(ctx)
    else:
        tokenizer = tokenizers.build(ctx.config.tokenizer.spec)
        tokenizer.save(ctx.layout.tokenizer)
        if isinstance(tokenizer, CharTokenizer):
            stamps.mark(ctx.layout.tokenizer / "char_vocab.json", stamps.fingerprint(ctx.config.tokenizer.spec))
    digest = hashlib.sha256()
    for path in sorted(ctx.layout.tokenizer.iterdir()):
        if not path.name.endswith(".stamp.json"):
            digest.update(path.read_bytes())
    tracer().event("tokenizer.ready", name=tokenizer.name, vocab_size=tokenizer.vocab_size, eos_id=tokenizer.eos_id)
    return tokenizer, digest.hexdigest()[:16]
