<img src="assets/icon.svg" width="64" height="64" alt="">

# Yumemi 1.0

Yumemi (夢見, "dreaming") is a small chat model that keeps learning from one user: it remembers what they say right away and slowly changes its weights to talk more like them. See [docs/SPEC.md](docs/SPEC.md) for the design and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the code layout.

Current stage: data. The pipeline gathers, cleans, splits and tokenizes everything the first training runs need.

## Setup

```powershell
uv sync
uv run pytest
```

## Build a dataset

```powershell
uv run yumemi data kinds                              # every registered source, step, splitter, tokenizer
uv run yumemi data build configs/data/smoke.yaml      # offline, seconds, full TRACE output
uv run yumemi data build configs/data/lab.yaml        # tiny lab: Tiny Shakespeare + synthetic users, char tokenizer
uv run yumemi data build configs/data/base.yaml       # 0.5B stage: FineWeb-Edu + SmolTalk + users, Qwen tokenizer
uv run yumemi data inspect lab                        # token counts and decoded samples
```

| Config | Purpose |
|---|---|
| `smoke.yaml` | Pipeline check without network |
| `lab.yaml` | From-scratch tiny lab (SPEC experiment) |
| `base.yaml` | Replay corpora and eval probes for the pretrained base; budgets set by `max_chars` |
| `me.example.yaml` | Template for your own chat exports (WhatsApp, Messenger, Telegram, Discord) |

Useful options:

- `--stages gather,process` runs part of the pipeline. Stages are cached by fingerprint; `--force` rebuilds.
- `--set corpora.web.sources.0.params.max_chars=20000000` overrides any config value.
- `--trace debug|trace` raises detail: resource sampling, dropped and modified records, token samples.
- `--offline` uses only cached downloads.

## Tracing

Every command writes `runs/<timestamp>-<name>/`: `run.json` (argv, git commit, packages, GPU, resolved config), `events.jsonl` (spans, progress, decisions), `summary.json` (counters, timings), `samples/` (reservoir samples per channel), `resources.jsonl` and `report.json`.

```powershell
uv run yumemi runs list
uv run yumemi runs show latest
uv run yumemi runs events latest --kind span.end
```

## Privacy

`data/` and `runs/` are git-ignored. Real chat exports and anything trained on them stay on this machine.
