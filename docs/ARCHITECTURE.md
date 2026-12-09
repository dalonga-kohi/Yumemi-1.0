# Architecture

Python 3.12, `uv`, src layout. Every component is built from config through a `Registry` (`src/yumemi/registry.py`): a `ComponentSpec(kind, params)` in YAML maps to a registered factory called with `**params`. Registration happens at import time, so each package's `__init__.py` imports its modules.

## Layout

| Path | Owns |
|---|---|
| `src/yumemi/tracing/` | Run directories, JSONL events, spans, counters, samples, resource monitor |
| `src/yumemi/registry.py` | `Registry`, `ComponentSpec` |
| `src/yumemi/config/` | Pydantic configs, YAML loading, `--set` overrides |
| `src/yumemi/data/records.py` | `Document`, `ChatMessage`, `Role`, `Probe` |
| `src/yumemi/data/context.py` | `SourceContext` (cache dir, seed, offline) |
| `src/yumemi/data/jsonl.py` | gzip-aware JSONL read/write, atomic writes |
| `src/yumemi/data/sources/` | Downloaded corpora and eval sets (`text_sources`, `probe_sources`) |
| `src/yumemi/data/user/` | Synthetic users (`chat_sources`, `probe_sources`) |
| `src/yumemi/data/ingest/` | Real chat-export parsers (`chat_sources`) |
| `src/yumemi/data/processing/` | Cleaning, filtering, dedup steps (`steps`), `apply_steps` |
| `src/yumemi/data/splits/` | Train/val/test splitting (by hash, by session date) |
| `src/yumemi/data/tokenization/` | `char` and `hf` tokenizers (`tokenizers`) |
| `src/yumemi/data/shards/` | `ShardWriter`, `TokenDataset` (memmap token shards) |
| `src/yumemi/data/pipeline/` | Stages: gather → process → split → tokenize → report |
| `src/yumemi/model/` | `GPT`, `GPTConfig`: decoder-only transformer with tied embeddings |
| `src/yumemi/train/` | `TrainConfig`, `train`: streams random windows from token shards, evaluates bits/token, checkpoints and resumes |
| `src/yumemi/cli/` | `yumemi` Typer app |

Registries live in `data/sources/base.py`, `data/processing/base.py`, `data/tokenization/base.py`.

## Tracing

`yumemi.tracing.tracer()` returns the active run tracer, or a no-op tracer outside a run, so library code always calls it. Levels: `OFF < INFO < DEBUG < TRACE`.

- `event(kind, level, **fields)`: one JSONL line in `runs/<id>/events.jsonl`, tagged with the current span path.
- `span(name, level, **fields)`: timed block; records duration and RSS delta; the yielded dict is merged into the end event.
- `count(name, n)`, `gauge(name, value)`: aggregated into `summary.json`.
- `sample(channel, item, level)`: reservoir sample, written to `samples/<channel>.jsonl`.
- `write_json(relative, payload)`: arbitrary report artifact in the run dir.

At DEBUG and above a background thread writes `resources.jsonl` (RSS, CPU). `run.json` captures argv, git commit, packages, GPUs and the resolved config. The tracer is a context variable: worker processes get the no-op tracer, so workers return stats and the parent records them.

## Data on disk

```
data/cache/                     downloads (HF parquet, raw files), reusable across datasets
data/datasets/<name>/
  raw/<corpus>/<source>.jsonl.gz
  processed/<corpus>.jsonl.gz
  splits/<corpus>/<split>.jsonl.gz
  tokens/<corpus>/<split>/shard_00000.bin + .offsets.npy + manifest.json
  tokenizer/
  probes/<name>.jsonl
  report.json
data/checkpoints/<name>/last.pt model, optimizer, RNG state and step; `yumemi train` resumes from it
runs/<run id>/                  events, summary, samples, resources, reports
```

Training (`torch`) is the optional `train` extra: `uv sync --extra train`. On Windows and Linux it comes from the PyTorch CUDA index set in `pyproject.toml`. The CLI imports it only inside `yumemi train`.

Shards: flat token arrays (`uint16` when vocab ≤ 65536, else `uint32`), every document followed by EOS; `.offsets.npy` holds document start indices.

## Rules

- Stream everything. No source may load a full corpus into memory.
- Downloads go to `ctx.cache_dir`, are resumable, and are skipped when present.
- Processing steps must preserve the user's casing, slang, emoji and typos: style is the signal.
- Only `Role.USER` text becomes mimicry training data.
