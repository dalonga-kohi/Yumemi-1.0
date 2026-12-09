import logging
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import orjson

from yumemi.tracing.environment import capture
from yumemi.tracing.levels import Level
from yumemi.tracing.resources import ResourceMonitor, rss_mb
from yumemi.tracing.sampler import ReservoirSampler
from yumemi.tracing.sink import JsonlSink, dumps

logger = logging.getLogger("yumemi")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def new_run_id(name: str) -> str:
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S%f')}-{name}"


class Tracer:
    level = Level.OFF
    dir: Path | None = None

    def enabled(self, level: Level) -> bool:
        return level <= self.level

    def event(self, kind: str, level: Level = Level.INFO, **fields: Any) -> None:
        pass

    def count(self, name: str, n: int = 1) -> None:
        pass

    def gauge(self, name: str, value: float) -> None:
        pass

    def sample(self, channel: str, item: Any, level: Level = Level.DEBUG) -> None:
        pass

    @contextmanager
    def span(self, name: str, level: Level = Level.INFO, **fields: Any) -> Iterator[dict[str, Any]]:
        yield {}

    def artifact(self, relative: str) -> Path | None:
        return None

    def write_json(self, relative: str, payload: Any) -> Path | None:
        return None

    def close(self) -> None:
        pass


class RunTracer(Tracer):
    def __init__(
        self,
        name: str,
        root: Path,
        level: Level = Level.INFO,
        config: dict[str, Any] | None = None,
        sample_capacity: int = 32,
        resource_interval_s: float | None = 5.0,
        seed: int = 0,
    ):
        self.id = new_run_id(name)
        self.name = name
        self.level = level
        self.dir = root / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._events = JsonlSink(self.dir / "events.jsonl")
        self._counters: Counter[str] = Counter()
        self._gauges: dict[str, float] = {}
        self._span_totals: dict[str, list[float]] = defaultdict(list)
        self._sampler = ReservoirSampler(sample_capacity, seed)
        self._started = time.perf_counter()
        self._span_stack: list[str] = []
        self._monitor = None
        self.write_json("run.json", {"id": self.id, "name": name, "started_at": _now(), "level": level.name,
                                     "environment": capture(), "config": config or {}})
        if resource_interval_s and level >= Level.DEBUG:
            resources = JsonlSink(self.dir / "resources.jsonl")
            self._resources = resources
            self._monitor = ResourceMonitor(resources.write, resource_interval_s).start()
        logger.info("run %s -> %s", self.id, self.dir)

    def event(self, kind: str, level: Level = Level.INFO, **fields: Any) -> None:
        if not self.enabled(level):
            return
        record = {"ts": _now(), "kind": kind, "level": level.name, "span": "/".join(self._span_stack), **fields}
        self._events.write(record)
        logger.log(level.to_logging(), "%s %s", kind, _brief(fields))

    def count(self, name: str, n: int = 1) -> None:
        self._counters[name] += n

    def gauge(self, name: str, value: float) -> None:
        self._gauges[name] = value

    def sample(self, channel: str, item: Any, level: Level = Level.DEBUG) -> None:
        if self.enabled(level):
            self._sampler.offer(channel, item)

    @contextmanager
    def span(self, name: str, level: Level = Level.INFO, **fields: Any) -> Iterator[dict[str, Any]]:
        info: dict[str, Any] = {}
        self._span_stack.append(name)
        path = "/".join(self._span_stack)
        start, rss_start = time.perf_counter(), rss_mb()
        self.event("span.start", level, name=path, **fields)
        try:
            yield info
        except BaseException as error:
            info["error"] = repr(error)
            raise
        finally:
            elapsed = time.perf_counter() - start
            self._span_totals[path].append(elapsed)
            self.event("span.end", level, name=path, duration_s=round(elapsed, 4),
                       rss_delta_mb=round(rss_mb() - rss_start, 1), **info)
            self._span_stack.pop()

    def artifact(self, relative: str) -> Path:
        path = self.dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def write_json(self, relative: str, payload: Any) -> Path:
        path = self.artifact(relative)
        path.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY, default=str))
        return path

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "duration_s": round(time.perf_counter() - self._started, 3),
            "counters": dict(sorted(self._counters.items())),
            "gauges": dict(sorted(self._gauges.items())),
            "spans": {k: {"calls": len(v), "total_s": round(sum(v), 4), "max_s": round(max(v), 4)}
                      for k, v in self._span_totals.items()},
            "samples_seen": {c: self._sampler.seen(c) for c in self._sampler.channels()},
        }

    def close(self) -> None:
        if self._monitor:
            self._monitor.stop()
            self._resources.close()
        for channel, items in self._sampler.channels().items():
            sink = JsonlSink(self.artifact(f"samples/{channel}.jsonl"))
            for item in items:
                sink.write(item if isinstance(item, dict) else {"item": item})
            sink.close()
        self.write_json("summary.json", self.summary())
        self._events.close()
        logger.info("run %s closed after %.1fs", self.id, time.perf_counter() - self._started)


def _brief(fields: dict[str, Any], limit: int = 240) -> str:
    text = dumps(fields).decode()
    return text if len(text) <= limit else text[: limit - 3] + "..."
