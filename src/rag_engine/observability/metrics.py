"""极简 Prometheus 指标（Counter / Gauge / Histogram），无第三方依赖，输出 text exposition 格式。"""
from __future__ import annotations

import threading
from typing import Iterable

DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


def _esc(v: str) -> str:
    return str(v).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(names: tuple[str, ...], values: tuple[str, ...], extra: str = "") -> str:
    parts = [f'{n}="{_esc(v)}"' for n, v in zip(names, values)]
    if extra:
        parts.append(extra)
    return "{" + ",".join(parts) + "}" if parts else ""


class _Metric:
    kind = ""

    def __init__(self, name: str, doc: str, labelnames: Iterable[str] = ()):
        self.name = name
        self.doc = doc
        self.labelnames = tuple(labelnames)
        self._lock = threading.Lock()

    def _key(self, labels: dict[str, object]) -> tuple[str, ...]:
        if set(labels) != set(self.labelnames):
            raise ValueError(f"{self.name}: 需要标签 {self.labelnames}，得到 {tuple(labels)}")
        return tuple(str(labels[n]) for n in self.labelnames)

    def header(self) -> list[str]:
        return [f"# HELP {self.name} {self.doc}", f"# TYPE {self.name} {self.kind}"]


class Counter(_Metric):
    kind = "counter"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._v: dict[tuple[str, ...], float] = {}

    def inc(self, amount: float = 1.0, **labels) -> None:
        k = self._key(labels)
        with self._lock:
            self._v[k] = self._v.get(k, 0.0) + amount

    def get(self, **labels) -> float:
        return self._v.get(self._key(labels), 0.0)

    def render(self) -> list[str]:
        out = self.header()
        with self._lock:
            for k, v in sorted(self._v.items()):
                out.append(f"{self.name}{_labels(self.labelnames, k)} {v}")
        return out


class Gauge(_Metric):
    kind = "gauge"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._v: dict[tuple[str, ...], float] = {}

    def set(self, value: float, **labels) -> None:
        with self._lock:
            self._v[self._key(labels)] = float(value)

    def inc(self, amount: float = 1.0, **labels) -> None:
        k = self._key(labels)
        with self._lock:
            self._v[k] = self._v.get(k, 0.0) + amount

    def dec(self, amount: float = 1.0, **labels) -> None:
        self.inc(-amount, **labels)

    def render(self) -> list[str]:
        out = self.header()
        with self._lock:
            for k, v in sorted(self._v.items()):
                out.append(f"{self.name}{_labels(self.labelnames, k)} {v}")
        return out


class Histogram(_Metric):
    kind = "histogram"

    def __init__(self, name, doc, labelnames=(), buckets=DEFAULT_BUCKETS):
        super().__init__(name, doc, labelnames)
        self.buckets = tuple(sorted(buckets))
        self._counts: dict[tuple[str, ...], list[int]] = {}
        self._sum: dict[tuple[str, ...], float] = {}

    def observe(self, value: float, **labels) -> None:
        k = self._key(labels)
        with self._lock:
            counts = self._counts.setdefault(k, [0] * len(self.buckets))
            for i, b in enumerate(self.buckets):
                if value <= b:
                    counts[i] += 1
            self._sum[k] = self._sum.get(k, 0.0) + value
            self._total = getattr(self, "_total", {})
            self._total[k] = self._total.get(k, 0) + 1

    def render(self) -> list[str]:
        out = self.header()
        with self._lock:
            totals = getattr(self, "_total", {})
            for k in sorted(self._counts):
                for b, c in zip(self.buckets, self._counts[k]):
                    out.append(f"{self.name}_bucket{_labels(self.labelnames, k, f'le=\"{b}\"')} {c}")
                out.append(f"{self.name}_bucket{_labels(self.labelnames, k, 'le=\"+Inf\"')} {totals.get(k, 0)}")
                out.append(f"{self.name}_sum{_labels(self.labelnames, k)} {self._sum.get(k, 0.0)}")
                out.append(f"{self.name}_count{_labels(self.labelnames, k)} {totals.get(k, 0)}")
        return out


class Registry:
    def __init__(self) -> None:
        self._metrics: dict[str, _Metric] = {}
        self._lock = threading.Lock()

    def _get(self, cls, name, doc, labelnames, **kw):
        with self._lock:
            m = self._metrics.get(name)
            if m is None:
                m = cls(name, doc, labelnames, **kw)
                self._metrics[name] = m
            elif not isinstance(m, cls):
                raise ValueError(f"指标 {name} 已以其他类型注册")
            return m

    def counter(self, name, doc, labelnames=()) -> Counter:
        return self._get(Counter, name, doc, labelnames)

    def gauge(self, name, doc, labelnames=()) -> Gauge:
        return self._get(Gauge, name, doc, labelnames)

    def histogram(self, name, doc, labelnames=(), buckets=DEFAULT_BUCKETS) -> Histogram:
        return self._get(Histogram, name, doc, labelnames, buckets=buckets)

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            metrics = list(self._metrics.values())
        for m in sorted(metrics, key=lambda x: x.name):
            lines.extend(m.render())
        return "\n".join(lines) + "\n"


REGISTRY = Registry()

STAGE_SECONDS = REGISTRY.histogram("rag_stage_duration_seconds", "各检索阶段耗时", ["stage"])
REQUESTS_TOTAL = REGISTRY.counter("rag_http_requests_total", "HTTP 请求数", ["method", "route", "status"])
REQUEST_SECONDS = REGISTRY.histogram("rag_http_request_duration_seconds", "HTTP 请求耗时", ["method", "route"])
DEGRADED_TOTAL = REGISTRY.counter("rag_degraded_total", "降级次数", ["reason"])
CACHE_TOTAL = REGISTRY.counter("rag_cache_total", "检索缓存命中情况", ["result"])
RESULTS_COUNT = REGISTRY.histogram("rag_result_items", "返回的上下文条数", [], buckets=(0, 1, 2, 3, 5, 8, 13, 21, 34))
INFLIGHT = REGISTRY.gauge("rag_retrieval_inflight", "进行中的检索请求数")
INGEST_TOTAL = REGISTRY.counter("rag_ingest_total", "入库任务结果", ["result"])
