"""请求级 Trace：记录各阶段耗时/候选数/降级原因，并（若安装了 opentelemetry）同步产生 span。"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from .metrics import DEGRADED_TOTAL, STAGE_SECONDS

try:  # 可选依赖：未安装或未配置 SDK 时为空操作
    from opentelemetry import trace as _otel_trace

    _TRACER = _otel_trace.get_tracer("rag_engine")
except Exception:  # pragma: no cover
    _TRACER = None


@dataclass
class Trace:
    stages_ms: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    degraded: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)
    _t0: float = field(default_factory=time.perf_counter)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        span_cm = _TRACER.start_as_current_span(f"rag.{name}") if _TRACER else None
        if span_cm:
            span_cm.__enter__()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.stages_ms[name] = round(self.stages_ms.get(name, 0.0) + elapsed * 1000, 2)
            STAGE_SECONDS.observe(elapsed, stage=name)
            if span_cm:
                span_cm.__exit__(None, None, None)

    def degrade(self, reason: str) -> None:
        if reason not in self.degraded:
            self.degraded.append(reason)
        DEGRADED_TOTAL.inc(reason=reason)

    def count(self, name: str, n: int) -> None:
        self.counts[name] = n

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_ms": round((time.perf_counter() - self._t0) * 1000, 2),
            "stages_ms": dict(self.stages_ms),
            "counts": dict(self.counts),
            "degraded": list(self.degraded),
            **self.info,
        }
