"""检索评测指标（二元相关性）。"""
from __future__ import annotations

import math
from typing import Sequence


def recall_at_k(hits: Sequence[bool], total_relevant: int, k: int) -> float:
    """hits[i] 表示第 i 个结果是否命中某个相关文档（已去重）。"""
    if total_relevant <= 0:
        return 0.0
    return min(sum(hits[:k]), total_relevant) / total_relevant


def precision_at_k(hits: Sequence[bool], k: int) -> float:
    top = hits[:k]
    return sum(top) / len(top) if top else 0.0


def mrr_at_k(hits: Sequence[bool], k: int) -> float:
    for i, h in enumerate(hits[:k], start=1):
        if h:
            return 1.0 / i
    return 0.0


def ndcg_at_k(hits: Sequence[bool], total_relevant: int, k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, h in enumerate(hits[:k], start=1) if h)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(total_relevant, k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100 * len(s))) - 1))
    return s[idx]
