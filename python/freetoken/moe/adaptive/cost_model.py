"""Offline cost tables for the adaptive hybrid MoE backend (AdaOffload Sec. 3.3).

A decode layer splits its routes between the GPU (cache hits + F freshly fetched experts) and
the CPU (the remaining misses). With L the route load and U the distinct experts of a side:

    T_layer = max(T_cpu(Lc, Uc), T_gpu(Lg, Ug) + T_fetch(F | Lc))

Each term is measured by the profiler with the other workers running, so contention for host
memory is in the numbers, and stored as a few anchor points. For a fixed U the time is linear
in L, so a few L anchors per U are fitted and U is interpolated.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

COST_TABLE_VERSION = 2


class LinearInL:
    """T(L, U) from (L, U, T) anchors: a per-U least-squares line, interpolated across U."""

    def __init__(self, points: list[tuple[int, int, float]], max_u: int) -> None:
        by_u: dict[int, list[tuple[int, float]]] = {}
        for l, u, t in points:
            by_u.setdefault(int(u), []).append((int(l), float(t)))
        if not by_u:
            raise ValueError("no anchor points")
        us = sorted(by_u)
        slope, icpt = [], []
        for u in us:
            ls, ts = zip(*by_u[u])
            if len(set(ls)) >= 2:
                b, a = np.polyfit(np.array(ls, float), np.array(ts, float), 1)
            else:
                b, a = ts[0] / max(ls[0], 1), 0.0
            slope.append(b)
            icpt.append(a)
        grid = np.arange(max_u + 1)
        self.slope = np.interp(grid, us, slope)
        self.icpt = np.interp(grid, us, icpt)
        self.max_u = max_u

    def __call__(self, load: np.ndarray, uniq: np.ndarray) -> np.ndarray:
        u = np.clip(uniq, 0, self.max_u)
        return np.maximum(self.icpt[u] + self.slope[u] * load, 0.0)


class FetchModel:
    """T_fetch(F | Lc): per CPU-load level a piecewise-linear curve in F, linear across levels."""

    def __init__(self, points: list[tuple[int, int, float]], max_f: int) -> None:
        by_l: dict[int, list[tuple[int, float]]] = {}
        for lc, f, t in points:
            by_l.setdefault(int(lc), []).append((int(f), float(t)))
        if not by_l:
            raise ValueError("no anchor points")
        self.levels = np.array(sorted(by_l), dtype=np.float64)
        grid = np.arange(max_f + 1)
        curves = []
        for lc in self.levels:
            fs, ts = zip(*sorted(by_l[int(lc)]))
            fs, ts = [0, *fs], [0.0, *ts]
            curve = np.interp(grid, fs, ts)
            if len(fs) >= 2 and fs[-1] < max_f:
                tail = (ts[-1] - ts[-2]) / max(fs[-1] - fs[-2], 1)
                curve[grid > fs[-1]] = ts[-1] + tail * (grid[grid > fs[-1]] - fs[-1])
            curves.append(curve)
        self.curves = np.stack(curves)
        self.max_f = max_f

    def __call__(self, fetched: np.ndarray, cpu_load: np.ndarray) -> np.ndarray:
        f = np.clip(fetched, 0, self.max_f)
        if len(self.levels) == 1:
            return self.curves[0][f]
        hi = np.clip(np.searchsorted(self.levels, cpu_load), 1, len(self.levels) - 1)
        lo = hi - 1
        span = self.levels[hi] - self.levels[lo]
        w = np.clip((cpu_load - self.levels[lo]) / span, 0.0, 1.0)
        return self.curves[lo, f] * (1 - w) + self.curves[hi, f] * w


@dataclass
class BatchCosts:
    cpu_idle: LinearInL
    cpu_busy: LinearInL
    gpu: LinearInL
    fetch: FetchModel

    def cpu_per_route(self) -> float:
        """Seconds one more route costs the CPU (mean slope of the profile over its unique-expert counts)."""
        return float(np.mean(self.cpu_idle.slope[1:])) if len(self.cpu_idle.slope) > 1 else float(self.cpu_idle.slope[0])

    def layer_time(self, lc, uc, lg, ug, fetched) -> np.ndarray:
        """Per-layer seconds for arrays of (Lc, Uc, Lg, Ug, F); a side with no routes costs 0.

        The CPU slows down only while a transfer is running, and the profile's busy time is
        measured under back-to-back fetching, so it is blended in by the share of the CPU window
        the fetch occupies."""
        t_fetch = np.where(fetched > 0, self.fetch(fetched, lc), 0.0)
        t_idle = self.cpu_idle(lc, uc)
        duty = np.minimum(1.0, t_fetch / np.maximum(t_idle, 1e-9))
        t_cpu = t_idle + np.maximum(self.cpu_busy(lc, uc) - t_idle, 0.0) * duty
        t_cpu = np.where(lc > 0, t_cpu, 0.0)
        t_gpu = np.where(lg > 0, self.gpu(lg, ug), 0.0) + t_fetch
        return np.maximum(t_cpu, t_gpu)


@dataclass
class PrefillPoint:
    """Measured per-layer seconds of one prefill chunk size: streaming the whole layer vs hybrid at each fetch fraction."""

    tokens: int
    stream: float
    hybrid: dict[int, float]  # Q16 fetch fraction -> seconds

    def best_hybrid(self) -> int:
        """The fastest profiled hybrid fraction, whether or not streaming beats it."""
        return min(self.hybrid.items(), key=lambda kv: kv[1])[0]

    def best(self) -> tuple[int | None, float]:
        """(q16 of the fastest hybrid fraction, its seconds); q16 is None when streaming is faster."""
        q16, t = min(self.hybrid.items(), key=lambda kv: kv[1])
        return (q16, t) if t < self.stream else (None, self.stream)


class PrefillPlan:
    """Which way to run a prefill chunk of a given token count, from the profiled points."""

    def __init__(self, points: list[PrefillPoint]) -> None:
        self.points = sorted(points, key=lambda p: p.tokens)

    def choose(self, tokens: int) -> int | None:
        """The Q16 fetch fraction to run ``tokens`` as hybrid, or None to stream whole layers.

        Uses the first profiled size at or above ``tokens`` (the CPU side only gets slower with
        more tokens, so the next size up is the safe estimate); beyond the largest size it streams."""
        for p in self.points:
            if p.tokens >= tokens:
                return p.best()[0]
        return None

    def point(self, tokens: int) -> PrefillPoint | None:
        """The first profiled size at or above ``tokens``, None beyond the largest."""
        return next((p for p in self.points if p.tokens >= tokens), None)

    def crossover(self) -> int | None:
        """The largest profiled size that still runs hybrid, None if none does."""
        hybrid = [p.tokens for p in self.points if p.best()[0] is not None]
        return max(hybrid) if hybrid else None


@dataclass
class CostTable:
    top_k: int
    num_experts: int
    meta: dict = field(default_factory=dict)
    # anchors per decode batch size: {"cpu_idle": [(L, U, t)], "cpu_busy": ..., "gpu": ..., "fetch": [(Lc, F, t)]}
    anchors: dict[int, dict[str, list]] = field(default_factory=dict)
    prefill: PrefillPlan | None = None

    def __post_init__(self) -> None:
        self._built: dict[int, BatchCosts] = {}

    def batch_sizes(self) -> list[int]:
        return sorted(self.anchors)

    def costs(self, bs: int) -> BatchCosts:
        """Costs for the nearest profiled batch size at or above ``bs`` (else the largest)."""
        sizes = self.batch_sizes()
        key = next((b for b in sizes if b >= bs), sizes[-1])
        if key not in self._built:
            a = self.anchors[key]
            max_u = min(self.num_experts, key * self.top_k)
            self._built[key] = BatchCosts(
                cpu_idle=LinearInL(a["cpu_idle"], max_u),
                cpu_busy=LinearInL(a["cpu_busy"], max_u),
                gpu=LinearInL(a["gpu"], max_u),
                fetch=FetchModel(a["fetch"], max_u),
            )
        return self._built[key]

    def to_json(self) -> dict:
        return {
            "version": COST_TABLE_VERSION,
            "top_k": self.top_k,
            "num_experts": self.num_experts,
            "meta": self.meta,
            "anchors": {str(b): a for b, a in self.anchors.items()},
            "prefill": None
            if self.prefill is None
            else [{"tokens": p.tokens, "stream": p.stream, "hybrid": {str(q): t for q, t in p.hybrid.items()}} for p in self.prefill.points],
        }

    @classmethod
    def from_json(cls, obj: dict) -> CostTable:
        if obj.get("version") != COST_TABLE_VERSION:
            raise ValueError(f"cost table version {obj.get('version')} != {COST_TABLE_VERSION}")
        anchors = {int(b): {k: [tuple(p) for p in v] for k, v in a.items()} for b, a in obj["anchors"].items()}
        prefill = obj.get("prefill")
        plan = None if prefill is None else PrefillPlan(
            [PrefillPoint(p["tokens"], p["stream"], {int(q): t for q, t in p["hybrid"].items()}) for p in prefill]
        )
        return cls(obj["top_k"], obj["num_experts"], obj.get("meta", {}), anchors, plan)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(self.to_json(), f)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> CostTable | None:
        try:
            with open(path) as f:
                return cls.from_json(json.load(f))
        except (OSError, ValueError, KeyError):
            return None
