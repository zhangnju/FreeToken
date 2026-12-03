"""Closed-loop choice between streaming and hybrid for a prefill chunk (AdaOffload Sec. 3.4, prefill).

The cost table's prefill points are a prior: they are measured on one layer in isolation, and
on some hosts the real forward is several times slower than they predict (CPU bandwidth under
contention, hot-expert routing). So each chunk-size bucket also keeps the measured forward time
of both ways, runs the profile's pick first, tries the other way once and then
whenever its estimate is stale, and keeps whichever is faster in practice."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from freetoken.moe.adaptive.cost_model import PrefillPlan

EXPLORE_EVERY = 32  # chunks of a bucket between re-trying the arm that is currently slower
EXPLORE_OVERHEAD = 0.1  # re-trying the slower arm may cost at most this share of the bucket's prefill time
EMA = 0.3


def explore_interval(slow: float, fast: float) -> int:
    """Chunks between re-tries of the slower arm: at least EXPLORE_EVERY, and enough that one slow chunk per interval
    adds at most EXPLORE_OVERHEAD to the bucket's time (a hybrid 14x slower than streaming is re-tried every ~130 chunks,
    not every 32 -- on a TP host one such chunk held decode up for over 30 s)."""
    if fast <= 0:
        return EXPLORE_EVERY
    return max(EXPLORE_EVERY, int((slow / fast - 1) / EXPLORE_OVERHEAD + 0.999))


def bucket_of(tokens: int) -> int:
    """The smallest of 8 * 2^(k/4) (rounded) at or above ``tokens``: four buckets per doubling, so a bucket's chunks differ by under 20%."""
    k = 0
    while round(8 * 2 ** (k / 4)) < tokens:
        k += 1
    return round(8 * 2 ** (k / 4))


@dataclass
class _Arm:
    cost: float = 0.0  # EMA of the forward seconds of a chunk the size of the bucket's upper edge
    count: int = 0

    def add(self, seconds: float) -> None:
        self.cost = seconds if self.count == 0 else (1 - EMA) * self.cost + EMA * seconds
        self.count += 1


@dataclass
class _Bucket:
    stream: _Arm = field(default_factory=_Arm)
    hybrid: _Arm = field(default_factory=_Arm)
    since_explore: int = 0
    logged: bool = False


class PrefillSelector:
    def __init__(self, plan: PrefillPlan, max_hybrid_tokens: int, log=None) -> None:
        self.plan = plan
        self._log = log
        self.max_hybrid_tokens = max_hybrid_tokens
        self._buckets: dict[int, _Bucket] = {}
        self._lock = threading.Lock()

    def eligible(self, tokens: int) -> bool:
        """Whether a chunk this big can ever run hybrid (every TP rank can answer this without talking)."""
        return tokens <= self.max_hybrid_tokens and self.plan.point(tokens) is not None

    def choose(self, tokens: int) -> tuple[int | None, int | None]:
        """(bucket, Q16 fetch fraction to run hybrid or None to stream) for a chunk of ``tokens``.

        The bucket is None for chunks too big to ever run hybrid: nothing to learn from timing them."""
        bucket = bucket_of(tokens)
        point = self.plan.point(tokens)
        if tokens > self.max_hybrid_tokens or point is None:
            return None, None
        hybrid_q16 = point.best_hybrid()
        prior_hybrid = point.best()[0] is not None
        with self._lock:
            st = self._buckets.setdefault(bucket, _Bucket())
            st.since_explore += 1
            # Streaming moves the whole layer whatever the chunk, hybrid's CPU share grows with its tokens: once hybrid
            # has lost at a smaller chunk it loses here too, so this bucket starts (and probes) as if the profile said stream.
            lost_ratio = self._hybrid_lost_below(bucket)
            if prior_hybrid and lost_ratio:
                prior_hybrid = False
            if st.hybrid.count and st.stream.count:
                hybrid = st.hybrid.cost < st.stream.cost
                slow, fast = (st.stream.cost, st.hybrid.cost) if hybrid else (st.hybrid.cost, st.stream.cost)
                if st.since_explore >= explore_interval(slow, fast):
                    hybrid, st.since_explore = not hybrid, 0  # re-measure the arm we are not using
            elif st.hybrid.count or st.stream.count:
                if prior_hybrid:
                    hybrid = not st.hybrid.count  # one measured arm: measure the other once
                else:
                    # the profile says stream (or a smaller chunk proved it): probe hybrid rarely, and the more rarely
                    # the more it lost below
                    probe = max(2 * EXPLORE_EVERY, explore_interval(lost_ratio, 1.0) if lost_ratio else 0)
                    hybrid = st.since_explore >= probe
                    if hybrid:
                        st.since_explore = 0
            else:
                hybrid = prior_hybrid
        return bucket, hybrid_q16 if hybrid else None

    def _hybrid_lost_below(self, bucket: int) -> float:
        """The largest hybrid / stream cost ratio among smaller buckets where streaming won (0 if none; caller holds the lock)."""
        return max((s.hybrid.cost / s.stream.cost for b, s in self._buckets.items()
                    if b < bucket and s.hybrid.count and s.stream.count and s.stream.cost > 0 and s.hybrid.cost >= s.stream.cost),
                   default=0.0)

    def record(self, bucket: int, hybrid: bool, tokens: int, seconds: float) -> None:
        with self._lock:
            st = self._buckets.setdefault(bucket, _Bucket())
            # streaming costs the same for any chunk; hybrid grows with the tokens, so scale it to the bucket's edge
            (st.hybrid if hybrid else st.stream).add(seconds * bucket / max(tokens, 1) if hybrid else seconds)
            if self._log and st.hybrid.count and st.stream.count and not st.logged:
                st.logged = True
                self._log(
                    f"adaptive MoE policy: prefill chunks of ~{bucket} tokens: stream {st.stream.cost * 1e3:.0f} ms, hybrid "
                    f"{st.hybrid.cost * 1e3:.0f} ms -> {'hybrid' if st.hybrid.cost < st.stream.cost else 'stream'}"
                )

    def snapshot(self) -> dict[int, dict]:
        with self._lock:
            return {
                b: {"stream_ms": s.stream.cost * 1e3, "hybrid_ms": s.hybrid.cost * 1e3, "stream_n": s.stream.count, "hybrid_n": s.hybrid.count}
                for b, s in sorted(self._buckets.items())
            }
