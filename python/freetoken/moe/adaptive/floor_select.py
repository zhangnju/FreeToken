"""Closed-loop pick of the hybrid min-fetch floor from measured decode throughput.

The cost model prices one step, so it cannot see that a fetched expert keeps hitting for many later
steps. A floor of fetches per layer fills the cache anyway, and whether that pays depends on the
machine (GPU memory speed, PCIe, CPU), so it is measured: each candidate runs for a trial of decode
steps, in rounds so a drifting machine load hits every candidate alike, and the best median wins."""

from __future__ import annotations

import statistics


class FloorSelector:
    """Feed it every decode step's (tokens, seconds); ``floor`` is the candidate (a floor, or any value) the next steps should use.

    Candidates run for ``trial`` steps each, the first quarter dropped (the cache is still adapting to the switch),
    ``rounds`` times in turn. The first candidate is the default and keeps the job unless another is at least
    ``margin`` faster. After ``hold`` steps of exploiting the search starts again."""

    def __init__(self, arms=(1, 0, 2), trial: int = 192, rounds: int = 2, hold: int = 40000, margin: float = 0.03, log=None) -> None:
        self.arms = list(dict.fromkeys(arms))
        self.trial, self.rounds, self.hold, self.margin = trial, rounds, hold, margin
        self._log = log
        self._start_search()

    def _start_search(self) -> None:
        self._rates: dict[int, list[float]] = {a: [] for a in self.arms}
        self._plan = [a for _ in range(self.rounds) for a in self.arms]
        self._slot = 0
        self._begin_trial()
        self._exploiting = False

    def _begin_trial(self) -> None:
        self._steps = 0
        self._tokens = 0
        self._seconds = 0.0

    @property
    def floor(self) -> int:
        return self._best if self._exploiting else self._plan[self._slot]

    @property
    def exploring(self) -> bool:
        return not self._exploiting

    def record(self, tokens: int, seconds: float) -> None:
        self._steps += 1
        if self._exploiting:
            if self._steps >= self.hold:
                self._start_search()
            return
        if self._steps > self.trial // 4:  # skip the transient after a switch
            self._tokens += tokens
            self._seconds += seconds
        if self._steps < self.trial:
            return
        if self._seconds > 0:
            self._rates[self._plan[self._slot]].append(self._tokens / self._seconds)
        self._slot += 1
        if self._slot < len(self._plan):
            self._begin_trial()
            return
        self._conclude()

    def _conclude(self) -> None:
        med = {a: statistics.median(r) for a, r in self._rates.items() if r}
        best = max(med, key=med.get)
        if best != self.arms[0] and med[best] <= med.get(self.arms[0], 0.0) * (1.0 + self.margin):
            best = self.arms[0]
        self._best = best
        self._exploiting = True
        self._begin_trial()
        if self._log:
            self._log("adaptive MoE floor: " + ", ".join(f"{a}: {v:.1f} tok/s" for a, v in med.items()) + f" -> min-fetch {best}")


class PolicyTuner:
    """Measured choice of the two knobs the cost model cannot price, per batch size: the min-fetch floor, then a scale on
    the solver's fetch fraction (a model that overrates fetching, say because two ranks share the PCIe root, is
    pulled back by measurement, not by hand). The scale is searched with the floor already fixed, so the knobs do not
    confound each other; both searches restart after ``hold`` steps."""

    def __init__(self, floors=(1, 0, 2), scales=(1.0, 0.5, 0.25), hold: int = 40000, log=None, **kw) -> None:
        self._floors, self._scales, self._hold, self._log, self._kw = tuple(floors), tuple(scales), hold, log, kw
        self._restart()

    def _restart(self) -> None:
        self._floor_sel = FloorSelector(arms=self._floors, hold=1 << 62, log=self._log, **self._kw)
        self._scale_sel = None
        self._done_steps = 0

    @property
    def floor(self) -> int:
        return self._floor_sel.floor

    @property
    def scale(self) -> float:
        return self._scale_sel.floor if self._scale_sel is not None else 1.0

    @property
    def exploring(self) -> bool:
        return self._floor_sel.exploring or self._scale_sel is None or self._scale_sel.exploring

    def record(self, tokens: int, seconds: float) -> None:
        if self._scale_sel is None:
            self._floor_sel.record(tokens, seconds)
            if not self._floor_sel.exploring:
                self._scale_sel = FloorSelector(arms=self._scales, hold=1 << 62, margin=self._kw.get("margin", 0.03),
                                                trial=self._kw.get("trial", 192), rounds=self._kw.get("rounds", 2))
            return
        if self._scale_sel.exploring:
            self._scale_sel.record(tokens, seconds)
            if not self._scale_sel.exploring and self._log:
                self._log(f"adaptive MoE fetch scale: {self._scale_sel.floor} (min-fetch {self.floor})")
            return
        self._done_steps += 1
        if self._done_steps >= self._hold:
            self._restart()
