from __future__ import annotations

import os
from dataclasses import dataclass

import torch

Q_ONE = 1 << 16
FLOOR_SHIFT = 20  # the policy table packs a row's fetch fraction (low bits) and its min-fetch floor (high bits)


def pack_policy(q16: int, floor: int) -> int:
    return int(q16) | (int(floor) << FLOOR_SHIFT)

# Which misses a capped hybrid step fetches first: "recency" (default), "load" or "lowest_id". The
# solver replays the kernel's order, so both read it from here.
HYBRID_FETCH = os.getenv("FREETOKEN_HYBRID_FETCH", "recency").strip().lower()
HYBRID_FETCH_BY_LOAD = HYBRID_FETCH == "load"

# Weight of the later CPU time a fetched expert is expected to save, in steps (0 = the paper's one-step cost).
ADAPTIVE_REUSE = float(os.getenv("FREETOKEN_ADAPTIVE_REUSE", "0"))


@dataclass
class AdaptiveBuffers:
    """Device state the hybrid ensure kernel shares with the adaptive policy.

    ``policy_q16[bs]`` packs (``pack_policy``) the fetch fraction (Q16) and the min-fetch floor for a decode step of padded batch size
    ``bs``; the host rewrites it between graph replays. ``instr_idx`` holds the ring slot the
    next forward records its routing into (-1 = not sampled); ``instr_load`` / ``instr_rec``
    are that ring: per (layer, expert) route load and, for missing experts, the recency
    the kernel ranks fetches by (-2 = not missing)."""

    policy_q16: torch.Tensor
    instr_idx: torch.Tensor
    instr_load: torch.Tensor
    instr_rec: torch.Tensor

    @property
    def ring(self) -> int:
        return self.instr_load.shape[0]

    @classmethod
    def create(cls, device: torch.device, num_layers: int, num_experts: int, max_bs: int, ring: int, q16: int, floor: int = 0):
        return cls(
            policy_q16=torch.full((max_bs + 1,), pack_policy(q16, floor), dtype=torch.int32, device=device),
            instr_idx=torch.full((1,), -1, dtype=torch.int32, device=device),
            instr_load=torch.zeros((ring, num_layers, num_experts), dtype=torch.int32, device=device),
            instr_rec=torch.full((ring, num_layers, num_experts), -2, dtype=torch.int64, device=device),
        )
