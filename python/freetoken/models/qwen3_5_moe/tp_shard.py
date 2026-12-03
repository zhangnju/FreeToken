"""Tensor-parallel slicing of the dense Qwen3.5 / 3.6 / 3.8-Flash-Next checkpoint tensors.

Applied per checkpoint part, before the loaders fuse parts into merged buffers, so every
merged buffer comes out as the concatenation of this rank's slices (the layout
``LinearColParallelMerged`` declares). Routed experts are not handled here: the expert
kernels slice their own banks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from freetoken.models.config import VISION_KEY_PREFIXES

_LEAF_RE = re.compile(r"\.(?P<block>self_attn|linear_attn|shared_expert|mlp)\.(?P<leaf>[A-Za-z0-9_]+)(?:\.(?P<kind>[A-Za-z0-9_]+))?$")


@dataclass(frozen=True)
class DenseSharder:
    rank: int
    world: int
    num_kv_heads: int
    head_dim: int
    linear_key_dim: int  # linear_num_key_heads * linear_key_head_dim
    linear_value_dim: int  # linear_num_value_heads * linear_value_head_dim
    linear_value_heads: int

    @classmethod
    def from_hf(cls, hf_config, rank: int, world: int) -> "DenseSharder":
        text = getattr(hf_config, "text_config", None) or hf_config
        return cls(
            rank=rank,
            world=world,
            num_kv_heads=text.num_key_value_heads,
            head_dim=text.head_dim,
            linear_key_dim=text.linear_num_key_heads * text.linear_key_head_dim,
            linear_value_dim=text.linear_num_value_heads * text.linear_value_head_dim,
            linear_value_heads=text.linear_num_value_heads,
        )

    def _rows(self, t: torch.Tensor, segments: list[int] | None = None, rows: int | None = None) -> torch.Tensor:
        """This rank's slice of every row segment (whole tensor = one segment); scale tensors keep their row ratio."""
        rows = rows or t.shape[0]
        segments = segments or [rows]
        ratio = t.shape[0] / rows
        out, start = [], 0
        for seg in segments:
            n = int(seg * ratio)
            if n % self.world:
                raise ValueError(f"TP {self.world}: segment of {n} rows does not split evenly")
            w = n // self.world
            out.append(t[start + self.rank * w:start + (self.rank + 1) * w])
            start += n
        return torch.cat(out).contiguous() if len(out) > 1 else out[0].contiguous()

    def _cols(self, t: torch.Tensor) -> torch.Tensor:
        if t.shape[-1] % self.world:
            raise ValueError(f"TP {self.world}: {t.shape[-1]} columns do not split evenly")
        w = t.shape[-1] // self.world
        return t[..., self.rank * w:(self.rank + 1) * w].contiguous()

    def _kv_rows(self, t: torch.Tensor) -> torch.Tensor:
        if self.num_kv_heads >= self.world:
            return self._rows(t)
        # fewer KV heads than ranks: each rank keeps a full copy of the head its q heads read
        per_head = t.shape[0] // self.num_kv_heads
        head = self.rank * self.num_kv_heads // self.world
        return t[head * per_head:(head + 1) * per_head].contiguous()

    def __call__(self, name: str, t: torch.Tensor) -> torch.Tensor:
        if self.world == 1:
            return t
        if name.startswith(VISION_KEY_PREFIXES):
            raise NotImplementedError("the vision tower is not tensor-parallel sharded; serve TP > 1 with --text-model-only")
        if t.numel() <= 1:
            return t
        if re.search(r"(^|\.)(embed_tokens|lm_head)\.", name):
            # vocab rows; a quantized lm_head's per-row block scales follow its weight
            per = -(-t.shape[0] // self.world)
            return t[self.rank * per:(self.rank + 1) * per].contiguous()
        m = _LEAF_RE.search(name)
        if m is None:
            return t
        block, leaf = m["block"], m["leaf"]
        qkv = [self.linear_key_dim, self.linear_key_dim, self.linear_value_dim]
        if block == "self_attn":
            if leaf == "q_proj":  # per head [q | gate], so whole-head row chunks
                return self._rows(t)
            if leaf in ("k_proj", "v_proj"):
                return self._kv_rows(t)
            if leaf == "o_proj":
                return self._cols(t)
            return t  # q/k norms, the QSA indexer: replicated
        if block == "linear_attn":
            if leaf in ("in_proj_qkv", "conv1d"):
                return self._rows(t, qkv, rows=sum(qkv))
            if leaf == "in_proj_qkvz":
                return self._rows(t, qkv + [self.linear_value_dim], rows=sum(qkv) + self.linear_value_dim)
            if leaf == "in_proj_ba":
                nv = self.linear_value_heads
                return self._rows(t, [nv, nv], rows=2 * nv)
            if leaf in ("in_proj_z", "in_proj_b", "in_proj_a", "A_log", "dt_bias"):
                return self._rows(t)
            if leaf == "out_proj":
                return self._cols(t)
            return t  # gated norm: per head_v_dim, replicated
        if leaf in ("gate_proj", "up_proj"):
            return self._rows(t)
        if leaf == "down_proj":
            return self._cols(t)
        return t


__all__ = ["DenseSharder"]
