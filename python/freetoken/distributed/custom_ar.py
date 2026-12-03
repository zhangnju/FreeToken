"""One-shot all-reduce for the tiny tensor-parallel messages of a decode step (peer-to-peer writes over PCIe, no ring).

A TP4 DeepSeek-V4 decode step runs 86 all_reduces of ``[B, 4096]`` bf16 (8 KB at ``B = 1``). RCCL's ring/tree protocol costs ~43 us per call at
that size and every rank waits for the slowest one on top. Here each rank writes its input straight into a slot of every peer's inbox (device
memory shared through IPC handles, peer access enabled), publishes a flag, waits for the peers' flags and sums the slots in rank order -- so
every rank adds in the same order and ends with bit-identical results. A device-resident epoch counter (advanced by the kernel itself) makes the
call replayable inside a CUDA graph; two alternating inbox buffers make the next call's writes safe against a slow peer still reading.

Only enabled with ``FREETOKEN_CUSTOM_AR=1``, only for bf16/fp16/fp32 tensors of at most ``MAX_BYTES``; everything else (prefill, other dtypes,
any init failure) stays on the regular communicator.
"""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

MAX_BYTES = 16 * 1024
_MAX_SPIN = 1 << 22  # poll iterations before a missing peer is declared (error counter) instead of hanging the device forever


@triton.jit
def _one_shot_all_reduce_kernel(
    x_ptr, out_ptr, inbox_ptrs, flag_ptrs, epoch_ptr, err_ptr, N,
    RANK: tl.constexpr, WORLD: tl.constexpr, MAXELEMS: tl.constexpr, BLOCK: tl.constexpr, MAXSPIN: tl.constexpr, ET: tl.constexpr,
):
    e = tl.load(epoch_ptr) + 1
    buf = e % 2
    offs = tl.arange(0, BLOCK)
    # 1. my data into slot RANK of every rank's inbox (mine included)
    for chunk in range(0, N, BLOCK):
        m = chunk + offs < N
        v = tl.load(x_ptr + chunk + offs, mask=m)
        for j in tl.static_range(WORLD):
            inbox = tl.load(inbox_ptrs + j).to(tl.pointer_type(ET))
            tl.store(inbox + (buf * WORLD + RANK) * MAXELEMS + chunk + offs, v, mask=m)
    tl.debug_barrier()
    # 2. publish: the flag store releases the data stores above
    for j in tl.static_range(WORLD):
        flags = tl.load(flag_ptrs + j).to(tl.pointer_type(tl.int32))
        tl.atomic_xchg(flags + buf * WORLD + RANK, e, sem="release", scope="sys")
    # 3. wait for every peer's data
    my_flags = tl.load(flag_ptrs + RANK).to(tl.pointer_type(tl.int32))
    for j in tl.static_range(WORLD):
        spin = 0
        seen = tl.atomic_add(my_flags + buf * WORLD + j, 0, sem="acquire", scope="sys")
        while (seen < e) & (spin < MAXSPIN):
            seen = tl.atomic_add(my_flags + buf * WORLD + j, 0, sem="acquire", scope="sys")
            spin += 1
        if spin >= MAXSPIN:
            tl.atomic_add(err_ptr, 1)
    # 4. sum in rank order (identical on every rank)
    my_inbox = tl.load(inbox_ptrs + RANK).to(tl.pointer_type(ET))
    for chunk in range(0, N, BLOCK):
        m = chunk + offs < N
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for j in tl.static_range(WORLD):
            acc += tl.load(my_inbox + (buf * WORLD + j) * MAXELEMS + chunk + offs, mask=m, other=0.0, cache_modifier=".cv").to(tl.float32)
        tl.store(out_ptr + chunk + offs, acc.to(ET), mask=m)
    tl.store(epoch_ptr, e)


_ET = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}  # 2-byte elements only: the inbox slots are sized for them


class CustomAllReduce:
    def __init__(self, rank: int, world: int, cpu_group, device: torch.device | None = None) -> None:
        self.rank, self.world = rank, world
        self.device = torch.device("cuda", torch.cuda.current_device()) if device is None else device
        max_elems = MAX_BYTES // 2
        self.max_elems = max_elems
        # inbox: [2 buffers, world senders, max_elems] 2-byte elements; flags: [2, world] int32; epoch/err scalars
        self.inbox = torch.zeros(2 * world * max_elems, dtype=torch.bfloat16, device=self.device)
        self.flags = torch.zeros(2 * world, dtype=torch.int32, device=self.device)
        self.epoch = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.err = torch.zeros(1, dtype=torch.int32, device=self.device)
        mine = (self.inbox.untyped_storage()._share_cuda_(), self.flags.untyped_storage()._share_cuda_(), self.device.index)
        gathered = [None] * world
        torch.distributed.all_gather_object(gathered, mine, group=cpu_group)
        self._keep = []
        inbox_ptrs, flag_ptrs = [], []
        for r, (ib, fl, dev_idx) in enumerate(gathered):
            if r == rank:
                inbox_ptrs.append(self.inbox.data_ptr())
                flag_ptrs.append(self.flags.data_ptr())
                continue
            ib_t = self._open(ib, dev_idx, torch.bfloat16)
            fl_t = self._open(fl, dev_idx, torch.int32)
            self._keep += [ib_t, fl_t]
            inbox_ptrs.append(ib_t.data_ptr())
            flag_ptrs.append(fl_t.data_ptr())
        self.inbox_ptrs = torch.tensor(inbox_ptrs, dtype=torch.int64, device=self.device)
        self.flag_ptrs = torch.tensor(flag_ptrs, dtype=torch.int64, device=self.device)
        torch.cuda.synchronize(self.device)
        torch.distributed.barrier(group=cpu_group)  # nobody launches before every rank's buffers are mapped and zeroed

    @staticmethod
    def _open(shared, dev_idx, dtype):
        storage = torch.UntypedStorage._new_shared_cuda(*shared)
        t = torch.empty(0, dtype=dtype, device=torch.device("cuda", dev_idx))
        t.set_(storage, 0, (storage.nbytes() // torch.empty(0, dtype=dtype).element_size(),))
        return t

    def eligible(self, x: torch.Tensor) -> bool:
        return x.dtype in _ET and x.is_cuda and x.is_contiguous() and x.numel() * 2 <= MAX_BYTES

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        """In place, like the NCCL communicator."""
        n = x.numel()
        _one_shot_all_reduce_kernel[(1,)](
            x, x, self.inbox_ptrs, self.flag_ptrs, self.epoch, self.err, n,
            RANK=self.rank, WORLD=self.world, MAXELEMS=self.max_elems, BLOCK=1024, MAXSPIN=_MAX_SPIN, ET=_ET[x.dtype], num_warps=4,
        )
        return x

    def errors(self) -> int:
        return int(self.err.item())


def maybe_create(rank: int, world: int, cpu_group):
    """A :class:`CustomAllReduce`, or None when disabled / unsupported (the regular communicator then serves every call)."""
    if os.environ.get("FREETOKEN_CUSTOM_AR", "0") != "1" or world < 2:
        return None
    try:
        return CustomAllReduce(rank, world, cpu_group)
    except Exception as exc:  # noqa: BLE001 -- never let an optional fast path take the server down
        logger.warning("custom all-reduce disabled: %s", exc)
        return None


__all__ = ["CustomAllReduce", "maybe_create", "MAX_BYTES"]
