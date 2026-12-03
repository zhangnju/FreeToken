from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, Literal

from freetoken.env import ENV

from .utils import load_aot

if TYPE_CHECKING:
    from abc import abstractmethod

    import torch
    from tvm_ffi import Module

    class PyNCCLCommunicator:
        @abstractmethod
        def all_reduce(self, input: torch.Tensor, op: Literal["sum"]) -> None: ...
        @abstractmethod
        def all_gather(self, output: torch.Tensor, input: torch.Tensor) -> None: ...
        @abstractmethod
        def get_buffer(self) -> int: ...

else:
    PyNCCLCommunicator = Any


def _rccl_flags() -> tuple[list[str], list[str]]:
    """Include and link flags for the RCCL that torch itself loads (``librccl.so.1``)."""
    import importlib.util
    import pathlib

    roots = []
    for pkg in ("_rocm_sdk_devel", "_rocm_sdk_core"):
        spec = importlib.util.find_spec(pkg)
        if spec and spec.submodule_search_locations:
            roots.append(pathlib.Path(next(iter(spec.submodule_search_locations))))
    roots.append(pathlib.Path("/opt/rocm"))
    for root in roots:
        lib = root / "lib"
        if (root / "include" / "rccl" / "rccl.h").exists() and any(lib.glob("librccl.so*")):
            # Python SDK images may only ship the versioned soname.
            link = ["-l:librccl.so.1"] if not (lib / "librccl.so").exists() else ["-lrccl"]
            return [str(root / "include")], [f"-L{lib}", f"-Wl,-rpath,{lib}", *link]
    raise RuntimeError("Unable to locate RCCL (rccl/rccl.h and librccl.so) for PyNCCL on ROCm")


@functools.cache
def _load_nccl_module() -> Module:
    from .utils import _is_rocm

    if _is_rocm():
        include, ldflags = _rccl_flags()
        return load_aot(
            "pynccl", cuda_files=["pynccl.cu"], extra_ldflags=ldflags, extra_include_paths=include
        )
    return load_aot("pynccl", cuda_files=["pynccl.cu"], extra_ldflags=["-lnccl"])


@functools.cache
def _get_pynccl_wrapper_cls():
    import tvm_ffi

    @tvm_ffi.register_object("freetoken.NCCLWrapper")
    class PyNCCLImpl(tvm_ffi.Object):
        def __init__(self, *args):
            self.__ffi_init__(*args)

    return PyNCCLImpl


def init_pynccl(
    *,
    tp_rank: int,
    tp_size: int,
    tp_cpu_group: torch.distributed.ProcessGroup,
    max_size_bytes: int = 0,
) -> PyNCCLCommunicator:
    import torch

    max_size_bytes = min(max_size_bytes, ENV.PYNCCL_MAX_BUFFER_SIZE.value)

    module = _load_nccl_module()
    cls = _get_pynccl_wrapper_cls()

    if tp_rank == 0:
        id_list = [module.create_nccl_uid()]
        torch.distributed.broadcast_object_list(
            id_list,
            src=0,
            group=tp_cpu_group,
        )
    else:
        id_list = [None]
        torch.distributed.broadcast_object_list(
            id_list,
            src=0,
            group=tp_cpu_group,
        )

    nccl_id = id_list[0]
    assert not nccl_id is None, f"Failed to get NCCL unique ID on {tp_rank = }"

    import os

    # RCCL pins the calling process to its GPU's NUMA node during init and leaves it there, which would
    # shrink the CPU MoE pool to that node's cores; the pool picks its own cores.
    saved = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    # bypass type checking for the FFI object
    comm = cls(tp_rank, tp_size, max_size_bytes, nccl_id)  # type: ignore
    if saved is not None and os.sched_getaffinity(0) != saved:
        os.sched_setaffinity(0, saved)
    return comm
