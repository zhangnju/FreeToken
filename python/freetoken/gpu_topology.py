"""Which CPU socket a GPU hangs off, to warn when one TP group spans sockets.

Without a GPU interconnect, collectives between GPUs on different sockets cross the CPU-to-CPU
link: on a 2-socket EPYC with PCIe-only GPUs an all_reduce of a decode step's activations took
5-10x longer than within one socket (docs/cli.md#choosing-a-gpu). Linux sysfs only; every lookup
returns None where it cannot tell, and no warning is raised on a None.
"""

from __future__ import annotations

import os


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def numa_node_of_pci(address: str, sysfs: str = "/sys") -> int | None:
    value = _read(f"{sysfs}/bus/pci/devices/{address}/numa_node")
    return int(value) if value is not None and int(value) >= 0 else None


def socket_of_numa_node(node: int, sysfs: str = "/sys") -> int | None:
    """Physical package of the node's first CPU."""
    cpulist = _read(f"{sysfs}/devices/system/node/node{node}/cpulist")
    if not cpulist:
        return None
    cpu = int(cpulist.split(",")[0].split("-")[0])
    package = _read(f"{sysfs}/devices/system/cpu/cpu{cpu}/topology/physical_package_id")
    return int(package) if package is not None else None


def socket_of_pci(address: str, sysfs: str = "/sys") -> int | None:
    node = numa_node_of_pci(address, sysfs)
    return None if node is None else socket_of_numa_node(node, sysfs)


def _gpu_pci_address(index: int | None) -> str | None:
    import torch

    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(torch.cuda.current_device() if index is None else index)
    try:
        return f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    except AttributeError:
        return None


def gpu_socket(index: int | None = None, sysfs: str = "/sys") -> int | None:
    """CPU socket of CUDA/HIP device ``index`` (default: the current one), None when unknown."""
    if not os.path.isdir(sysfs):
        return None
    address = _gpu_pci_address(index)
    return None if address is None else socket_of_pci(address, sysfs)


def gpu_numa_node(index: int | None = None, sysfs: str = "/sys") -> int | None:
    """NUMA node CUDA/HIP device ``index`` (default: the current one) is attached to, None when unknown."""
    if not os.path.isdir(sysfs):
        return None
    address = _gpu_pci_address(index)
    return None if address is None else numa_node_of_pci(address, sysfs)


def cross_socket_warning(sockets: list[int | None]) -> str | None:
    """A message when the ranks' GPUs (``sockets[rank]``) sit on more than one known socket."""
    known = {s for s in sockets if s is not None}
    if len(known) < 2:
        return None
    ranks = ", ".join(f"rank {r} -> socket {'?' if s is None else s}" for r, s in enumerate(sockets))
    return (
        f"the tensor-parallel GPUs sit on {len(known)} different CPU sockets ({ranks}). Without a GPU "
        "interconnect their all_reduce goes over the inter-socket link and can be several times slower "
        "than within one socket; choose GPUs of one socket with --gpu if you can"
    )
