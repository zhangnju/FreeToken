"""Socket lookup of a GPU and the cross-socket TP warning."""

from freetoken import gpu_topology as topo


def _fake_sysfs(root, gpus, nodes):
    """gpus: {pci address: numa node}; nodes: {numa node: (first cpu, physical package of that cpu)}."""
    for address, node in gpus.items():
        d = root / "bus/pci/devices" / address
        d.mkdir(parents=True)
        (d / "numa_node").write_text(f"{node}\n")
    for node, (cpu, package) in nodes.items():
        n = root / f"devices/system/node/node{node}"
        n.mkdir(parents=True)
        (n / "cpulist").write_text(f"{cpu}-{cpu + 7},{cpu + 64}-{cpu + 71}\n")
        t = root / f"devices/system/cpu/cpu{cpu}/topology"
        t.mkdir(parents=True)
        (t / "physical_package_id").write_text(f"{package}\n")


def test_socket_of_pci_follows_numa_node_to_package(tmp_path):
    _fake_sysfs(
        tmp_path,
        {"0000:63:00.0": 1, "0000:e3:00.0": 5, "0000:03:00.0": -1},
        {1: (8, 0), 5: (40, 1)},
    )
    sysfs = str(tmp_path)
    assert topo.socket_of_pci("0000:63:00.0", sysfs) == 0
    assert topo.socket_of_pci("0000:e3:00.0", sysfs) == 1
    assert topo.socket_of_pci("0000:03:00.0", sysfs) is None  # numa_node -1: the platform does not say
    assert topo.socket_of_pci("0000:ff:00.0", sysfs) is None  # no such device


def test_cross_socket_warning_needs_two_known_sockets():
    assert topo.cross_socket_warning([0, 0, 0, 0]) is None
    assert topo.cross_socket_warning([0, None, 0]) is None
    assert topo.cross_socket_warning([None, None]) is None
    assert topo.cross_socket_warning([0]) is None
    message = topo.cross_socket_warning([0, 0, 0, 1])
    assert message is not None and "rank 3 -> socket 1" in message and "--gpu" in message
    assert "rank 1 -> socket ?" in topo.cross_socket_warning([0, None, 1])


def test_gpu_socket_is_none_without_sysfs(tmp_path):
    assert topo.gpu_socket(0, sysfs=str(tmp_path / "missing")) is None
