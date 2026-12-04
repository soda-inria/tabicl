"""The offload argument is a request, not a policy.

``offload`` names a storage tier -- ``None``, ``"gpu"``, ``"cpu"`` or ``"disk"``
-- and the manager writes the output there. Nothing in that decision reads free
device, host or disk memory, and a failed allocation on the requested tier
raises instead of moving to another one.
"""

from __future__ import annotations

import gc
from collections import OrderedDict

import numpy as np
import pytest
import torch

from tabicl._model import inference
from tabicl._model.inference import InferenceManager, OffloadMode
from tabicl._model.inference_config import MgrConfig

ERROR_RE = (
    r"offload must be one of None, 'gpu', 'cpu' or 'disk' "
    r"\(default None: no offloading\); got .*"
)


def _manager(**kwargs) -> InferenceManager:
    """A CPU-bound manager; the offload tier is the only variable under test.

    Pinned memory is off by default because a pinned allocation needs a CUDA
    driver; the pinned-vs-regular choice has its own test.
    """
    kwargs.setdefault("max_pinned_memory_mb", 0.0)
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    mgr.configure(device="cpu", use_amp=False, use_fa3=False, use_async=False, **kwargs)
    return mgr


def _inputs(batch: int = 2, seq: int = 5, dim: int = 3) -> OrderedDict:
    return OrderedDict([("features", torch.randn(batch, seq, dim))])


def _forward(features):
    return torch.ones(*features.shape[:-1], 4, dtype=features.dtype)


def _force_multiple_batches(monkeypatch, mgr: InferenceManager) -> None:
    monkeypatch.setattr(mgr, "estimate_safe_batch_size", lambda *args, **kwargs: (1024.0, 1))


def _forbid_memory_read(*args, **kwargs):
    raise AssertionError("the offload path must not read available memory")


# ---------------------------------------------------------------------------
# Accepted values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, None),
        ("gpu", OffloadMode.GPU),
        ("GPU", OffloadMode.GPU),
        ("cpu", OffloadMode.CPU),
        (" disk ", OffloadMode.DISK),
        (OffloadMode.CPU, OffloadMode.CPU),
    ],
)
def test_offload_accepts_none_and_the_three_tiers(value, expected, tmp_path):
    assert _manager(offload=value, disk_offload_dir=str(tmp_path)).offload_mode is expected


@pytest.mark.parametrize("value", ["auto", "true", "false", "", "   ", "pcie", True, False, 1, 1.5])
def test_offload_rejects_every_other_value_with_the_accepted_set(value):
    with pytest.raises(ValueError, match=ERROR_RE):
        _manager(offload=value)


@pytest.mark.parametrize("value", ["auto", True, False, 1, "pcie"])
def test_config_layer_rejects_the_same_values(value):
    with pytest.raises(ValueError, match=ERROR_RE):
        MgrConfig(offload=value)


def test_config_layer_accepts_the_tier_names():
    assert MgrConfig(offload=None).offload is None
    for name in ("gpu", "cpu", "disk", "GPU", " disk "):
        assert MgrConfig(offload=name).offload == name


def test_offload_defaults_to_none():
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    mgr.configure(device="cpu", use_amp=False, use_fa3=False, use_async=False)
    assert mgr.offload_mode is None


# ---------------------------------------------------------------------------
# No tier choice reads available memory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [None, "gpu", "cpu", "disk"])
def test_every_offload_mode_runs_with_memory_accessors_raising(monkeypatch, tmp_path, mode):
    """No free-memory or free-disk read happens on any mode, including the choice."""
    monkeypatch.setattr(inference.psutil, "virtual_memory", _forbid_memory_read)
    monkeypatch.setattr(inference, "_cgroup_memory_headroom", _forbid_memory_read)
    monkeypatch.setattr(inference.shutil, "disk_usage", _forbid_memory_read)
    monkeypatch.setattr(InferenceManager, "get_available_cpu_memory", _forbid_memory_read)
    monkeypatch.setattr(InferenceManager, "get_available_disk_space", _forbid_memory_read)

    mgr = _manager(offload=mode, disk_offload_dir=str(tmp_path))
    _force_multiple_batches(monkeypatch, mgr)

    out = mgr(_forward, _inputs())

    assert out.shape == (2, 5, 4)
    assert torch.equal(out.float(), torch.ones(2, 5, 4))


# ---------------------------------------------------------------------------
# A failed allocation on the requested tier is fatal
# ---------------------------------------------------------------------------


def test_device_allocation_failure_propagates(monkeypatch):
    """``offload="gpu"`` with a refusing device allocator raises, once."""
    mgr = _manager(offload="gpu")
    _force_multiple_batches(monkeypatch, mgr)
    calls = []

    def _empty(*args, **kwargs):
        calls.append(kwargs.get("device"))
        raise RuntimeError("device allocator refused")

    monkeypatch.setattr(inference.torch, "empty", _empty)

    with pytest.raises(RuntimeError, match="device allocator refused"):
        mgr(_forward, _inputs())

    assert calls == [mgr.exe_device]


@pytest.mark.parametrize("max_pinned, expected_pinned", [(32768.0, True), (0.0, False)])
def test_cpu_tier_picks_pinned_memory_by_output_size(monkeypatch, max_pinned, expected_pinned):
    """Pinned memory is the CPU tier's own choice; only its threshold decides it."""
    mgr = _manager(offload="cpu", max_pinned_memory_mb=max_pinned)
    _force_multiple_batches(monkeypatch, mgr)
    real_empty = torch.empty
    seen = {}

    def _spy(*args, **kwargs):
        seen["pin_memory"] = kwargs.get("pin_memory")
        kwargs["pin_memory"] = False
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(inference.torch, "empty", _spy)
    out = mgr(_forward, _inputs())

    assert seen["pin_memory"] is expected_pinned
    assert out.shape == (2, 5, 4)


def test_cpu_allocation_failure_propagates(monkeypatch):
    """``offload="cpu"`` with a refusing host allocator raises, once."""
    mgr = _manager(offload="cpu")
    _force_multiple_batches(monkeypatch, mgr)
    calls = []

    def _empty(*args, **kwargs):
        calls.append(kwargs.get("pin_memory"))
        raise MemoryError("host allocator refused")

    monkeypatch.setattr(inference.torch, "empty", _empty)

    with pytest.raises(MemoryError, match="host allocator refused"):
        mgr(_forward, _inputs())

    assert len(calls) == 1


def test_disk_allocation_failure_propagates(monkeypatch, tmp_path):
    """``offload="disk"`` with a failing file mapping raises, with no swap to host."""

    class _RefusingDiskTensor:
        def __init__(self, *args, **kwargs):
            raise OSError("disk full")

    mgr = _manager(offload="disk", disk_offload_dir=str(tmp_path))
    _force_multiple_batches(monkeypatch, mgr)
    monkeypatch.setattr(inference, "DiskTensor", _RefusingDiskTensor)

    with pytest.raises(OSError, match="disk full"):
        mgr(_forward, _inputs())


def test_disk_request_requires_a_directory():
    """The missing directory is reported when the manager is configured."""
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    with pytest.raises(ValueError, match=r"offload='disk' requires disk_offload_dir to be set"):
        mgr.configure(device="cpu", offload="disk")


# ---------------------------------------------------------------------------
# Disk tier on a CPU execution device
# ---------------------------------------------------------------------------


def test_disk_on_cpu_writes_a_file_and_returns_its_mapping(monkeypatch, tmp_path):
    mgr = _manager(offload="disk", disk_offload_dir=str(tmp_path), disk_dtype=torch.float16)
    _force_multiple_batches(monkeypatch, mgr)
    seen = {}

    def forward(features):
        seen["files"] = [p.name for p in tmp_path.glob("*.mmap")]
        return torch.ones(*features.shape[:-1], 4, dtype=features.dtype)

    out = mgr(forward, _inputs())

    assert seen["files"], "the disk tier writes a memory-mapped file in disk_offload_dir"
    assert out.device.type == "cpu"
    assert out.dtype == torch.float16
    assert torch.equal(out.float(), torch.ones(2, 5, 4))

    del out
    gc.collect()
    assert not list(tmp_path.glob("*.mmap")), "cleanup=True removes the file when the mapping dies"


def test_disk_on_cpu_defaults_to_the_input_dtype(monkeypatch, tmp_path):
    """A single-batch CPU run with offload='disk' returns the file mapping."""
    mgr = _manager(offload="disk", disk_offload_dir=str(tmp_path))

    out = mgr(_forward, _inputs(batch=1))

    assert out.dtype == torch.float32
    assert out.device.type == "cpu"
    assert torch.equal(out, torch.ones(1, 5, 4))


def test_disk_cleanup_false_keeps_the_file_and_the_tensor_is_file_backed(monkeypatch, tmp_path):
    mgr = _manager(offload="disk", disk_offload_dir=str(tmp_path), disk_cleanup=False)
    _force_multiple_batches(monkeypatch, mgr)

    out = mgr(_forward, _inputs())

    files = list(tmp_path.glob("*.mmap"))
    assert len(files) == 1

    # Writes to the returned tensor reach the file through the mapping.
    out[0, 0, 0] = 7.0
    raw = np.fromfile(files[0], dtype=np.float32)
    assert raw[0] == pytest.approx(7.0)

    del out
    gc.collect()
    assert files[0].exists()
    files[0].unlink()
