"""The offload argument selects the storage tier for outputs."""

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
    r"offload must be one of None, 'cpu', 'cpu-nopin' or 'disk' "
    r"\(default None: no offloading\); got .*"
)

OFFLOAD_AUTO_RE = r"offload='auto' is deprecated and behaves exactly as None"

OFFLOAD_CPU_DEVICE_RE = r"offload=.* has no effect on a CPU execution device"
OFFLOAD_CPU_NOPIN_RE = (
    r"offload='cpu-nopin' stores the output in host memory without pinning, which "
    r"applies to the host memory of an accelerator"
)


def _manager(device: str = "cpu", **kwargs) -> InferenceManager:
    """A manager bound to ``device``; the offload tier is the other variable under test.

    A CPU manager is enough for anything that does not run inference. A
    ``cuda`` manager resolves the tier names without allocating, since the
    tiers describe an accelerator's outputs.

    Pinned memory is off by default because a pinned allocation needs a CUDA
    driver; the pinned-vs-regular choice has its own test.
    """
    kwargs.setdefault("max_pinned_memory_mb", 0.0)
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    mgr.configure(device=device, use_amp=False, use_fa3=False, use_async=False, **kwargs)
    return mgr


def _inputs(batch: int = 2, seq: int = 5, dim: int = 3) -> OrderedDict:
    return OrderedDict([("features", torch.randn(batch, seq, dim))])


def _forward(features):
    return torch.ones(*features.shape[:-1], 4, dtype=features.dtype)


def _force_multiple_batches(monkeypatch, mgr: InferenceManager) -> None:
    monkeypatch.setattr(mgr, "estimate_safe_batch_size", lambda *args, **kwargs: (1024.0, 1))


# ---------------------------------------------------------------------------
# Accepted values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, None),
        ("cpu", OffloadMode.CPU),
        ("cpu-nopin", OffloadMode.CPU_NOPIN),
        ("CPU-NOPIN", OffloadMode.CPU_NOPIN),
        (" disk ", OffloadMode.DISK),
    ],
)
def test_offload_accepts_none_and_the_accelerator_tiers(value, expected, tmp_path):
    """Every tier name keeps its meaning when the execution device is an accelerator."""
    mgr = _manager(device="cuda", offload=value, disk_offload_dir=str(tmp_path))
    assert mgr.offload_mode is expected


@pytest.mark.parametrize("value", ["true", "false", "", "   ", "pcie", 1, 1.5])
def test_offload_rejects_every_other_value_with_the_accepted_set(value):
    with pytest.raises(ValueError, match=ERROR_RE):
        _manager(offload=value)


@pytest.mark.parametrize("mode", [OffloadMode.CPU, OffloadMode.CPU_NOPIN, OffloadMode.DISK])
def test_offload_rejects_the_internal_enum(mode, tmp_path):
    """The accepted values are the ones a user can write; the enum stays internal."""
    with pytest.raises(ValueError, match=ERROR_RE):
        _manager(device="cuda", offload=mode, disk_offload_dir=str(tmp_path))


@pytest.mark.parametrize("value", [1, "pcie"])
def test_config_layer_rejects_the_same_values(value):
    with pytest.raises(ValueError, match=ERROR_RE):
        MgrConfig(offload=value)


# ---------------------------------------------------------------------------
# The deprecated "auto" alias resolves to None
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["auto", "AUTO", " Auto "])
def test_auto_alias_is_accepted_and_warns(value):
    """``offload="auto"`` is the deprecated spelling of ``None``."""
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    with pytest.warns(DeprecationWarning, match=OFFLOAD_AUTO_RE):
        mgr.configure(
            device="cuda", use_amp=False, use_fa3=False, use_async=False, offload=value
        )
    assert mgr.offload_mode is None

    with pytest.warns(DeprecationWarning, match=OFFLOAD_AUTO_RE):
        assert MgrConfig(device="cuda", offload=value).offload is None


def test_config_layer_accepts_the_accelerator_tier_names():
    assert MgrConfig(offload=None).offload is None
    for name in ("cpu", "cpu-nopin", "disk"):
        assert MgrConfig(device="cuda", offload=name).offload == name


def test_config_layer_stores_the_canonical_tier_name():
    """A tier name given in another case or with spaces is stored in its standard spelling."""
    assert MgrConfig(device="cuda", offload=" DISK ").offload == "disk"
    assert MgrConfig(device="cuda", offload="CPU").offload == "cpu"
    assert MgrConfig(device="cuda", offload="CPU-NOPIN").offload == "cpu-nopin"


# ---------------------------------------------------------------------------
# The CPU execution device: deprecated values are None, cpu-nopin is refused
# ---------------------------------------------------------------------------

CPU_ALIAS_VALUES = ["cpu", "gpu", "auto", True, False, "CPU", " cpu ", "AUTO"]

CPU_NOPIN_SPELLINGS = ["cpu-nopin", "CPU-NOPIN", " cpu-nopin "]


@pytest.mark.parametrize("value", CPU_ALIAS_VALUES)
def test_deprecated_values_resolve_to_none_on_a_cpu_device(value):
    """A CPU execution device holds the output in host memory already."""
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    with pytest.warns(DeprecationWarning, match=OFFLOAD_CPU_DEVICE_RE) as records:
        mgr.configure(device="cpu", use_amp=False, use_fa3=False, use_async=False, offload=value)
    assert len(records) == 1
    assert mgr.offload_mode is None


@pytest.mark.parametrize("value", CPU_ALIAS_VALUES)
def test_the_config_layer_aliases_the_same_values_to_none_on_a_cpu_device(value):
    """One notice per construction, whatever order the keys arrive in."""
    with pytest.warns(DeprecationWarning, match=OFFLOAD_CPU_DEVICE_RE) as records:
        config = MgrConfig(offload=value, device="cpu")
    assert len(records) == 1
    assert config.offload is None


@pytest.mark.parametrize("value", CPU_NOPIN_SPELLINGS)
def test_cpu_nopin_is_refused_on_a_cpu_device(value):
    """The unpinned host tier describes the host memory of an accelerator."""
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    with pytest.raises(ValueError, match=OFFLOAD_CPU_NOPIN_RE):
        mgr.configure(
            device="cpu", use_amp=False, use_fa3=False, use_async=False, offload=value
        )


@pytest.mark.parametrize("value", CPU_NOPIN_SPELLINGS)
def test_the_config_layer_refuses_cpu_nopin_on_a_cpu_device(value):
    with pytest.raises(ValueError, match=OFFLOAD_CPU_NOPIN_RE):
        MgrConfig(offload=value, device="cpu")


@pytest.mark.parametrize("value", [None, "disk"])
def test_none_and_disk_stay_silent_on_a_cpu_device(value, tmp_path, recwarn):
    """The tiers a CPU execution device does keep are silent."""
    _manager(offload=value, disk_offload_dir=str(tmp_path))
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


def test_config_layer_resolves_the_tiers_against_its_stored_device():
    """The device key decides, whatever order the keys arrive in."""
    with pytest.warns(DeprecationWarning, match=OFFLOAD_CPU_DEVICE_RE):
        assert MgrConfig(device="cpu", offload="cpu").offload is None
    with pytest.raises(ValueError, match=OFFLOAD_CPU_NOPIN_RE):
        MgrConfig(offload="cpu-nopin", device="cpu")
    for name in ("cpu", "cpu-nopin"):
        assert MgrConfig(offload=name, device="cuda").offload == name


@pytest.mark.parametrize("max_pinned, expected_pinned", [(32768.0, True), (0.0, False)])
def test_cpu_tier_picks_pinned_memory_by_output_size(monkeypatch, max_pinned, expected_pinned):
    """Pinned memory is the CPU tier's own choice; only its threshold decides it.

    The tier offloads an accelerator's outputs, so a CPU-bound manager cannot
    request it and the resolved mode is set directly.
    """
    mgr = _manager(max_pinned_memory_mb=max_pinned)
    mgr.offload_mode = OffloadMode.CPU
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


def test_cpu_nopin_never_pins_and_says_nothing_about_it(monkeypatch, capsys):
    """A cpu-nopin output is never pinned, and the budget-rollover line stays silent.

    A CPU-bound manager cannot request the tier, so the resolved mode is set
    directly; the allocation rule is the subject of the test.
    """
    real_empty = torch.empty
    seen = {}

    def _spy(*args, **kwargs):
        seen["pin_memory"] = kwargs.get("pin_memory")
        kwargs["pin_memory"] = False  # a pinned allocation needs a CUDA driver
        return real_empty(*args, **kwargs)

    mgr = _manager(max_pinned_memory_mb=32768.0, verbose=True)
    mgr.offload_mode = OffloadMode.CPU_NOPIN
    _force_multiple_batches(monkeypatch, mgr)
    monkeypatch.setattr(inference.torch, "empty", _spy)
    out = mgr(_forward, _inputs())

    assert seen["pin_memory"] is False
    assert out.is_pinned() is False
    assert "regular (non-pinned) CPU memory" not in capsys.readouterr().out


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
    """cleanup=False leaves the file to the caller, and the output lives in it.

    The file is read once the returned tensor is released, and the bytes read
    are the ones the tensor wrote, which shows the output was backed by that
    file. Removing the file is the caller's job: the tmp_path fixture owns the
    directory and deletes it after the mapping is gone, which is the earliest
    point a mapped file can be deleted on Windows.
    """
    mgr = _manager(offload="disk", disk_offload_dir=str(tmp_path), disk_cleanup=False)
    _force_multiple_batches(monkeypatch, mgr)

    out = mgr(_forward, _inputs())

    files = list(tmp_path.glob("*.mmap"))
    assert len(files) == 1

    # The file stays for as long as the returned tensor maps it.
    assert files[0].exists()

    # Writes to the returned tensor reach the file through the mapping.
    out[0, 0, 0] = 7.0

    # Releasing the tensor ends the mapping and leaves the file behind, its
    # first element holding that write.
    del out
    gc.collect()
    assert files[0].exists()
    raw = np.fromfile(files[0], dtype=np.float32)
    assert raw[0] == pytest.approx(7.0)
