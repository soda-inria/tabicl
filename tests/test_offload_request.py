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
    r"offload must be one of None, 'cpu' or 'disk' "
    r"\(default None: no offloading\); got .*"
)

OFFLOAD_AUTO_RE = r"offload='auto' is deprecated and behaves exactly as None"

OFFLOAD_TRUE_RE = r"offload=True is deprecated and behaves exactly as 'cpu'"

OFFLOAD_CPU_DEVICE_RE = r"offload=.* has no effect on a CPU execution device"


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
        ("disk", OffloadMode.DISK),
    ],
)
def test_configure_accepts_none_and_the_canonical_tier_names(value, expected, tmp_path):
    """Each canonical tier name selects its mode."""
    mgr = _manager(device="cuda", offload=value, disk_offload_dir=str(tmp_path))
    assert mgr.offload_mode is expected


@pytest.mark.parametrize(
    "value",
    ["true", "false", "", "   ", "pcie", 1, 1.5, "gpu", "auto", "CPU", " disk ", True, False],
)
def test_configure_rejects_every_other_value_with_the_accepted_set(value):
    """The manager takes the resolved value; ``MgrConfig`` interprets a request."""
    with pytest.raises(ValueError, match=ERROR_RE):
        _manager(offload=value)


@pytest.mark.parametrize("mode", [OffloadMode.CPU, OffloadMode.DISK])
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
    with pytest.warns(DeprecationWarning, match=OFFLOAD_AUTO_RE):
        assert MgrConfig(device="cuda", offload=value).offload is None


def test_config_layer_accepts_the_accelerator_tier_names():
    assert MgrConfig(offload=None).offload is None
    for name in ("cpu", "disk"):
        assert MgrConfig(device="cuda", offload=name).offload == name


def test_config_layer_stores_the_canonical_tier_name():
    """A tier name given in another case or with spaces is stored in its standard spelling."""
    assert MgrConfig(device="cuda", offload=" DISK ").offload == "disk"
    assert MgrConfig(device="cuda", offload="CPU").offload == "cpu"


def test_true_alias_selects_the_cpu_tier():
    """``offload=True`` is the deprecated spelling of the ``"cpu"`` tier."""
    with pytest.warns(DeprecationWarning, match=OFFLOAD_TRUE_RE):
        assert MgrConfig(device="cuda", offload=True).offload == "cpu"


# ---------------------------------------------------------------------------
# The CPU execution device: the config layer resolves deprecated values to None
# ---------------------------------------------------------------------------

CPU_ALIAS_VALUES = ["cpu", "gpu", "auto", True, False, "CPU", " cpu ", "AUTO"]


def test_configure_maps_the_canonical_names_on_a_cpu_device():
    """The CPU execution device rule sits in the config layer, so a name maps on either device."""
    mgr = _manager(device="cpu", offload="cpu")
    assert mgr.offload_mode is OffloadMode.CPU


@pytest.mark.parametrize("value", CPU_ALIAS_VALUES)
def test_the_config_layer_aliases_the_same_values_to_none_on_a_cpu_device(value):
    """One notice per construction, whatever order the keys arrive in."""
    with pytest.warns(DeprecationWarning, match=OFFLOAD_CPU_DEVICE_RE) as records:
        config = MgrConfig(offload=value, device="cpu")
    assert len(records) == 1
    assert config.offload is None


@pytest.mark.parametrize("value", [None, "disk"])
def test_none_and_disk_stay_silent_on_a_cpu_device(value, tmp_path, recwarn):
    """The tiers a CPU execution device does keep are silent."""
    _manager(offload=value, disk_offload_dir=str(tmp_path))
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


def test_config_layer_resolves_the_tiers_against_its_stored_device():
    """The device key decides, whatever order the keys arrive in."""
    with pytest.warns(DeprecationWarning, match=OFFLOAD_CPU_DEVICE_RE):
        assert MgrConfig(device="cpu", offload="cpu").offload is None
    assert MgrConfig(offload="cpu", device="cuda").offload == "cpu"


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
