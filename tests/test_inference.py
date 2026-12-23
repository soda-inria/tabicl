"""Device-agnostic inference plumbing: placement, AMP, auto-batching, async copies.

CUDA, XPU and MPS share one inference path, and CPU runs the same batching loop.

CUDA and XPU expose async copy primitives, while MPS does not.

Other devices backends should still work, but will fall back to synchronous
copies with a warning if they don't expose all the required primitives.
"""

import warnings
from collections import OrderedDict

import pytest
import torch

from tabicl._model.inference import (
    AsyncCopyManager,
    InferenceManager,
    MemoryEstimator,
    devices_match,
)
from tabicl._model.inference_config import InferenceConfig, MgrConfig
from tabicl._model.kv_cache import KVCache, KVCacheEntry, MixedRadixColCache
from tabicl._model.tabicl import TabICL
from tests.torch_devices_helpers import DEVICES, skip_if_device_unusable


@pytest.mark.parametrize(
    "left, right, expected",
    [
        ("cpu", "cpu", True),
        ("cuda", "cuda:0", True),
        ("cuda:0", "cuda", True),
        ("cuda:0", "cuda:0", True),
        ("cuda:0", "cuda:1", False),
        ("mps", "mps:0", True),
        ("mps:0", "mps", True),
        ("mps:0", "mps:0", True),
        ("xpu", "xpu:0", True),
        ("xpu:0", "xpu", True),
        ("xpu:0", "xpu:1", False),
        ("cuda", "cpu", False),
        ("cuda", "mps", False),
        ("mps", "xpu", False),
    ],
)
def test_devices_match(left, right, expected):
    """Unindexed devices match index 0; different indices or backends do not."""
    assert devices_match(torch.device(left), torch.device(right)) is expected


@pytest.mark.parametrize("device_backend", ["cpu", "cuda", "xpu", "mps"])
def test_is_tensor_on_exe_device_accepts_unindexed_and_indexed(device_backend):
    """``device='cuda'`` must match tensors that land on ``cuda:0`` (same for MPS/XPU)."""
    backend_api = (
        getattr(torch, device_backend, None) if device_backend != "cpu" else None
    )
    if device_backend != "cpu" and (
        backend_api is None
        or not callable(getattr(backend_api, "is_available", None))
        or not backend_api.is_available()
    ):
        pytest.skip(f"{device_backend} backend is not available on this host")

    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    mgr.configure(device=device_backend, use_amp=False, use_fa3=False, use_async=False)

    # configure() stores an unindexed device (e.g. ``cuda``); tensors usually get index 0.
    assert mgr.exe_device.index is None or device_backend == "cpu"

    on_device = torch.zeros(1, device=device_backend)
    on_cpu = torch.zeros(1, device="cpu")
    assert mgr._is_tensor_on_exe_device(on_device) is True
    assert mgr._is_tensor_on_exe_device(on_cpu) is (device_backend == "cpu")
    # Avoid a redundant host -> device copy when the tensor is already placed correctly.
    moved = mgr._to_exe_device(on_device)
    assert moved is on_device


def _cpu_manager(**kwargs) -> InferenceManager:
    """An InferenceManager configured on CPU (no accelerator needed in CI)."""
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    mgr.configure(device="cpu", use_amp=False, use_fa3=False, use_async=False, **kwargs)
    return mgr


def test_floor_case_warns_when_one_element_exceeds_the_budget():
    """A sequence that cannot fit even as one element emits a warning."""
    mgr = _cpu_manager(memory_budget_mb=1024.0)  # budget == 1024 MB

    seq_len = 400_000
    with pytest.warns(RuntimeWarning, match="exceed the target budget"):
        budget_mb, batch_size = mgr.estimate_safe_batch_size(seq_len=seq_len, include_inputs=True, in_dim=8)

    assert budget_mb == pytest.approx(1024.0)
    assert batch_size == 1
    assert MemoryEstimator.estimate_peak_mem(1, seq_len, "tf_col", True, 8) > budget_mb


class _FakeNoAsyncBackend:
    @staticmethod
    def is_available():
        return True


@pytest.mark.parametrize("device_type", ["cuda", "xpu"])
def test_async_copy_manager_uses_backend_async_primitives(device_type):
    """Check that the async copy manager uses CUDA/XPU Stream/Event primitives.

    CUDA and XPU device backends are expected to always expose Stream/Event primitives.
    """
    device = torch.device(device_type)
    manager = AsyncCopyManager(device=device, max_pending=2)
    if manager._copy_stream is None:
        pytest.skip(
            f"{device_type} async stream setup is not supported in this runtime"
        )

    src = torch.ones((4,), dtype=torch.float32, device=device)
    dst = torch.zeros((4,), dtype=torch.float32)

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        manager.submit_copy(src, dst, (slice(None),))

    # With async-capable backend, copy is pending before drain.
    assert len(manager._pending) == 1
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught_warnings)
    manager.drain_all()

    assert len(manager._pending) == 0
    assert torch.equal(dst, src.cpu())
    assert manager.get_bytes_written() == pytest.approx(
        src.numel() * src.element_size() / (1024 * 1024)
    )


def test_async_copy_manager_falls_back_to_sync_without_async_primitives(monkeypatch):
    """Other unknown backends without Stream/Event copy synchronously and warn."""
    backend_name = "fakenoasync"
    monkeypatch.setattr(torch, backend_name, _FakeNoAsyncBackend, raising=False)

    device = type("Device", (), {"type": backend_name})()
    manager = AsyncCopyManager(device=device)

    src = torch.ones((4,), dtype=torch.float32)
    dst = torch.zeros((4,), dtype=torch.float32)

    with pytest.warns(RuntimeWarning, match="falling back to synchronous copy"):
        manager.submit_copy(src, dst, (slice(None),))

    # No async primitives: direct sync copy, no pending events.
    assert len(manager._pending) == 0
    assert torch.equal(dst, src)
    assert manager.get_bytes_written() == pytest.approx(
        src.numel() * src.element_size() / (1024 * 1024)
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_async_copy_manager_mps_sync_fallback_is_silent():
    """MPS has no D2H streams; sync fallback must not warn."""
    manager = AsyncCopyManager(device=torch.device("mps"))
    src = torch.ones((4,), dtype=torch.float32, device="mps")
    dst = torch.zeros((4,), dtype=torch.float32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        manager.submit_copy(src, dst, (slice(None),))

    assert len(manager._pending) == 0
    assert torch.equal(dst, src.cpu())
    assert not any(
        issubclass(w.category, RuntimeWarning) and "AsyncCopyManager" in str(w.message)
        for w in caught
    )


def test_cpu_path_uses_run_forward():
    """CPU still skips auto-batching but must go through ``_run_forward``."""
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    mgr.configure(device="cpu", use_amp=False, use_fa3=False, use_async=False)

    called = {"run_forward": 0}

    original = mgr._run_forward

    def _spy(forward_fn, inputs):
        called["run_forward"] += 1
        return original(forward_fn, inputs)

    mgr._run_forward = _spy

    features = torch.randn(2, 3, 5, 1)

    def forward_fn(features):
        return torch.zeros(*features.shape[:-1], 4, dtype=features.dtype)

    out = mgr(forward_fn, OrderedDict([("features", features)]))
    assert called["run_forward"] == 1
    assert out.shape == (2, 3, 5, 4)


@pytest.mark.parametrize("device", DEVICES)
def test_discard_output_still_fills_cache(device, monkeypatch):
    """With ``discard_output=True`` the manager returns None and fills the cache from every batch."""
    skip_if_device_unusable(device)
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    mgr.configure(device=device)
    # One element per batch
    monkeypatch.setattr(mgr, "estimate_safe_batch_size", lambda *args, **kwargs: (1.0, 1))
    features = torch.randn(2, 3, 5, 1)

    def forward_fn(features, cache):
        # Cache entries are laid out as (*batch, num_heads, seq_len, head_dim)
        cache.kv[0] = KVCacheEntry(key=features.unsqueeze(-3), value=features.unsqueeze(-3))
        return features.expand(-1, -1, -1, 4)

    cache = KVCache()
    out = mgr(forward_fn, OrderedDict(features=features, cache=cache), discard_output=True)

    assert out is None
    torch.testing.assert_close(cache.kv[0].key.cpu(), features.unsqueeze(-3))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_mps_path_uses_run_forward_and_amp():
    """MPS must not take the old CPU-like early return; AMP should engage."""
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    mgr.configure(
        device="mps", use_amp=True, use_fa3=False, use_async=False, offload=None
    )

    called = {"run_forward": 0, "saw_autocast": False}
    original = mgr._run_forward

    def _spy(forward_fn, inputs):
        called["run_forward"] += 1
        return original(forward_fn, inputs)

    mgr._run_forward = _spy

    features = torch.randn(2, 3, 8, 1, device="mps")

    def forward_fn(features):
        # Device-typed query: bare is_autocast_enabled() is CUDA-centric.
        called["saw_autocast"] = bool(torch.is_autocast_enabled("mps"))
        return torch.zeros(
            *features.shape[:-1], 4, device=features.device, dtype=features.dtype
        )

    out = mgr(forward_fn, OrderedDict([("features", features)]))
    assert called["run_forward"] >= 1
    assert called["saw_autocast"] is True
    assert out.device.type == "mps"
    assert out.shape == (2, 3, 8, 4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_mps_auto_batch_uses_memory_estimate(monkeypatch):
    """With an approximate free-memory query, MPS should enter the batching path."""
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    mgr.configure(
        device="mps",
        use_amp=False,
        use_fa3=False,
        use_async=False,
        offload=None,
    )

    # Force a tiny safe batch so the manager must split.
    monkeypatch.setattr(
        mgr,
        "estimate_safe_batch_size",
        lambda seq_len, include_inputs=True, in_dim=None, max_bs=50000: (1.0, 1),
    )

    features = torch.randn(4, 2, 8, 1, device="mps")
    n_calls = {"n": 0}

    def forward_fn(features):
        n_calls["n"] += 1
        return torch.zeros(
            *features.shape[:-1], 4, device=features.device, dtype=features.dtype
        )

    out = mgr(forward_fn, OrderedDict([("features", features)]))
    assert (
        n_calls["n"] >= 2
    )  # batch size 1 over leading dim product 8 -> multiple calls
    assert out.shape == (4, 2, 8, 4)


def test_mixed_radix_col_cache_is_populated():
    """The wrapper is populated once bases are set and every digit cache holds entries."""
    entry = KVCacheEntry(key=torch.zeros(1, 1, 2, 2), value=torch.zeros(1, 1, 2, 2))
    filled = KVCache(kv={0: entry})
    empty = KVCache()
    assert MixedRadixColCache().is_populated() is False
    assert MixedRadixColCache(bases=[3, 3], caches=[filled, empty]).is_populated() is False
    assert MixedRadixColCache(bases=[], caches=[filled, filled]).is_populated() is False
    assert MixedRadixColCache(bases=[3, 3], caches=[filled, filled]).is_populated() is True


def test_call_before_configure_raises():
    """Running inference on a manager that was never configured raises a clear error."""
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    with pytest.raises(RuntimeError, match="must be configured"):
        mgr(forward_fn=None, inputs=None)



def test_memory_budget_mb_is_the_batch_budget(monkeypatch):
    """The batch sizer uses exactly the configured memory_budget_mb."""
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    mgr.configure(device="cpu", use_amp=False, use_fa3=False, use_async=False, memory_budget_mb=512.0)
    mgr.exe_device = torch.device("mps")
    monkeypatch.setattr(mgr, "_to_exe_device", lambda tensor: tensor)
    budget_mb, batch_size = mgr.estimate_safe_batch_size(seq_len=10_000, include_inputs=True, in_dim=8)
    assert budget_mb == pytest.approx(512.0)


def test_offload_defaults_to_none_and_deprecates_auto():
    """Every stage defaults to no offloading; ``auto`` is the deprecated spelling of None."""
    config = InferenceConfig()
    for stage_config in (config.COL_CONFIG, config.ROW_CONFIG, config.ICL_CONFIG):
        assert stage_config.offload is None
    mgr = InferenceManager(enc_name="tf_col", out_dim=4)
    mgr.configure(device="cpu", use_amp=False, use_fa3=False, use_async=False)
    assert mgr.offload_mode is None
    with pytest.warns(DeprecationWarning, match="offload='auto' is deprecated"):
        assert MgrConfig(device="cuda", offload="auto").offload is None


def test_row_chunking_limits_rows_per_pass(monkeypatch):
    """With ``memory_profile="low"``, the row interaction gets column embeddings for a chunk of rows at most.

    Chunks follow the train/test split: the training rows come first, then the
    test rows. Checked for the forward pass without and with a cache.
    """
    model = TabICL().eval()
    X = torch.randn(1, 20, 5)
    y_train = torch.randint(0, 3, (1, 15)).float()
    forward = model.row_interactor.forward
    n_rows = []

    def record_rows(embeddings, **kwargs):
        n_rows.append(embeddings.shape[1])
        return forward(embeddings, **kwargs)

    monkeypatch.setattr(model.row_interactor, "forward", record_rows)
    monkeypatch.setattr(TabICL, "_derive_row_chunk_size", lambda self, X, cfg: 7)
    mgr = {"device": "cpu", "use_amp": False}
    config = InferenceConfig(COL_CONFIG=mgr, ROW_CONFIG=mgr, ICL_CONFIG=mgr)
    with torch.no_grad():
        model(X, y_train, inference_config=config, memory_profile="low")
        model.forward_with_cache(
            X_train=X[:, :15], y_train=y_train, X_test=X[:, 15:], inference_config=config, memory_profile="low"
        )

    # Training rows 15 in chunks 7, 7, 1; test rows 5 in one chunk; two passes.
    assert n_rows == [7, 7, 1, 5, 7, 7, 1, 5]


def test_derive_row_chunk_size_fits_both_passes():
    """The derived chunk is the tighter of the column-pass and row-pass limits and shrinks with the budget."""
    model = TabICL().eval()
    X = torch.randn(1, 50, 40)
    config = InferenceConfig()
    chunk = model._derive_row_chunk_size(X, config)
    assert chunk >= 1
    assert chunk >= X.shape[1]

    col = model.col_embedder
    S = X.shape[2] + col.reserve_cls_tokens
    g = col.feature_group_size if col.feature_group else 1
    target = config.ROW_CONFIG.memory_budget_mb
    expected = min(
        MemoryEstimator.estimate_max_seq_len(
            batch_size=1 * S, target_memory=target, enc_name="tf_col", include_inputs=True, in_dim=g
        ),
        max(
            1,
            MemoryEstimator.estimate_batch_size(
                seq_len=S, target_memory=target, enc_name="tf_row", include_inputs=True, in_dim=col.embed_dim
            )
            // 1,
        ),
    )
    assert chunk == expected

    smaller = model._derive_row_chunk_size(X, InferenceConfig(ROW_CONFIG={"memory_budget_mb": 128.0}))
    assert 1 <= smaller <= chunk


@pytest.mark.parametrize("device", DEVICES)
def test_row_chunking_with_feature_shuffles(device, monkeypatch):
    """Row chunking keeps the shortcut of models without feature grouping.

    Those embed the columns of the first table only and permute them for the
    other ensemble members.
    """
    skip_if_device_unusable(device)
    torch.manual_seed(0)
    model = TabICL(col_feature_group=False, zero_init=False).eval().to(device)
    shuffles = [[0, 1, 2, 3, 4], [4, 2, 0, 1, 3]]
    X = torch.randn(1, 20, 5, device=device)
    X = torch.cat([X[:, :, shuffle] for shuffle in shuffles])
    y_train = torch.randint(0, 3, (1, 15), device=device).float().expand(2, -1)

    monkeypatch.setattr(TabICL, "_derive_row_chunk_size", lambda self, X, cfg: 7)
    mgr = {"device": device, "use_amp": False}
    config = InferenceConfig(COL_CONFIG=mgr, ROW_CONFIG=mgr, ICL_CONFIG=mgr)
    with torch.no_grad():
        expected = model(X, y_train, feature_shuffles=shuffles, inference_config=config)
        out = model(X, y_train, feature_shuffles=shuffles, inference_config=config, memory_profile="low")

    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_row_chunking_matches_unchunked_above_max_classes(device, monkeypatch):
    """Chunked mixed-radix ensembling matches the unchunked path above ``max_classes``."""
    skip_if_device_unusable(device)
    torch.manual_seed(0)
    # ``zero_init=False`` gives the blocks non-identity weights, so the
    # comparison exercises the mixed-radix path.
    model = TabICL(zero_init=False).eval().to(device)
    n_classes = model.max_classes + 2
    X = torch.randn(1, 20, 5, device=device)
    y_train = (torch.arange(15) % n_classes).float()[None].to(device)

    monkeypatch.setattr(TabICL, "_derive_row_chunk_size", lambda self, X, cfg: 7)
    mgr = {"device": device, "use_amp": False}
    config = InferenceConfig(COL_CONFIG=mgr, ROW_CONFIG=mgr, ICL_CONFIG=mgr)
    with torch.no_grad():
        expected = model(X, y_train, inference_config=config)
        out = model(X, y_train, inference_config=config, memory_profile="low")

    torch.testing.assert_close(out, expected)


def test_row_chunking_falls_back_to_unchunked(monkeypatch):
    """``memory_profile="low"`` is ignored with ``embed_with_test=True``.

    The inducing points then attend to the test rows, so the rows cannot be
    embedded independently.
    """
    torch.manual_seed(0)
    model = TabICL(zero_init=False).eval()
    X = torch.randn(1, 20, 5)
    y_train = (torch.arange(15) % 3).float()[None]

    monkeypatch.setattr(TabICL, "_derive_row_chunk_size", lambda self, X, cfg: 7)
    mgr = {"device": "cpu", "use_amp": False}
    config = InferenceConfig(COL_CONFIG=mgr, ROW_CONFIG=mgr, ICL_CONFIG=mgr)
    with torch.no_grad():
        expected = model(X, y_train, embed_with_test=True, inference_config=config)
        out = model(X, y_train, embed_with_test=True, inference_config=config, memory_profile="low")

    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_row_chunking_offloads_all_rows_at_once(device, tmp_path, monkeypatch):
    """With row chunking, only the row representations of all rows are offloaded.

    The column embeddings and row representations of a chunk stay on the
    execution device.
    """
    skip_if_device_unusable(device)
    torch.manual_seed(0)
    model = TabICL().eval().to(device)
    X = torch.randn(1, 20, 5, device=device)
    y_train = torch.randint(0, 3, (1, 15), device=device).float()

    monkeypatch.setattr(TabICL, "_derive_row_chunk_size", lambda self, X, cfg: 7)
    mgr = {"device": device, "use_amp": False}
    disk = {**mgr, "offload": "disk", "disk_offload_dir": str(tmp_path), "disk_cleanup": False}
    config = InferenceConfig(COL_CONFIG=disk, ROW_CONFIG=disk, ICL_CONFIG=mgr)
    with torch.no_grad():
        model(X, y_train, inference_config=config, memory_profile="low")

    # One memory-mapped file for the four chunks
    assert len(list(tmp_path.iterdir())) == 1


def test_memory_profile_is_validated():
    """The model inference entry points accept ``memory_profile="normal"`` or ``"low"`` only."""
    model = TabICL().eval()
    X = torch.randn(1, 2, 3)
    y_train = torch.zeros(1, 1)
    with pytest.raises(ValueError, match="memory_profile"):
        model(X, y_train, memory_profile="fast")
