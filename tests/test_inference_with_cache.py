import numpy as np
import pytest
import torch
from sklearn.datasets import make_classification, make_regression

from tabicl import TabICLClassifier, TabICLRegressor
from tabicl._model.inference_config import InferenceConfig
from tabicl._model.kv_cache import KVCache, KVCacheEntry, TabICLCache
from tabicl._model.tabicl import TabICL
from tests.torch_devices_helpers import DEVICES, skip_if_device_unusable


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kv_cache, chunking", [("kv", {}), ("repr", {}), ("kv", {"memory_profile": "low"})])
def test_classifier_kv_cache(device, kv_cache, chunking, monkeypatch):
    """Predictions with kv cache, with and without row chunking, should match predictions without cache."""
    skip_if_device_unusable(device)
    monkeypatch.setattr(TabICL, "_derive_row_chunk_size", lambda self, X, cfg: 7)
    X, y = make_classification(n_samples=50, n_features=5, random_state=42)
    X_train, X_test = X[:40], X[40:]
    y_train = y[:40]
    clf = TabICLClassifier(n_estimators=2, device=device)
    clf.fit(X_train, y_train)
    pred_no_cache = clf.predict_proba(X_test)

    clf_cached = TabICLClassifier(n_estimators=2, device=device, kv_cache=kv_cache, **chunking)
    clf_cached.fit(X_train, y_train)
    pred_cached = clf_cached.predict_proba(X_test)

    np.testing.assert_allclose(pred_no_cache, pred_cached, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kv_cache", ["kv", "repr"])
def test_regression_kv_cache(device, kv_cache):
    """Predictions with kv cache should match predictions without cache."""
    skip_if_device_unusable(device)
    X, y = make_regression(n_samples=50, n_features=5, random_state=42)
    X_train, X_test = X[:40], X[40:]
    y_train = y[:40]
    reg = TabICLRegressor(n_estimators=2, device=device)
    reg.fit(X_train, y_train)
    pred_no_cache = reg.predict(X_test)

    reg_cached = TabICLRegressor(n_estimators=2, device=device, kv_cache=kv_cache)
    reg_cached.fit(X_train, y_train)
    pred_cached = reg_cached.predict(X_test)

    # Relaxed tolerance: kv cache changes float32 computation order
    np.testing.assert_allclose(pred_no_cache, pred_cached, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", ["mps", "xpu", "cuda"])
def test_repr_cache_from_offloaded_representations(device):
    """Storing "repr" cache works when the row representations are offloaded to CPU.

    Non-regression test for https://github.com/soda-inria/tabicl/pull/181.
    """
    skip_if_device_unusable(device)
    torch.manual_seed(0)
    model = TabICL().eval().to(device)
    X_train = torch.randn(1, 20, 5, device=device)
    y_train = torch.randint(0, 3, (1, 20), device=device).float()
    X_test = torch.randn(1, 10, 5, device=device)

    mgr = {"device": device, "use_amp": False}
    config = InferenceConfig(COL_CONFIG=mgr, ROW_CONFIG={**mgr, "offload": "cpu"}, ICL_CONFIG=mgr)
    with torch.no_grad():
        out = model.forward_with_cache(
            X_train=X_train, y_train=y_train, X_test=X_test, cache_mode="repr", inference_config=config
        )

    assert torch.isfinite(out).all()


def test_cache_concat_empties_its_inputs():
    """``TabICLCache.concat`` removes the keys and values from the caches it merges.

    Otherwise the cache is held twice until the merge is done.

    Non-regression test for https://github.com/soda-inria/tabicl/pull/203.
    """
    torch.manual_seed(0)
    key, value = torch.randn(2, 1, 8, 20, 64)
    cache = TabICLCache(
        col_cache=KVCache(kv={0: KVCacheEntry(key=key, value=value)}),
        icl_cache=KVCache(kv={0: KVCacheEntry(key=key, value=value)}),
    )

    merged = TabICLCache.concat([cache])

    assert torch.equal(merged.col_cache.kv[0].key, key)
    assert torch.equal(merged.icl_cache.kv[0].key, key)
    assert cache.col_cache.kv == {}
    assert cache.icl_cache.kv == {}


@pytest.mark.parametrize("device", ["mps", "xpu", "cuda"])
def test_kv_cache_stored_in_several_batches(device):
    """A KV cache stored in several batches gives the same predictions as one stored in a single batch.

    Two tables are needed to split in-context learning. On CPU a forward pass is never split.
    """
    skip_if_device_unusable(device)
    torch.manual_seed(0)
    model = TabICL().eval().to(device)
    X_train = torch.randn(2, 20, 5, device=device)
    y_train = torch.randint(0, 3, (2, 20), device=device).float()
    X_test = torch.randn(2, 10, 5, device=device)

    mgr = {"device": device, "use_amp": False}
    one_batch = InferenceConfig(COL_CONFIG=mgr, ROW_CONFIG=mgr, ICL_CONFIG=mgr)
    split = {**mgr, "safety_factor": 0.0}  # one element per batch
    several_batches = InferenceConfig(COL_CONFIG=split, ROW_CONFIG=mgr, ICL_CONFIG=split)
    with torch.no_grad():
        model.forward_with_cache(X_train=X_train, y_train=y_train, inference_config=one_batch)
        expected = model.forward_with_cache(X_test=X_test, cache=model._cache, inference_config=one_batch)
        model.forward_with_cache(X_train=X_train, y_train=y_train, inference_config=several_batches)
        out = model.forward_with_cache(X_test=X_test, cache=model._cache, inference_config=one_batch)

    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
