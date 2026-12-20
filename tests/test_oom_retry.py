import os
import subprocess
import sys
from collections import OrderedDict

import pytest
import torch

from tabicl._model.inference import InferenceManager, _is_oom_error
from tabicl._model.kv_cache import KVCache
from tabicl._model.tabicl import TabICL
from tests.torch_devices_helpers import skip_if_device_unusable


def test_icl_predictions_leave_their_input_unchanged():
    """ICL must not add the labels into row representations in-place.

    When a forward pass raises ``torch.OutOfMemoryError``, ``InferenceManager`` halves
    the batch size and runs the forward function again on the same inputs, so the
    forward function must leave its inputs unchanged.

    Non-regression test for https://github.com/soda-inria/tabicl/pull/185.
    """
    icl = TabICL().eval().icl_predictor
    torch.manual_seed(0)
    R = torch.randn(2, 20, icl.decoder[0].in_features)
    y_train = torch.randint(0, 2, (2, 15))
    R_before = R.clone()

    with torch.no_grad():
        icl._icl_predictions(R, y_train)
        icl._icl_predictions_with_cache(R, KVCache(), y_train=y_train, store_cache=True)
    assert torch.equal(R, R_before)


@pytest.mark.parametrize("device", ["cuda", "xpu", "mps"])
def test_oom_in_single_batch_retries_with_smaller_batches(device):
    """An OOM when all inputs fit in one batch is retried with half the batch size.

    Non-regression test for https://github.com/soda-inria/tabicl/pull/179.
    """
    skip_if_device_unusable(device)
    mgr = InferenceManager(enc_name="tf_icl", out_dim=3)
    mgr.configure(device=device)
    batch_sizes = []

    def forward(x):
        batch_sizes.append(x.shape[0])
        if len(batch_sizes) == 1:
            raise torch.OutOfMemoryError("simulated")
        return x * 2

    x = torch.randn(4, 8, 3, device=device)
    out = mgr(forward, OrderedDict(x=x))
    assert batch_sizes == [4, 2, 2]
    assert torch.equal(out, x * 2)


# What torch raises on MPS when the allocator is exhausted: a plain RuntimeError, not
# torch.OutOfMemoryError (checked with torch 2.15).
MPS_OOM_MESSAGE = (
    "MPS backend out of memory (MPS allocated: 1.12 GiB, other allocations: 400.00 KiB, "
    "max allowed: 969.93 MiB). Tried to allocate 1.38 MiB on shared pool."
)


@pytest.mark.parametrize(
    "exc, expected",
    [
        (torch.OutOfMemoryError("CUDA out of memory."), True),
        (RuntimeError(MPS_OOM_MESSAGE), True),
        (RuntimeError("shape mismatch"), False),
        (ValueError("out of memory"), False),
    ],
)
def test_is_oom_error(exc, expected):
    """MPS reports OOM as a RuntimeError, which must count as an OOM too."""
    assert _is_oom_error(exc) is expected


@pytest.mark.parametrize("n_batches_before_oom", [0, 1])
def test_mps_runtime_error_oom_retries_with_smaller_batches(n_batches_before_oom):
    """An MPS OOM, raised as RuntimeError, is retried with half the batch size.

    ``n_batches_before_oom=0`` covers the single-batch path, ``1`` the batched loop.
    """
    skip_if_device_unusable("mps")
    mgr = InferenceManager(enc_name="tf_icl", out_dim=3)
    mgr.configure(device="mps")
    calls = []

    def forward(x):
        calls.append(x.shape[0])
        if len(calls) == n_batches_before_oom + 1:
            raise RuntimeError(MPS_OOM_MESSAGE)
        return x * 2

    x = torch.randn(4, 8, 3, device="mps")
    if n_batches_before_oom:
        # Force the batched loop by pretending only 2 rows fit.
        mgr.estimate_safe_batch_size = lambda *a, **k: (1024.0, 2)
    out = mgr(forward, OrderedDict(x=x))
    assert len(calls) > n_batches_before_oom + 1
    assert torch.equal(out, x * 2)


def test_non_oom_runtime_error_is_not_retried():
    """A RuntimeError that is not an OOM propagates instead of being retried."""
    skip_if_device_unusable("mps")
    mgr = InferenceManager(enc_name="tf_icl", out_dim=3)
    mgr.configure(device="mps")
    calls = []

    def forward(x):
        calls.append(x.shape[0])
        raise RuntimeError("shape mismatch")

    with pytest.raises(RuntimeError, match="shape mismatch"):
        mgr(forward, OrderedDict(x=torch.randn(4, 8, 3, device="mps")))
    assert calls == [4]


_REAL_MPS_OOM_SCRIPT = """
from collections import OrderedDict
import torch
from tabicl._model.inference import InferenceManager

mgr = InferenceManager(enc_name="tf_icl", out_dim=3)
mgr.configure(device="mps")
calls = []

def forward(x):
    calls.append(x.shape[0])
    # ~128 MiB of float32 per row: 8 rows need ~1 GiB, above the ~0.6 GiB cap.
    tmp = torch.ones(x.shape[0], 32 * 1024 * 1024, device="mps")
    return x * 2 + tmp.sum(dim=1).view(-1, 1, 1) * 0

x = torch.randn(8, 4, 3, device="mps")
out = mgr(forward, OrderedDict(x=x))
assert torch.equal(out, x * 2), "wrong output"
assert calls[0] == 8 and len(calls) > 1, calls
print("OK", calls)
"""


def test_real_mps_oom_is_retried_with_smaller_batches():
    """A real allocator OOM on MPS (capped via the watermark env var) is recovered from.

    Runs in a subprocess because the watermark is read when MPS initializes.
    """
    skip_if_device_unusable("mps")
    env = {
        **os.environ,
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.05",
        "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.05",
    }
    result = subprocess.run(
        [sys.executable, "-c", _REAL_MPS_OOM_SCRIPT], env=env, capture_output=True, text=True, timeout=300, check=False
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "OK" in result.stdout
