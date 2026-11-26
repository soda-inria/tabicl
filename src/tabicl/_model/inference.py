from __future__ import annotations

import os
import uuid
import math
import shutil
import psutil
import warnings
import weakref
import itertools
from contextlib import contextmanager
from enum import Enum, auto
from dataclasses import dataclass
from collections import OrderedDict
from typing import List, Tuple, Dict, Callable, Iterator, Literal, Optional, Any, Union

import numpy as np
from tqdm.auto import tqdm

import torch
from torch import Tensor

from .kv_cache import KVCache
from .attention import flash_attn3_toggle
from ._cgroup_memory import _cgroup_memory_headroom
from .._torch_devices import device_uses_unified_host_memory, resolve_torch_device


# torch.OutOfMemoryError only exists from torch 2.4; earlier versions name it torch.cuda.OutOfMemoryError.
_OutOfMemoryError = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


# Fixed base of the auto-batching memory budget, in MB. Accelerator batch sizing targets
# ``_BASE_BUDGET_MB + memory_fraction * total_device_memory``. Deliberately not configurable.
_BASE_BUDGET_MB = 1024.0

# Process-wide cache of total device memory in MB, keyed by execution device. Total memory
# is a static property of the device, so a full prediction -- one ``InferenceManager`` per
# stage, each calling ``configure()`` -- queries each device's backend exactly once. A
# different device is a different key; re-configuring the same device keeps the entry.
_TOTAL_DEVICE_MEM_MB: Dict[Tuple[str, int], float] = {}


def _device_cache_key(device: torch.device) -> Tuple[str, int]:
    """Key a device by backend type and a concrete index, for the total-memory cache.

    Follows ``devices_match``: an unindexed accelerator device means index 0, and the
    backend total-memory APIs read the current/default device for it, so ``cuda`` and
    ``cuda:0`` must share one entry while ``cuda:1`` gets its own.
    """
    return device.type, device.index if device.index is not None else 0


def devices_match(a: torch.device, b: torch.device) -> bool:
    """Return whether two devices refer to the same backend placement.

    ``torch.device("cuda")`` (index ``None``) matches ``cuda:0``, and likewise
    for MPS/XPU. When both sides carry an explicit index they must agree.
    """
    if a.type != b.type:
        return False
    if a.index is None or b.index is None:
        return True
    return a.index == b.index


class MemoryEstimator:
    """Estimates peak activation memory requirements for different attention-based components.

    Peak inference memory refers to the maximum amount of memory (typically GPU memory) used during
    the inference phase of a model. This is the highest memory consumption observed at any point.

    The coefficients and intercepts for each component are derived through memory profiling and regression:

    1. Collect memory usage data by running models with different batch sizes and sequence lengths
    2. Fit a polynomial regression:

       .. math::

           c_1 \\cdot \\text{batch\\_size} + c_2 \\cdot \\text{seq\\_len}
           + c_3 \\cdot (\\text{batch\\_size} \\times \\text{seq\\_len}) + \\text{intercept}

    3. Use the fitted coefficients to estimate memory for new batch sizes and sequence lengths

    Memory profiling was conducted using float32 without automatic mixed precision (AMP).
    When using AMP, actual memory usage will be lower than the estimates provided by this class.
    """

    # Coefficients and intercepts for memory estimation (from profiling)
    coefficients: Dict[str, list] = {
        "tf_col": [1.456149314e-01, 1.94081457e-05, 4.88223400e-03],
        "tf_row": [-2.06831848e-05, 2.27205969e-04, 5.37117114e-03],
        "tf_icl": [-4.03932756e-02, 5.42811085e-07, 1.95312473e-02],
    }
    intercepts: Dict[str, float] = {
        "tf_col": 142.91294659096457,
        "tf_row": 138.53653545318957,
        "tf_icl": 142.84243874417552,
    }

    @staticmethod
    def estimate_peak_mem(
        batch_size: int,
        seq_len: int,
        enc_name: str,
        include_inputs: bool = True,
        in_dim: Optional[int] = None,
    ) -> float:
        """Estimate peak memory usage for a given component with specified batch size and sequence length.

        Parameters
        ----------
        batch_size : int
            Batch size for inference.

        seq_len : int
            Sequence length for inference.

        enc_name : str
            Model encoder name to estimate memory for. One of:
            - ``"tf_col"``: Column embedding encoder
            - ``"tf_row"``: Row interaction encoder
            - ``"tf_icl"``: In-context learning encoder

        include_inputs : bool, default=True
            Whether to include memory usage for input tensors.

        in_dim : Optional[int], default=None
            Model dimension for the encoder.

        Returns
        -------
        float
            Estimated peak memory usage in MB for the specified encoder.
        """
        coefs = MemoryEstimator.coefficients[enc_name]
        inter = MemoryEstimator.intercepts[enc_name]
        peak_activation_mem = coefs[0] * batch_size + coefs[1] * seq_len + coefs[2] * batch_size * seq_len + inter

        if include_inputs:
            assert in_dim is not None, "Input dimension must be provided for input memory estimation"
            bytes_per_element = 4  # float32
            n_elements = batch_size * seq_len * in_dim
            mem_inputs = n_elements * bytes_per_element / (1024**2)
            peak_activation_mem += mem_inputs

        return peak_activation_mem

    @staticmethod
    def estimate_batch_size(
        seq_len: int,
        target_memory: float,
        enc_name: str,
        include_inputs: bool = True,
        in_dim: Optional[int] = None,
    ) -> int:
        """Estimate the batch size that fits within the target memory budget.

        The memory model from ``estimate_peak_mem`` is linear in ``bs``:

        .. math::

            \\text{mem} = c_1 \\cdot bs + c_2 \\cdot seq + c_3 \\cdot bs \\cdot seq + \\text{intercept}

        When ``include_inputs=True``, an additional input-memory term is added:

        .. math::

            \\text{mem} \\mathrel{+}= bs \\cdot seq \\cdot \\text{in\\_dim} \\cdot 4 / 1024^2

        Solving for ``bs`` gives:

        .. math::

            bs = \\frac{\\text{target} - c_2 \\cdot seq - \\text{intercept}}
                      {c_1 + c_3 \\cdot seq + seq \\cdot \\text{in\\_dim} \\cdot 4 / 1024^2}

        Parameters
        ----------
        seq_len : int
            Sequence length for inference.

        target_memory : float
            Target memory usage in MB.

        enc_name : str
            Model encoder name to estimate memory for.

        include_inputs : bool, default=True
            Whether to include memory usage for input tensors.

        in_dim : Optional[int], default=None
            Model dimension for the encoder.

        Returns
        -------
        int
            Estimated batch size that fits within target memory constraints.
        """
        if target_memory <= 0:
            return 1
        coefs = MemoryEstimator.coefficients[enc_name]
        intercept = MemoryEstimator.intercepts[enc_name]

        numerator = target_memory - coefs[1] * seq_len - intercept
        denominator = coefs[0] + coefs[2] * seq_len
        if include_inputs and in_dim is not None:
            denominator += seq_len * in_dim * 4 / (1024**2)

        if denominator <= 0:
            return 1

        return max(1, int(numerator / denominator))


class OffloadMode(Enum):
    """Offload mode for intermediate results."""

    GPU = auto()  # Keep everything on GPU (fastest if it fits)
    CPU = auto()  # Offload to CPU pinned memory
    DISK = auto()  # Offload to disk via memory-mapped files
    AUTO = auto()  # Automatically choose based on available memory


@dataclass
class OffloadReason:
    """Structured reason for offload mode resolution."""

    key: str
    detail: Optional[str] = None

    def __str__(self):
        return f"{self.key}: {self.detail}" if self.detail else self.key


@dataclass
class OffloadConfig:
    """Configuration for offloading behavior."""

    mode: OffloadMode = OffloadMode.AUTO

    # Thresholds for AUTO mode
    auto_offload_threshold: float = 0.5  # Offload if output > this fraction of the memory budget
    cpu_safety_factor: float = 0.85  # Safety margin for CPU memory
    disk_safety_factor: float = 0.95  # Safety margin for disk space

    # CPU options
    max_pinned_memory_mb: float = 32768.0  # Max pinned memory (32GB default), use regular memory above this

    # Disk options
    disk_offload_dir: Optional[str] = None  # Directory for memory-mapped files
    disk_min_free_mb: float = 1024.0  # Minimum free disk space to maintain
    disk_flush_mb: float = 2048.0  # Flush memmap after writing this many MB
    disk_cleanup: bool = True  # Auto-cleanup disk files via weakref
    disk_file_prefix: str = ""  # Prefix for disk files
    disk_dtype: Optional[torch.dtype] = None  # Override dtype for disk storage

    # Async options
    use_async: bool = True  # Use async D2H copy
    async_depth: int = 4  # Number of pending async copies before blocking


class PinnedBufferPool:
    """Pool of pinned CPU memory buffers for efficient GPU-to-CPU transfers.

    Pinned (page-locked) memory enables faster async GPU-to-CPU data transfers
    by allowing the GPU to directly access the CPU memory without involving
    the CPU. This class maintains a pool of such buffers to avoid the overhead
    of repeated allocation and deallocation.

    The pool is organized by (shape, dtype) pairs, allowing efficient reuse
    of buffers with matching dimensions.

    Parameters
    ----------
    max_buffers_per_shape : int, default=4
        Maximum number of buffers to keep pooled for each unique (shape, dtype)
        combination. Higher values use more memory but reduce allocation frequency.

    Notes
    -----
    - Pinned memory locks physical RAM and cannot be swapped to disk
    - For very large tensors, consider using non-pinned memory to avoid
      exhausting physical memory
    - Buffers are automatically returned to the pool after use via `put()`
    """

    def __init__(self, max_buffers_per_shape: int = 4):
        self._pool: Dict[Tuple[Tuple[int, ...], torch.dtype], List[Tensor]] = {}
        self._max_per_shape = max_buffers_per_shape

    def get(self, shape: Tuple[int, ...], dtype: torch.dtype) -> Tensor:
        """Get a pinned buffer, creating one if necessary."""
        key = (shape, dtype)
        pool = self._pool.get(key)
        if pool:
            return pool.pop()
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)

    def put(self, buf: Tensor) -> None:
        """Return a buffer to the pool for reuse."""
        if not buf.is_pinned():
            return  # Don't pool non-pinned buffers
        key = (tuple(buf.shape), buf.dtype)
        pool = self._pool.setdefault(key, [])
        if len(pool) < self._max_per_shape:
            pool.append(buf)

    def clear(self) -> None:
        """Clear all pooled buffers."""
        self._pool.clear()


class DiskTensor:
    """A tensor backed by a memory-mapped file on disk.

    Uses numpy memmap for storage and provides a torch tensor view
    for seamless integration with PyTorch operations. This enables
    storing tensors larger than available RAM by using disk space.

    Memory-mapped files allow efficient random access to large files
    without loading them entirely into memory. The operating system
    handles paging data between disk and memory as needed.

    Parameters
    ----------
    shape : Tuple[int, ...]
        Shape of the tensor.

    dtype : torch.dtype
        Data type of the tensor.

    path : str
        Path to the memory-mapped file.

    cleanup : bool
        Whether to delete the file when this object is garbage collected.
    """

    def __init__(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        path: str,
        cleanup: bool = True,
    ):
        self.shape = shape
        self.dtype = dtype
        self.path = path
        self._cleanup = cleanup

        # Handle dtype mapping (numpy doesn't support bfloat16)
        self._storage_dtype, self._np_dtype, self._needs_view = self._resolve_dtype(dtype)

        # Create the memory-mapped file
        os.makedirs(os.path.dirname(path), exist_ok=True)
        nbytes = int(np.dtype(self._np_dtype).itemsize * math.prod(shape))

        # Pre-allocate file
        with open(path, "wb") as f:
            f.truncate(nbytes)

        # Create memmap and torch view
        self._memmap = np.memmap(path, mode="r+", dtype=self._np_dtype, shape=shape)
        self._tensor = torch.from_numpy(self._memmap)

        if self._needs_view:
            # View as the target dtype (e.g., bfloat16)
            self._tensor = self._tensor.view(dtype)

        # Setup cleanup finalizer
        if cleanup:
            self._finalizer = weakref.finalize(self, self._cleanup_file, path)

    @staticmethod
    def _resolve_dtype(dtype: torch.dtype) -> Tuple[torch.dtype, np.dtype, bool]:
        """Resolve torch dtype to numpy dtype for storage."""
        if dtype == torch.bfloat16:
            # Store as uint16, view as bfloat16
            return torch.uint16, np.uint16, True
        elif dtype == torch.float16:
            return torch.float16, np.float16, False
        elif dtype == torch.float32:
            return torch.float32, np.float32, False
        elif dtype == torch.float64:
            return torch.float64, np.float64, False
        elif dtype == torch.int32:
            return torch.int32, np.int32, False
        elif dtype == torch.int64:
            return torch.int64, np.int64, False
        else:
            # Default to float32
            return torch.float32, np.float32, False

    @staticmethod
    def _cleanup_file(path: str) -> None:
        """Cleanup function called by weakref.finalize."""
        try:
            os.remove(path)
        except (FileNotFoundError, OSError):
            pass

    @property
    def tensor(self) -> Tensor:
        """Get the torch tensor view of this disk tensor."""
        return self._tensor

    def __getitem__(self, indices) -> Tensor:
        """Index into the tensor."""
        return self._tensor[indices]

    def __setitem__(self, indices, value: Tensor) -> None:
        """Write to the tensor (automatically persists to disk)."""
        if not value.is_cpu:
            value = value.cpu()
        self._tensor[indices] = value

    def flush(self) -> None:
        """Flush changes to disk."""
        self._memmap.flush()

    @property
    def nbytes(self) -> int:
        """Return total size in bytes."""
        return self._memmap.nbytes


class AsyncCopyManager:
    """Manages asynchronous device-to-CPU copies using backend streams.

    Uses a dedicated backend stream (when available) for device-to-host (D2H)
    transfers, allowing device computation to overlap with data movement.
    The workflow is:

    1. Device tensor is copied to a pinned buffer on the copy stream
    2. An event is recorded to track completion
    3. When the event completes, data is written to final target (CPU/disk)
    4. The pinned buffer is returned to the pool for reuse

    Parameters
    ----------
    device : torch.device
        The execution device to use for transfers.

    max_pending : int, default=4
        Maximum number of pending async copies before blocking. Higher values
        increase memory usage but can improve throughput by hiding latency.

    buffer_pool : PinnedBufferPool, optional
        Pool of pinned memory buffers to use. If None, a new pool is created.

    Notes
    -----
    - Uses async copy when backend stream/event APIs are available
    - Falls back to sync copy for backends without async stream support
    - Pending copies are automatically drained when max_pending is reached
    - Call ``drain_all()`` to ensure all copies complete before using the data
    """

    def __init__(self, device: torch.device, max_pending: int = 4, buffer_pool: Optional[PinnedBufferPool] = None):
        self.device = device
        self.max_pending = max_pending
        self.buffer_pool = buffer_pool or PinnedBufferPool(max_buffers_per_shape=8)

        backend_name = getattr(device, "type", None)
        self._backend_api = getattr(torch, backend_name, None) if backend_name is not None else None

        is_available = getattr(self._backend_api, "is_available", None)
        backend_available = callable(is_available) and is_available() if self._backend_api is not None else False

        # Create dedicated copy stream when backend exposes stream/event primitives.
        self._copy_stream: Optional[Any] = None
        stream_ctor = getattr(self._backend_api, "Stream", None)
        if backend_available and callable(stream_ctor):
            try:
                self._copy_stream = stream_ctor(device=device)
            except Exception:
                self._copy_stream = None

        # Pending copies: (pinned_buffer, target, indices, event)
        self._pending: List[Tuple[Tensor, Any, tuple, Optional[Any]]] = []
        self._bytes_written: float = 0.0  # Track bytes in MB for flush control
        self._warned_sync_fallback = False

    def _warn_sync_fallback(self, reason: str) -> None:
        """Warn once per manager when async copy is unavailable for this backend.

        MPS has no stream/event D2H APIs, so the sync fallback is expected and
        stays silent there. Unexpected backends still warn once.
        """
        if self._warned_sync_fallback:
            return

        if self.device.type == "mps":
            return

        warnings.warn(
            f"AsyncCopyManager falling back to synchronous copy on backend '{self.device.type}': {reason}.",
            RuntimeWarning,
            stacklevel=3,
        )
        self._warned_sync_fallback = True

    def _sync_copy(
        self,
        device_tensor: Tensor,
        target: Union[Tensor, DiskTensor],
        indices: tuple,
        reason: Optional[str] = None,
    ) -> None:
        """Fallback synchronous copy path used when async primitives are unavailable."""
        if reason is not None:
            self._warn_sync_fallback(reason)
        target[indices] = device_tensor.cpu()
        self._bytes_written += device_tensor.numel() * device_tensor.element_size() / (1024 * 1024)

    def submit_copy(
        self,
        device_tensor: Tensor,
        target: Union[Tensor, DiskTensor],
        indices: tuple,
    ) -> None:
        """Submit an async copy from the execution device to target storage.

        Parameters
        ----------
        device_tensor : Tensor
            Source tensor on the execution device.

        target : Union[Tensor, DiskTensor]
            Target storage (CPU tensor or disk tensor).

        indices : tuple
            Indices where to write in the target.
        """
        if self._copy_stream is None:
            self._sync_copy(device_tensor, target, indices, reason="backend does not provide async stream support")
            return

        current_stream_fn = getattr(self._backend_api, "current_stream", None)
        stream_ctx_fn = getattr(self._backend_api, "stream", None)
        event_ctor = getattr(self._backend_api, "Event", None)
        if (
            not callable(current_stream_fn)
            or not callable(stream_ctx_fn)
            or not callable(event_ctor)
            or not hasattr(device_tensor, "record_stream")
        ):
            self._sync_copy(
                device_tensor,
                target,
                indices,
                reason="backend does not provide full async stream/event primitives",
            )
            return

        # Get a pinned buffer
        pinned_buf = self.buffer_pool.get(tuple(device_tensor.shape), device_tensor.dtype)

        # Capture compute stream before switching context
        compute_stream = current_stream_fn(device=self.device)

        # Tell the caching allocator that copy_stream is also using device_tensor's memory,
        # so it won't be reclaimed until the copy completes.
        device_tensor.record_stream(self._copy_stream)

        # Async copy device -> pinned buffer on dedicated stream
        with stream_ctx_fn(self._copy_stream):
            # Wait for compute stream to finish producing device_tensor
            self._copy_stream.wait_stream(compute_stream)
            pinned_buf.copy_(device_tensor, non_blocking=True)
            event = event_ctor()
            event.record(self._copy_stream)

        self._pending.append((pinned_buf, target, indices, event))

        # Drain if too many pending
        while len(self._pending) >= self.max_pending:
            self._drain_one()

    def _drain_one(self) -> float:
        """Complete one pending copy, return bytes written in MB."""
        if not self._pending:
            return 0.0

        pinned_buf, target, indices, event = self._pending.pop(0)
        if event is not None:
            event.synchronize()

        target[indices] = pinned_buf

        bytes_mb = pinned_buf.numel() * pinned_buf.element_size() / (1024 * 1024)
        self._bytes_written += bytes_mb

        # Return buffer to pool
        self.buffer_pool.put(pinned_buf)

        return bytes_mb

    def drain_all(self) -> float:
        """Complete all pending copies, return total bytes written in MB."""
        while self._pending:
            self._drain_one()
        return self._bytes_written

    def get_bytes_written(self) -> float:
        """Get total bytes written so far in MB."""
        return self._bytes_written

    def reset_bytes_counter(self) -> None:
        """Reset the bytes written counter."""
        self._bytes_written = 0.0

    def clear(self) -> None:
        """Clear pending copies without completing them."""
        self._pending.clear()


class InferenceManager:
    """Manages memory-efficient model inference by automatically batching inputs.

    Key Features
    ------------
    1. Automatic Batch Size Estimation: Estimates safe batch sizes against a
       device memory budget (1024 MB plus a fraction of total device memory) using
       pre-computed memory coefficients from profiling.

    2. Multi-dimensional Batching: Splits large inputs into smaller batches
       across multiple batch dimensions, processing them sequentially.

    3. Flexible Offloading: Supports three storage backends for outputs:
       - GPU: Keep everything in GPU memory (fastest, but limited by VRAM)
       - CPU: Offload to CPU memory with optional pinned memory for faster transfers
       - Disk: Offload to memory-mapped files for unlimited capacity

    4. OOM Recovery: Automatically reduces batch size when out-of-memory errors
       occur, halving it down to a single element; running out of memory at one
       element raises, since nothing smaller can be tried.

    5. Async Data Transfer: Uses backend stream/event primitives for
       overlapping computation with device-to-CPU data movement when available.

    6. Result Merging: Combines outputs from multiple batches into a single
       contiguous tensor.

    Offloading Modes
    ----------------
    - ``"gpu"``: Keep output on GPU. Fastest option if the output fits in VRAM.
    - ``"cpu"``: Offload to CPU memory. Uses pinned memory for outputs smaller than
      ``max_pinned_memory_mb``, otherwise uses regular (swappable) memory.
    - ``"disk"``: Offload to memory-mapped files. Lowest memory footprint, useful
      for very large outputs that exceed both GPU and CPU memory.
    - ``"auto"``: Automatically choose based on available memory. Prefers GPU if
      output fits, then CPU, then disk.

    Parameters
    ----------
    enc_name : str
        Name of encoder for memory estimation. This determines which set of
        pre-computed memory coefficients to use. One of:
        - ``"tf_col"``: Column embedding encoder
        - ``"tf_row"``: Row interaction encoder
        - ``"tf_icl"``: In-context learning encoder

    out_dim : int
        Output dimension of the model. Used for pre-allocating output tensors
        with the correct shape.

    out_no_seq : bool, default=False
        Whether to remove the sequence dimension from output tensor. If True,
        output shape will be ``(..., out_dim)`` instead of ``(..., seq_len, out_dim)``.
    """

    def __init__(self, enc_name: str, out_dim: int, out_no_seq: bool = False):
        self.enc_name = enc_name
        self.out_dim = out_dim
        self.out_no_seq = out_no_seq
        self._is_configured = False

        # Internal state
        self._buffer_pool: Optional[PinnedBufferPool] = None
        self._disk_finalizers: List[weakref.finalize] = []

    def configure(
        self,
        memory_fraction: float = 0.10,
        unified_memory_safety_factor: float = 0.5,
        offload: Union[bool, Literal["auto", "gpu", "cpu", "disk"], OffloadMode] = "auto",
        auto_offload_threshold: float = 0.5,
        device: Optional[Union[str, torch.device]] = None,
        use_amp: bool = True,
        use_fa3: bool = True,
        verbose: bool = False,
        # Disk options
        disk_offload_dir: Optional[str] = None,
        disk_min_free_mb: float = 1024.0,
        disk_flush_mb: float = 8192.0,
        disk_cleanup: bool = True,
        disk_file_prefix: str = "",
        disk_dtype: Optional[torch.dtype] = None,
        # CPU options
        cpu_safety_factor: float = 0.85,
        disk_safety_factor: float = 0.95,
        max_pinned_memory_mb: float = 32768.0,  # 32GB
        # Async options
        use_async: bool = True,
        async_depth: int = 4,
    ):
        """Configure inference parameters. Must be called before using InferenceManager.

        Parameters
        ----------
        memory_fraction : float, default=0.10
            Fraction of the device's **total** memory that is added to a fixed 1024 MB base
            to form the auto-batching memory budget (``1024 MB + memory_fraction * total``).
            The budget is a static property of the device: it is not compared against the
            free memory left at prediction time. Larger values use more of the device and
            leave less headroom for other allocations; a value that overshoots is caught by
            the out-of-memory retry, which halves the batch size.

        unified_memory_safety_factor : float, default=0.5
            Fraction (0-1) of the available host RAM that device allocations may
            use on devices that share memory with the host (integrated GPUs, MPS).

        offload : Union[bool, str, OffloadMode], default="auto"
            Where to store output tensors during inference:

            - ``"gpu"`` or ``False``: Keep on GPU. Fastest but limited by VRAM.
            - ``"cpu"`` or ``True``: Offload to CPU memory. Uses pinned memory for
              faster transfers if output size <= ``max_pinned_memory_mb``.
            - ``"disk"``: Offload to memory-mapped files. Supports outputs larger than RAM.
            - ``"auto"``: Automatically choose based on available memory. Uses
              ``auto_offload_threshold`` to decide when to offload from GPU.

        auto_offload_threshold : float, default=0.5
            Share of the auto-batching memory budget (0-1) that an output may occupy
            while staying on the device. Only used when ``offload="auto"``. Outputs
            larger than this fraction of ``1024 MB + memory_fraction * total device
            memory`` are offloaded to CPU or disk.

        device : Optional[str or torch.device], default=None
            Device to use for computation. If None, defaults to CUDA if available,
            otherwise XPU, then MPS, and falls back to CPU.

        use_amp : bool, default=True
            Whether to use automatic mixed precision (AMP) during inference.
            AMP can significantly reduce memory usage and improve performance.

        use_fa3 : bool, default=True
            Whether to use Flash Attention 3 during inference. FA3 can improve
            performance for large sequences but may be slower for small datasets.
            Only effective when the flash_attn_interface package is installed.

        verbose : bool, default=False
            Whether to show progress bars and detailed logging information
            during inference.

        disk_offload_dir : Optional[str], default=None
            Directory for disk offloading (memory-mapped files). If None,
            disk offloading is disabled. When CPU memory is insufficient and
            ``disk_offload_dir`` is None, an error will be raised.

        disk_min_free_mb : float, default=1024.0
            Minimum free disk space (in MB) to maintain. The manager will not
            use disk offloading if it would reduce free space below this threshold.

        disk_flush_mb : float, default=8192.0
            Flush memory-mapped files to disk after writing this many MB.
            Larger values may improve performance but use more memory.

        disk_cleanup : bool, default=True
            Whether to automatically cleanup disk files when tensors are garbage
            collected. If False, files must be manually deleted.

        disk_file_prefix : str, default=""
            Prefix for disk file names. Useful for identifying files from
            different inference runs.

        disk_dtype : Optional[torch.dtype], default=None
            Override dtype for disk storage. If None, uses the input dtype.
            Can be used to save disk space by storing in lower precision.

        cpu_safety_factor : float, default=0.85
            Safety margin for CPU memory. Only this fraction of available CPU
            memory will be considered usable for offloading.

        disk_safety_factor : float, default=0.95
            Safety margin for disk space. Only this fraction of available disk
            space will be considered usable for offloading.

        max_pinned_memory_mb : float, default=32768.0
            Maximum size (in MB) for pinned CPU memory allocation. Outputs larger
            than this will use regular (non-pinned) memory which can be swapped.
            Pinned memory is faster for GPU-CPU transfers but locks physical RAM.
            Set to 0 to disable pinned memory entirely.

        use_async : bool, default=True
            Whether to use async D2H (device-to-host) copy with backend stream/event
            primitives when available. Enables overlapping computation with data
            transfer for better throughput.

        async_depth : int, default=4
            Maximum number of pending async copies before blocking. Higher values
            can improve throughput but increase memory usage for pinned buffers.
        """
        self.memory_fraction = float(memory_fraction)
        self.unified_memory_safety_factor = float(unified_memory_safety_factor)
        self.auto_offload_threshold = float(auto_offload_threshold)
        self.use_amp = bool(use_amp)
        self.use_fa3 = bool(use_fa3)
        self.verbose = bool(verbose)

        # Disk settings
        self.disk_offload_dir = disk_offload_dir
        self.disk_min_free_mb = float(disk_min_free_mb)
        self.disk_flush_mb = float(disk_flush_mb)
        self.disk_cleanup = bool(disk_cleanup)
        self.disk_file_prefix = str(disk_file_prefix)
        self.disk_dtype = disk_dtype

        # Safety factors
        self.cpu_safety_factor = float(cpu_safety_factor)
        self.disk_safety_factor = float(disk_safety_factor)
        self.max_pinned_memory_mb = float(max_pinned_memory_mb)

        # Async settings
        self.use_async = bool(use_async)
        self.async_depth = max(1, int(async_depth))

        # Normalize offload mode
        self.offload_mode = self._normalize_offload(offload)

        # Setup device
        self.exe_device = resolve_torch_device(device)

        # Whether the device allocates from host RAM (conservatively set to True if unknown).
        self._unified_host = device_uses_unified_host_memory(self.exe_device)

        # Initialize buffer pool
        self._buffer_pool = PinnedBufferPool()

        # Total device memory is cached process-wide, keyed by ``exe_device``: there is no
        # per-instance copy to reset here, so re-configuring does not force another query.
        self._is_configured = True

    @contextmanager
    def _cap_allocator_to_host_memory(self):
        """Limit the device allocator to the usable host RAM.

        On integrated CUDA/XPU GPUs, device memory is host RAM, of which inference may
        use the ``unified_memory_safety_factor`` share. Capping the allocator
        makes an oversized allocation raise ``torch.OutOfMemoryError``, which the
        batching loop recovers from, instead of exhausting system memory. The previous
        limit is restored on exit. Devices that cannot be classified are capped too. MPS
        is not, because its limit cannot be read back.
        """
        if self.exe_device.type == "mps" or not self._unified_host:
            yield
            return

        backend_api = self._get_device_backend_api()
        get_fraction = getattr(backend_api, "get_per_process_memory_fraction", None)
        set_fraction = getattr(backend_api, "set_per_process_memory_fraction", None)
        if not (callable(get_fraction) and callable(set_fraction)):
            warnings.warn(
                f"torch {torch.__version__} cannot limit {self.exe_device.type} allocations, so "
                "inference on an integrated GPU can exhaust host memory.",
                RuntimeWarning,
                stacklevel=3,
            )
            yield
            return

        total = backend_api.get_device_properties(self.exe_device).total_memory
        host_free = self.get_available_cpu_memory() * self.unified_memory_safety_factor * 1024 * 1024
        allowed = backend_api.memory_reserved(self.exe_device) + host_free
        previous = get_fraction(self.exe_device)
        set_fraction(min(previous, allowed / total), self.exe_device)
        try:
            yield
        finally:
            set_fraction(previous, self.exe_device)

    def _normalize_offload(self, offload: Any) -> OffloadMode:
        """Normalize various offload specifications to OffloadMode."""
        if isinstance(offload, OffloadMode):
            return offload
        if offload is None or offload is False:
            return OffloadMode.GPU
        if offload is True:
            return OffloadMode.CPU
        if isinstance(offload, str):
            s = offload.lower().strip()
            if s == "gpu":
                return OffloadMode.GPU
            if s == "cpu":
                return OffloadMode.CPU
            if s == "disk":
                return OffloadMode.DISK
            if s == "auto":
                return OffloadMode.AUTO
        raise ValueError(f"Invalid offload={offload!r}. Expected bool or one of 'auto', 'gpu', 'cpu', 'disk'.")

    def get_available_cpu_memory(self) -> float:
        """Get available CPU memory in MB, respecting any cgroup limit.

        Returns
        -------
        float
            Available CPU memory in megabytes. This is the amount of memory
            that can be allocated without causing swap -- or, inside a
            memory-limited container, without being killed.

        Notes
        -----
        ``psutil.virtual_memory().available`` reports the **host's** free memory and is
        blind to cgroup limits, so inside a memory-limited container (Docker, Kubernetes,
        most GPU clouds) it can substantially overstate what this process may actually
        allocate. Measured on one such container: psutil reported **450.8 GB available**
        against a real headroom of **102.4 GB**, an overestimate of 4.4x.

        This value feeds ``_resolve_offload_mode``, which decides whether ``offload="auto"``
        keeps outputs in CPU memory or escalates to disk. Overestimating it means never
        escalating, and the resulting failure is unusually hard to diagnose: the cgroup OOM
        killer sends SIGKILL, so the process dies with **no Python traceback and no CUDA
        error**, which from the outside is indistinguishable from a clean exit.

        Under the hood, this method intersects the value returned by
        ``psutil.virtual_memory().available`` with cgroup memory constraints for the current
        process, if any.
        """
        available = psutil.virtual_memory().available
        headroom = _cgroup_memory_headroom()
        if headroom is not None:
            available = min(available, headroom)
        return available / (1024 * 1024)

    def _get_device_backend_api(self) -> Optional[Any]:
        """Return torch backend module matching the execution device type.

        This relies on common backend naming conventions where
        ``torch.device("<backend>").type == "<backend>"`` and backend-specific
        APIs live under ``torch.<backend>`` (e.g. ``torch.cuda``, ``torch.xpu``).
        """
        backend_name = self.exe_device.type
        backend_api = getattr(torch, backend_name, None)
        if backend_api is None:
            return None

        is_available = getattr(backend_api, "is_available", None)
        if callable(is_available) and not is_available():
            return None

        return backend_api

    def _empty_backend_cache(self, backend_api: Optional[Any] = None) -> None:
        """Best-effort cache clearing for the current execution backend."""
        if backend_api is None:
            backend_api = self._get_device_backend_api()
        if backend_api is None:
            return

        empty_cache = getattr(backend_api, "empty_cache", None)
        if callable(empty_cache):
            empty_cache()

    def _is_tensor_on_exe_device(self, tensor: Tensor) -> bool:
        """Return whether the tensor is already on the configured execution device."""
        return isinstance(tensor, torch.Tensor) and devices_match(tensor.device, self.exe_device)

    def get_available_gpu_memory(self) -> float:
        """Get available GPU memory in MB.

        When the device may share host RAM, this is also capped by the usable host RAM
        (see ``unified_memory_safety_factor``).
        """
        free_mb = self._device_free_mb()
        if self._unified_host:
            free_mb = min(free_mb, self.get_available_cpu_memory() * self.unified_memory_safety_factor)
        return max(0.0, free_mb)

    def _device_free_mb(self) -> float:
        """Get the device's own free memory in MB.

        Synchronizes device operations and clears cache before checking to get
        an accurate reading of available memory.

        Backends that expose ``mem_get_info`` (CUDA, XPU) use that API. On MPS,
        which does not provide ``mem_get_info``, free memory is approximated as
        ``recommended_max_memory - current_allocated_memory`` so that
        auto-batching can still run.

        Returns
        -------
        float
            Available GPU memory in megabytes, or 0.0 if the selected backend
            does not expose memory information.
        """
        backend_api = self._get_device_backend_api()
        if backend_api is None:
            return 0.0

        synchronize = getattr(backend_api, "synchronize", None)
        if callable(synchronize):
            synchronize()

        self._empty_backend_cache(backend_api)

        mem_get_info = getattr(backend_api, "mem_get_info", None)
        if callable(mem_get_info):
            try:
                free_mem, _ = mem_get_info(self.exe_device)
            except TypeError:
                # Some backends may expose mem_get_info() without a device argument.
                free_mem, _ = mem_get_info()
            except Exception:
                return 0.0
            return free_mem / (1024 * 1024)

        # MPS (and similar) fallback without mem_get_info.
        recommended = getattr(backend_api, "recommended_max_memory", None)
        current = getattr(backend_api, "current_allocated_memory", None)
        if callable(recommended) and callable(current):
            try:
                free_mem = recommended() - current()
            except Exception:
                return 0.0
            return max(0.0, free_mem) / (1024 * 1024)

        return 0.0

    def _query_total_device_memory_mb(self) -> float:
        """Total memory of the execution device in MB, or 0.0 if unknown.

        Reads the *total* half of the backend's memory API: ``mem_get_info`` on
        backends that expose it (CUDA, XPU), ``recommended_max_memory`` on
        MPS-style backends that do not. Total memory is a static property of the
        device, so this deliberately does **not** synchronize the device, flush
        the allocator cache, or ask how much is currently free.
        """
        backend_api = self._get_device_backend_api()
        if backend_api is None:
            return 0.0

        mem_get_info = getattr(backend_api, "mem_get_info", None)
        if callable(mem_get_info):
            try:
                _, total_mem = mem_get_info(self.exe_device)
            except TypeError:
                # Some backends may expose mem_get_info() without a device argument.
                try:
                    _, total_mem = mem_get_info()
                except Exception:
                    return 0.0
            except Exception:
                return 0.0
            return total_mem / (1024 * 1024)

        recommended = getattr(backend_api, "recommended_max_memory", None)
        if callable(recommended):
            try:
                return recommended() / (1024 * 1024)
            except Exception:
                return 0.0

        return 0.0

    def get_total_device_memory(self) -> float:
        """Total memory of the execution device in MB, cached process-wide.

        Total memory is a static property of the device, so the figure is cached in a
        module-level dict keyed by the resolved execution device: however many
        ``InferenceManager`` instances run on that device -- a full prediction uses one
        per stage -- the backend is queried once per device for the lifetime of the
        process. ``configure()`` does not invalidate the entry; a different execution
        device is a different key and is queried on its own first use.

        Returns 0.0 when the backend exposes no total-memory API.
        """
        key = _device_cache_key(self.exe_device)
        cached = _TOTAL_DEVICE_MEM_MB.get(key)
        if cached is None:
            cached = self._query_total_device_memory_mb()
            _TOTAL_DEVICE_MEM_MB[key] = cached
        return cached

    def get_batch_memory_budget(self) -> float:
        """Memory budget (MB) the auto-batching estimate targets.

        ``_BASE_BUDGET_MB + memory_fraction * total device memory``. The base term
        leaves room for fixed overheads; the fraction term scales with the device.
        On a discrete accelerator the figure is static for a given device and
        configuration -- it is never clamped against the free memory observed at
        prediction time.

        A device that allocates from host RAM (integrated GPU, MPS) additionally
        caps the budget at what is actually available to it: the free memory as
        computed by ``get_available_gpu_memory``, which itself limits device
        allocations to ``unified_memory_safety_factor`` of the usable host RAM.
        """
        budget_mb = _BASE_BUDGET_MB + self.memory_fraction * self.get_total_device_memory()
        if self._unified_host is not False:
            available_mb = self.get_available_gpu_memory()
            if available_mb > 0:
                budget_mb = min(budget_mb, available_mb)
        return budget_mb

    def get_available_disk_space(self, path: Optional[str]) -> float:
        """Get available disk space at the specified path in MB.

        Parameters
        ----------
        path : Optional[str]
            Path to check for available disk space. Directory will be created
            if it doesn't exist. If None, returns 0.0.

        Returns
        -------
        float
            Available disk space in megabytes, or 0.0 if path is None or
            cannot be accessed.
        """
        if path is None:
            return 0.0
        try:
            os.makedirs(path, exist_ok=True)
            return shutil.disk_usage(path).free / (1024 * 1024)
        except OSError:
            return 0.0

    def _estimate_tensor_mb(self, shape: Tuple[int, ...], dtype: torch.dtype, repeat: int = 1) -> float:
        """Estimate tensor size in MB.

        Parameters
        ----------
        shape : Tuple[int, ...]
            Shape of the tensor.

        dtype : torch.dtype
            Data type of the tensor.

        repeat : int, default=1
            Multiplier for the size (e.g. if tensor will be duplicated).

        Returns
        -------
        float
            Estimated size in megabytes.
        """
        bytes_per_element = torch.tensor([], dtype=dtype).element_size()
        return bytes_per_element * math.prod(shape) * int(repeat) / (1024 * 1024)

    def estimate_safe_batch_size(
        self, seq_len: int, include_inputs: bool = True, in_dim: Optional[int] = None, max_bs: int = 50000
    ) -> Tuple[float, int]:
        """Estimate safe batch size from the static device memory budget.

        Uses pre-computed memory coefficients from profiling to estimate how many
        elements fit in the batching budget, which is
        ``1024 MB + memory_fraction * total device memory`` -- a static property of
        a discrete device, not a live free-memory reading. Devices that share memory
        with the host are additionally capped at what is available to them (see
        ``get_batch_memory_budget``).

        Parameters
        ----------
        seq_len : int
            Sequence length of the input data.

        include_inputs : bool, default=True
            Whether to include input tensor memory in the estimation.

        in_dim : int, optional
            Input dimension. Required if ``include_inputs`` is True.

        max_bs : int, default=50000
            Maximum batch size to return, regardless of the budget.
            This caps batch size to avoid CUDA errors with flash attention.

        Returns
        -------
        budget_mb : float
            Batching memory budget in MB.

        safe_bs : int
            Estimated safe batch size (capped by ``max_bs``).

        Warns
        -----
        RuntimeWarning
            If a single element of this sequence already exceeds the budget. The
            batch is then one element, and its real footprint will be larger than
            the target.

        Notes
        -----
        On a discrete accelerator there is no clamp against free memory: an
        over-estimate is caught by the out-of-memory retry of the inference loop,
        which halves the batch size.
        """
        budget_mb = self.get_batch_memory_budget()

        estimated_bs = MemoryEstimator.estimate_batch_size(
            seq_len, budget_mb, self.enc_name, include_inputs, in_dim
        )

        # Floor case: even one element already exceeds the target, so the batch is about to
        # run over budget. ``estimate_peak_mem`` needs ``in_dim`` when inputs are counted.
        if not include_inputs or in_dim is not None:
            smallest_mem = MemoryEstimator.estimate_peak_mem(
                1, seq_len, self.enc_name, include_inputs, in_dim
            )
            if smallest_mem > budget_mb:
                warnings.warn(
                    f"Batch memory budget for '{self.enc_name}' is {budget_mb:.0f}MB, but one "
                    f"element with seq_len={seq_len} needs an estimated {smallest_mem:.0f}MB: the "
                    f"real footprint will exceed the target budget and inference may run out of "
                    f"memory. Lower memory_fraction only if the device has room; otherwise reduce "
                    f"the batch dimensions.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if estimated_bs > max_bs and self.verbose:
            print(
                f"Warning: Estimated batch size {estimated_bs} exceeds maximum safe limit. "
                f"Capping batch size to {max_bs}."
            )

        safe_bs = min(max(1, estimated_bs), max_bs)
        return budget_mb, safe_bs

    def _resolve_offload_mode(
        self, output_mb: float, gpu_free_mb: float, cpu_free_mb: float, disk_free_mb: float
    ) -> Tuple[OffloadMode, OffloadReason]:
        """Resolve actual offload mode, returns (mode, reason).

        A requested mode is used if it fits; AUTO starts with GPU (if within threshold).
        Otherwise, modes fall back:
        - on discrete GPUs: GPU -> CPU -> DISK -> CPU (swap as last resort).
        - on other devices, where CPU memory may be the same RAM: GPU -> DISK -> GPU
          (as last resort). CPU is only used when requested.

        Note: ``gpu_free_mb`` is the static auto-batching budget
        (``1024 MB + memory_fraction * total device memory``), so AUTO decisions are
        budget-based.

        Note: CPU mode can use either pinned or non-pinned memory.
        - Pinned memory: faster for async GPU-CPU transfers, but locks physical memory
        - Non-pinned memory: slower transfers, but can use virtual memory (swap)
        """

        has_gpu = gpu_free_mb > 0
        has_disk = self.disk_offload_dir is not None
        effective_disk = max(0, disk_free_mb - self.disk_min_free_mb) if has_disk else 0

        safe_cpu_mb = cpu_free_mb * self.cpu_safety_factor
        safe_disk_mb = effective_disk * self.disk_safety_factor

        gpu_fits = has_gpu and output_mb <= gpu_free_mb
        cpu_fits = output_mb <= safe_cpu_mb
        disk_fits = has_disk and output_mb <= safe_disk_mb

        # User-requested mode: if it does not fit, downgrade one tier at a time (see docstring).
        if self.offload_mode != OffloadMode.AUTO:
            requested = self.offload_mode

            if requested == OffloadMode.GPU:
                if gpu_fits:
                    return OffloadMode.GPU, OffloadReason(
                        "user_gpu_fits", f"{output_mb:.0f}MB <= {gpu_free_mb:.0f}MB device budget"
                    )
                elif cpu_fits and not self._unified_host:
                    return OffloadMode.CPU, OffloadReason("user_gpu_fails", "gpu (requested) tight -> cpu")
                elif disk_fits:
                    skipped = "" if self._unified_host else ", cpu tight"
                    return OffloadMode.DISK, OffloadReason("user_gpu_fails", f"gpu (requested) tight{skipped} -> disk")
                elif not self._unified_host:
                    return OffloadMode.CPU, OffloadReason(
                        "user_gpu_fails", "gpu (requested) tight, cpu tight, disk tight -> cpu (swap)"
                    )
                else:
                    return OffloadMode.GPU, OffloadReason(
                        "user_gpu_fails", "gpu (requested) tight, but no other offload option available"
                    )

            if requested == OffloadMode.CPU:
                if cpu_fits:
                    return OffloadMode.CPU, OffloadReason(
                        "user_cpu_fits", f"{output_mb:.0f}MB <= {safe_cpu_mb:.0f}MB safe cpu free"
                    )
                elif disk_fits:
                    return OffloadMode.DISK, OffloadReason("user_cpu_fails", "cpu (requested) tight -> disk")
                else:
                    return OffloadMode.CPU, OffloadReason(
                        "user_cpu_fails", "cpu (requested) tight, disk tight -> cpu (swap)"
                    )

            if requested == OffloadMode.DISK:
                if not has_disk:
                    raise ValueError(
                        "Disk offload requested but disk_offload_dir is not configured. "
                        "Please specify disk_offload_dir in the configuration."
                    )

                if disk_fits:
                    return OffloadMode.DISK, OffloadReason(
                        "user_disk_fits", f"{output_mb:.0f}MB <= {safe_disk_mb:.0f}MB safe disk free"
                    )
                elif not self._unified_host:
                    return OffloadMode.CPU, OffloadReason("user_disk_fails", "disk (requested) tight -> cpu (swap)")
                else:
                    return OffloadMode.GPU, OffloadReason(
                        "user_disk_fails", "disk (requested) tight -> falling back to gpu"
                    )

        # AUTO mode
        output_pct = output_mb / max(gpu_free_mb, 1e-6) if has_gpu else 1.0
        gpu_within_threshold = has_gpu and output_pct <= self.auto_offload_threshold

        if gpu_within_threshold:
            return OffloadMode.GPU, OffloadReason(
                "auto_gpu_fits",
                f"{output_mb:.0f}MB <= {self.auto_offload_threshold * gpu_free_mb:.0f}MB "
                f"({self.auto_offload_threshold:.0%} of the device budget)",
            )
        elif cpu_fits and not self._unified_host:
            return OffloadMode.CPU, OffloadReason(
                "auto_cpu_fits", f"gpu tight -> cpu ({output_mb:.0f}MB <= {safe_cpu_mb:.0f}MB safe cpu free)"
            )
        elif disk_fits:
            skipped = "" if self._unified_host else ", cpu tight"
            return OffloadMode.DISK, OffloadReason(
                "auto_disk_fits",
                f"gpu tight{skipped} -> disk ({output_mb:.0f}MB <= {safe_disk_mb:.0f}MB safe disk free)",
            )
        elif not self._unified_host:
            return OffloadMode.CPU, OffloadReason("auto_cpu_swap", "gpu tight, cpu tight, disk tight -> cpu (swap)")

        return OffloadMode.GPU, OffloadReason("auto_gpu_fallback", "gpu tight, but no other offload option available")

    def _allocate_output_buffer(
        self,
        mode: OffloadMode,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
    ) -> Tuple[Union[Tensor, DiskTensor], Dict[str, Any]]:
        """Allocate output buffer according to mode."""
        info: Dict[str, Any] = {"mode": mode.name, "shape": shape, "dtype": str(dtype)}
        output_mb = self._estimate_tensor_mb(shape, dtype)

        if mode == OffloadMode.GPU:
            try:
                out = torch.empty(shape, dtype=dtype, device=self.exe_device)
                return out, info
            except RuntimeError as e:
                info["alloc_error"] = str(e)
                if not self._unified_host:
                    mode = OffloadMode.CPU
                elif self.disk_offload_dir is not None:
                    mode = OffloadMode.DISK
                else:
                    raise RuntimeError(
                        f"Not enough memory for the {output_mb:.0f} MB {self.enc_name} output. "
                        "Set `disk_offload_dir` to store outputs on disk."
                    ) from e

        if mode == OffloadMode.CPU:
            try:
                # Only use pinned memory for smaller allocations and only on discrete GPUs.
                use_pinned = output_mb <= self.max_pinned_memory_mb and not self._unified_host
                if self.verbose and not use_pinned:
                    print(
                        f"  Using regular (non-pinned) CPU memory for {output_mb:.0f}MB output (max_pinned={self.max_pinned_memory_mb:.0f}MB)"
                    )
                out = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=use_pinned)
                info["pinned"] = use_pinned
                return out, info
            except RuntimeError as e:
                info["alloc_error"] = str(e)
                if self.disk_offload_dir is None:
                    raise RuntimeError(
                        f"CPU memory allocation failed ({e}) and disk offload is not available. "
                        f"Please specify disk_offload_dir in the configuration to enable disk offloading, "
                        f"or reduce the output size (estimated: {output_mb:.0f}MB)."
                    ) from e
                if self.verbose:
                    print(f"  CPU allocation failed: {e}, falling back to disk")
                mode = OffloadMode.DISK

        # Disk mode
        if self.disk_offload_dir is None:
            raise RuntimeError(
                "Disk offload requested but disk_offload_dir is not configured. "
                "Please specify disk_offload_dir in the configuration."
            )
        fname = f"{self.disk_file_prefix}{self.enc_name}_{uuid.uuid4().hex}.mmap"
        path = os.path.join(self.disk_offload_dir, fname)

        storage_dtype = self.disk_dtype or dtype
        disk_tensor = DiskTensor(shape, storage_dtype, path, cleanup=self.disk_cleanup)

        if self.disk_cleanup:
            self._disk_finalizers.append(disk_tensor._finalizer)
            # Prune dead finalizers
            self._disk_finalizers = [f for f in self._disk_finalizers if f.alive]

        info.update({"path": path, "storage_dtype": str(storage_dtype)})
        return disk_tensor, info

    def _to_exe_device(self, tensor: Tensor) -> Tensor:
        """Move tensor to execution device if not already there.

        Parameters
        ----------
        tensor : Tensor
            Input tensor to move to execution device.

        Returns
        -------
        Tensor
            Tensor on the execution device. If already on the correct
            device, returns the original tensor.
        """
        if self._is_tensor_on_exe_device(tensor):
            return tensor
        if isinstance(tensor, torch.Tensor):
            return tensor.to(self.exe_device, non_blocking=True)
        return tensor

    def _prepare_inputs(self, inputs: OrderedDict[str, Any]) -> Dict[str, Any]:
        """Move all inputs to execution device.

        Tensors are moved via to_exe_device, populated KVCaches are moved to
        exe_device, empty KVCaches and non-tensor values are passed through.
        """
        prepared: Dict[str, Any] = {}
        for name, value in inputs.items():
            if isinstance(value, torch.Tensor):
                prepared[name] = self._to_exe_device(value)
            elif isinstance(value, KVCache):
                prepared[name] = value.to(self.exe_device) if value.is_populated() else value
            else:
                prepared[name] = value
        return prepared

    def _run_forward(self, forward_fn: Callable[..., Tensor], inputs: Dict[str, Any]) -> Tensor:
        """Execute forward function with no_grad and optional AMP."""
        with torch.no_grad(), flash_attn3_toggle(self.use_fa3):
            if self.use_amp:
                with torch.autocast(device_type=self.exe_device.type):
                    return forward_fn(**inputs)
            return forward_fn(**inputs)

    def __call__(
        self,
        forward_fn: Callable[..., Tensor],
        inputs: OrderedDict[str, Any],
        auto_batch: bool = True,
        output_repeat: int = 1,
    ) -> Tensor:
        """Execute forward pass with automatic batching and memory management.

        This method runs the provided forward function on the inputs, automatically
        handling batch splitting, memory offloading, and OOM recovery. It is the
        main entry point for running inference through the manager.

        Parameters
        ----------
        forward_fn : Callable[..., Tensor]
            Model forward function that takes keyword arguments matching the keys
            in ``inputs`` and returns a tensor output.

        inputs : OrderedDict[str, Any]
            OrderedDict of inputs where the first value must be a tensor of shape
            ``(..., seq_len, in_dim)``. The leading dimensions are treated as batch
            dimensions that may be split for memory efficiency. Non-tensor values
            are passed through unchanged.

        auto_batch : bool, default=True
            Whether to automatically split inputs into smaller batches based on
            estimated safe batch size. If False, processes all inputs at once.

        output_repeat : int, default=1
            Memory estimation multiplier for the output tensor. Use values > 1 when
            the output will be manipulated to create multiple derived outputs in
            subsequent operations (e.g. shuffled multiple times for feature ordering).

        Returns
        -------
        Tensor
            Combined output tensor from all batches. The tensor will be on the
            device determined by the offload mode:

            - GPU mode: Returns GPU tensor
            - CPU mode: Returns CPU tensor (pinned or non-pinned)
            - Disk mode: Returns CPU tensor backed by memory-mapped file

        Notes
        -----
        - For CPU execution, batching is not supported and the forward runs once
          via ``_run_forward`` (optional AMP + input preparation).
        - Accelerator backends use auto-batching and OOM recovery. Batch sizes come from
          a static device memory budget (``1024 MB + memory_fraction * total device
          memory``, total read once per device for the process), never from a live
          free-memory query.
        - When OOM occurs, batch size is halved and inference is retried.
        - Async copy is used when ``use_async=True`` and offloading to CPU/disk.
        """
        if not self._is_configured:
            raise RuntimeError("InferenceManager must be configured before running inference. Call configure() first.")

        with self._cap_allocator_to_host_memory():
            return self._call(forward_fn, inputs, auto_batch, output_repeat)

    def _call(
        self,
        forward_fn: Callable[..., Tensor],
        inputs: OrderedDict[str, Any],
        auto_batch: bool,
        output_repeat: int,
    ) -> Tensor:
        # Non-batched execution
        if not auto_batch:
            return self._run_forward(forward_fn, self._prepare_inputs(inputs))

        # CPU: no accelerator memory APIs for safe batch sizing; still route
        # through _run_forward so AMP/no_grad wrapping stays consistent.
        if self.exe_device.type == "cpu":
            return self._run_forward(forward_fn, self._prepare_inputs(inputs))

        # Extract shape/dtype info
        first_value = next(iter(inputs.values()))
        if not isinstance(first_value, torch.Tensor):
            raise ValueError("First input must be a tensor.")
        if first_value.dim() < 3:
            raise ValueError(f"First tensor input must have at least 3 dimensions, got {first_value.dim()}")

        *batch_dims, seq_len, in_dim = first_value.shape
        input_dtype = first_value.dtype
        inputs_on_device = self._is_tensor_on_exe_device(first_value)
        total_bs = math.prod(batch_dims)

        # Estimate batch size
        budget_mb, batch_size = self.estimate_safe_batch_size(seq_len, include_inputs=not inputs_on_device, in_dim=in_dim)

        if self.verbose:
            print(
                f"\nBatch memory budget: {budget_mb / 1024:.2f}GB (1024MB + {self.memory_fraction} * total device memory), "
                f"seq_len: {seq_len}, estimated batch size for {self.enc_name}: {batch_size}"
            )

        # Calculate output shape
        if self.out_no_seq:
            output_shape = (*batch_dims, self.out_dim)
        else:
            output_shape = (*batch_dims, seq_len, self.out_dim)

        # Estimate output size
        output_mb = self._estimate_tensor_mb(tuple(output_shape), input_dtype, repeat=output_repeat)
        cpu_free = self.get_available_cpu_memory()
        disk_free = self.get_available_disk_space(self.disk_offload_dir)

        # Resolve offload mode
        mode, reason = self._resolve_offload_mode(output_mb, budget_mb, cpu_free, disk_free)

        if self.verbose:
            eff_disk = max(0, disk_free - self.disk_min_free_mb)
            print(
                f"Offload decision: mode={mode.name} (reason={reason})\n"
                f"Output size: {output_mb / 1024:.2f}GB (repeat={output_repeat}), "
                f"CPU free: {cpu_free / 1024:.2f}GB, "
                f"Device budget: {budget_mb / 1024:.2f}GB, "
                f"Disk free (effective): {eff_disk / 1024:.2f}GB @ {self.disk_offload_dir}"
            )

        # Identify store-mode caches that need to be accumulated back into the original inputs
        store_cache_keys = {name for name, v in inputs.items() if isinstance(v, KVCache) and not v.is_populated()}

        # Single batch case
        if batch_size >= total_bs:
            try:
                out = self._run_forward(forward_fn, self._prepare_inputs(inputs))
            except _OutOfMemoryError as e:
                if total_bs <= 1:
                    raise RuntimeError(
                        f"Failed to execute even with a batch size of one element. Error: {e}"
                    )
                # Retry in the batched loop below with half the batch size.
                for cache_key in store_cache_keys:
                    inputs[cache_key].kv.clear()
                self._empty_backend_cache()
                batch_size = max(1, total_bs // 2)
            else:
                if mode == OffloadMode.GPU:
                    return out
                if mode == OffloadMode.CPU:
                    return out.cpu()
                # DISK
                outputs, _ = self._allocate_output_buffer(mode, tuple(out.shape), input_dtype)
                if isinstance(outputs, DiskTensor):
                    outputs[...] = out.cpu()
                    outputs.flush()
                    return outputs.tensor
                outputs.copy_(out.cpu())
                return outputs

        # Multi-batch execution
        outputs, _ = self._allocate_output_buffer(mode, tuple(output_shape), input_dtype)

        # Setup async copy manager if using async and offloading
        async_copy: Optional[AsyncCopyManager] = None
        if self.use_async and mode != OffloadMode.GPU:
            async_copy = AsyncCopyManager(
                self.exe_device,
                max_pending=self.async_depth,
                buffer_pool=self._buffer_pool,
            )

        # Track in MB for consistency with disk_flush_mb
        bytes_since_flush_mb = 0.0

        # Main inference loop with OOM recovery
        while True:
            try:
                split_sizes = self.compute_split_sizes(batch_dims, batch_size)
                n_batches = self.compute_n_batches(batch_dims, split_sizes)
                batch_iterator = self.create_multidim_batches(inputs, batch_dims, split_sizes)

                if self.verbose:
                    batch_iterator = tqdm(
                        batch_iterator, total=n_batches, desc=f"Processing {self.enc_name}", unit="batch"
                    )

                for batch_dict, indices in batch_iterator:
                    out = self._run_forward(forward_fn, batch_dict)

                    # Accumulate store-mode caches back into the original inputs.
                    # Each batch received a fresh empty KVCache and forward_fn fills
                    # it in-place (e.g., forward_with_cache stores K/V projections
                    # into the cache object it receives).  After the batch completes,
                    # we copy those per-batch entries into the pre-allocated cache.
                    for cache_key in store_cache_keys:
                        batch_cache = batch_dict[cache_key]
                        if batch_cache.is_populated():
                            original_cache = inputs[cache_key]
                            if not original_cache.is_populated():
                                # First populated batch: use its shapes as a template to
                                # pre-allocate zero tensors with the full batch dimensions.
                                original_cache.preallocate(batch_cache, tuple(batch_dims), device=self.exe_device)
                            original_cache[indices] = batch_cache

                    if mode == OffloadMode.GPU:
                        outputs[indices] = out
                    else:
                        if async_copy is not None:
                            async_copy.submit_copy(out, outputs, indices)
                            # Check if we need to flush (async manager tracks bytes internally)
                            if isinstance(outputs, DiskTensor) and self.disk_flush_mb > 0:
                                if async_copy.get_bytes_written() >= self.disk_flush_mb:
                                    outputs.flush()
                                    async_copy.reset_bytes_counter()
                        else:
                            out_cpu = out.cpu()
                            outputs[indices] = out_cpu
                            bytes_since_flush_mb += out_cpu.numel() * out_cpu.element_size() / (1024 * 1024)

                            # Periodic flush for disk
                            if isinstance(outputs, DiskTensor) and self.disk_flush_mb > 0:
                                if bytes_since_flush_mb >= self.disk_flush_mb:
                                    outputs.flush()
                                    bytes_since_flush_mb = 0.0

                    del out
                    del batch_dict

                # Drain async copies
                if async_copy is not None:
                    async_copy.drain_all()

                # Final flush
                if isinstance(outputs, DiskTensor):
                    outputs.flush()
                    return outputs.tensor

                return outputs

            except _OutOfMemoryError as e:
                if async_copy is not None:
                    async_copy.clear()

                # Clear pre-allocated cache entries before retry
                for cache_key in store_cache_keys:
                    inputs[cache_key].kv.clear()

                if batch_size <= 1:
                    raise RuntimeError(
                        f"Failed to execute even with a batch size of one element. Error: {e}"
                    )

                if self.verbose:
                    print(f"OOM with batch_size={batch_size}, reducing to {max(1, batch_size // 2)}")

                # Release the failed attempt's cached blocks before retrying (OOM recovery only:
                # batch sizing itself never touches the allocator cache).
                self._empty_backend_cache()

                batch_size = max(1, batch_size // 2)

    @staticmethod
    def compute_split_sizes(batch_dims: Tuple[int], batch_size: int) -> List[int]:
        """Plan how to split batch dimensions based on memory constraints.

        Given batch dimensions and a target batch size, determines how many elements
        to process from each dimension in a single batch.

        Parameters
        ----------
        batch_dims : Tuple[int]
            Shape of batch dimensions (e.g. ``(10, 20)`` for 10x20 batches).

        batch_size : int
            Maximum number of elements to process at once.

        Returns
        -------
        List[int]
            Split sizes for each dimension. The product of split sizes will be
            at most ``batch_size``.
        """
        elements_left = batch_size
        split_sizes: List[int] = []

        for dim_size in batch_dims:
            if elements_left >= dim_size:
                split_sizes.append(dim_size)
                elements_left //= dim_size
            else:
                split_sizes.append(max(1, elements_left))
                elements_left = 1

        return split_sizes

    @staticmethod
    def compute_n_batches(batch_dims: Tuple[int], split_sizes: List[int]) -> int:
        """Compute total number of batches given batch dimensions and split sizes.

        Parameters
        ----------
        batch_dims : Tuple[int]
            Shape of batch dimensions.

        split_sizes : List[int]
            Split sizes for each dimension from ``compute_split_sizes``.

        Returns
        -------
        int
            Total number of batches needed to process all data.
        """
        n = 1
        for dim_size, bs in zip(batch_dims, split_sizes):
            n *= math.ceil(dim_size / bs)
        return n

    def create_multidim_batches(
        self,
        inputs: OrderedDict[str, Any],
        batch_dims: Tuple[int],
        split_sizes: List[int],
    ) -> Iterator[Tuple[Dict[str, Any], Tuple[slice, ...]]]:
        """Create a multi-dimensional batch iterator for splitting large inputs.

        Yields batches of inputs along with indices for placing results in the
        output tensor. Handles multi-dimensional batch dimensions by generating
        all combinations of slice indices.

        Parameters
        ----------
        inputs : OrderedDict[str, Any]
            Dictionary of inputs. Tensor values are sliced; others pass through.

        batch_dims : Tuple[int]
            Shape of batch dimensions to iterate over.

        split_sizes : List[int]
            Split sizes for each dimension.

        Yields
        ------
        batch_dict : Dict[str, Any]
            Dictionary of sliced inputs moved to execution device.

        indices : Tuple[slice, ...]
            Tuple of slice objects for placing results in output tensor.
        """
        slices: List[List[slice]] = []
        for dim_size, bs in zip(batch_dims, split_sizes):
            dim_slices: List[slice] = []
            for start in range(0, dim_size, bs):
                end = min(start + bs, dim_size)
                dim_slices.append(slice(start, end))
            slices.append(dim_slices)

        for slice_tuple in itertools.product(*slices):
            batch_dict: Dict[str, Any] = {}
            for name, value in inputs.items():
                if isinstance(value, torch.Tensor):
                    batch_dict[name] = self._to_exe_device(value[slice_tuple])
                elif isinstance(value, KVCache):
                    if value.is_populated():
                        # use_cache mode: slice the populated cache along batch dims
                        # and move to execution device
                        batch_dict[name] = value[slice_tuple].to(self.exe_device)
                    else:
                        # store_cache mode: give each batch a fresh empty cache and
                        # forward_fn will populate it in-place
                        batch_dict[name] = KVCache()
                else:
                    batch_dict[name] = value
            yield batch_dict, slice_tuple
