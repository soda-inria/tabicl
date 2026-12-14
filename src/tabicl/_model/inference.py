from __future__ import annotations

import os
import uuid
import math
import shutil
import warnings
import weakref
import itertools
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
from .inference_config import _OFFLOAD_AUTO_WARNING, _OFFLOAD_GPU_WARNING, _warn_offload_spelling
from .._torch_devices import resolve_torch_device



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
    """Storage tier for intermediate results.

    ``None``, represented by an absent mode, keeps the output on the execution
    device. ``CPU`` and ``CPU_NOPIN`` offload it to host memory, and ``DISK`` to
    a file-backed memory mapping.
    """

    CPU = auto()  # Offload to CPU memory
    CPU_NOPIN = auto()  # Offload to CPU memory without pinning
    DISK = auto()  # Offload to disk via memory-mapped files


@dataclass
class OffloadConfig:
    """Configuration for offloading behavior."""

    mode: Optional[OffloadMode] = None

    # CPU options
    max_pinned_memory_mb: float = 32768.0  # Max pinned memory (32GB default), use regular memory above this

    # Disk options
    disk_offload_dir: Optional[str] = None  # Directory for memory-mapped files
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
        Whether to delete the file when the tensor that maps it is released.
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

        # Setup cleanup finalizer. The tensor is the object whose lifetime ends
        # the mapping, so the file is removed when the tensor is released: the
        # mapping outlives this bookkeeping object, and a file that is still
        # mapped cannot be removed on Windows. The holder keeps the memmap
        # reachable so the finalizer can close the mapping before the removal.
        self._mapping_holder: List[Any] = [self._memmap]
        if cleanup:
            self._finalizer = weakref.finalize(
                self._tensor, self._close_mapping_and_remove_file, self._mapping_holder, path
            )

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
    def _close_mapping_and_remove_file(mapping_holder: List[Any], path: str) -> None:
        """Close the mapping, then remove the file it backed.

        Closing comes first because Windows refuses to remove a mapped file;
        POSIX allows the removal either way and takes the same path here.
        ``mmap.close`` is called again when the numpy object is deallocated,
        which is harmless. A removal that still fails is dropped: the file
        lives in a directory the caller owns and cleanup is best effort.
        """
        memmap = mapping_holder.pop() if mapping_holder else None
        mapping = getattr(memmap, "_mmap", None)
        if mapping is not None:
            try:
                mapping.close()
            except (BufferError, ValueError):
                pass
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


class InferenceManager:
    """Manages memory-efficient model inference by automatically batching inputs.

    Key Features
    ------------
    1. Automatic Batch Size Estimation: Estimates safe batch sizes from a
       fixed memory budget using pre-computed memory coefficients from profiling.

    2. Multi-dimensional Batching: Splits large inputs into smaller batches
       across multiple batch dimensions, processing them sequentially.

    3. Flexible Offloading: Keeps outputs on the execution device by default, or
       offloads them to one of two backends:
       - CPU: Offload to CPU memory, pinned up to ``max_pinned_memory_mb``
       - Disk: Offload to memory-mapped files for unlimited capacity

    4. Async Data Transfer: Uses backend stream/event primitives for
       overlapping computation with device-to-CPU data movement when available.

    5. Result Merging: Combines outputs from multiple batches into a single
       contiguous tensor.

    Offloading Modes
    ----------------
    - ``None``: Keep output on the execution device. Fastest option if the output
      fits in device memory.
    - ``"cpu"``: Offload to CPU memory. Uses pinned memory for outputs smaller than
      ``max_pinned_memory_mb``, otherwise uses regular (swappable) memory.
    - ``"cpu-nopin"``: Offload to CPU memory without pinning. Use on unified memory,
      where a pinned buffer cannot be paged.
    - ``"disk"``: Offload to memory-mapped files. Lowest memory footprint, useful
      for very large outputs that exceed both GPU and CPU memory.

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
        memory_budget_mb: float = 1024.0,
        offload: Optional[Union[Literal["cpu", "cpu-nopin", "disk"], OffloadMode]] = None,
        device: Optional[Union[str, torch.device]] = None,
        use_amp: bool = True,
        use_fa3: bool = True,
        verbose: bool = False,
        # Disk options
        disk_offload_dir: Optional[str] = None,
        disk_flush_mb: float = 8192.0,
        disk_cleanup: bool = True,
        disk_file_prefix: str = "",
        disk_dtype: Optional[torch.dtype] = None,
        # CPU options
        max_pinned_memory_mb: float = 32768.0,  # 32GB
        # Async options
        use_async: bool = True,
        async_depth: int = 4,
    ):
        """Configure inference parameters. Must be called before using InferenceManager.

        Parameters
        ----------
        memory_budget_mb : float, default=1024.0
            Memory budget for auto-batching in MB.

        offload : Optional[Union[Literal["cpu", "cpu-nopin", "disk"], OffloadMode]], default=None
            Storage tier for output tensors during inference:

            - ``None``: No offloading. The output stays on the execution device.
            - ``"cpu"``: Offload to CPU memory. Uses pinned memory for outputs up
              to ``max_pinned_memory_mb``, regular (swappable) memory above that.
            - ``"cpu-nopin"``: Offload to CPU memory without pinning. Use on unified
              memory, where a pinned buffer cannot be paged.
            - ``"disk"``: Offload to a file-backed memory mapping. Requires
              ``disk_offload_dir``.
            - ``"gpu"``: Deprecated alias of ``None``. Accepted with a
              :class:`DeprecationWarning` and the same tier request as ``None``.
              Removed in the next release.
            - ``"auto"``: Deprecated alias of ``None``. Accepted with a
              :class:`DeprecationWarning` and the same tier request as ``None``.
              Removed in the next release.
            - ``True``: Deprecated alias of ``"cpu-nopin"``, the boolean spelling
              that shipped in 2.2.1. ``MgrConfig`` accepts it with a
              :class:`DeprecationWarning` and stores ``"cpu-nopin"``. Removed in
              the next release.
            - ``False``: Deprecated alias of ``None``, the boolean spelling that
              shipped in 2.2.1. ``MgrConfig`` accepts it with a
              :class:`DeprecationWarning` and stores ``None``. Removed in the next
              release.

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
            Directory for the memory-mapped files of the disk tier. Required when
            ``offload="disk"``.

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
        self.memory_budget_mb = float(memory_budget_mb)
        self.use_amp = bool(use_amp)
        self.use_fa3 = bool(use_fa3)
        self.verbose = bool(verbose)

        # Disk settings
        self.disk_offload_dir = disk_offload_dir
        self.disk_flush_mb = float(disk_flush_mb)
        self.disk_cleanup = bool(disk_cleanup)
        self.disk_file_prefix = str(disk_file_prefix)
        self.disk_dtype = disk_dtype

        self.max_pinned_memory_mb = float(max_pinned_memory_mb)

        # Async settings
        self.use_async = bool(use_async)
        self.async_depth = max(1, int(async_depth))

        self.offload_mode = self._normalize_offload(offload)

        if self.offload_mode == OffloadMode.DISK and self.disk_offload_dir is None:
            raise ValueError("offload='disk' requires disk_offload_dir to be set")

        # Setup device
        self.exe_device = resolve_torch_device(device)

        # Initialize buffer pool
        self._buffer_pool = PinnedBufferPool()

        self._is_configured = True

    def _normalize_offload(self, offload: Any) -> Optional[OffloadMode]:
        """Normalize an offload request to ``None`` or an ``OffloadMode``.

        The deprecated ``"auto"`` and ``"gpu"`` aliases warn and resolve to
        ``None``, the same tier request as passing ``None``. A tier name written
        with a different case or with surrounding whitespace warns and resolves
        to that tier.

        The boolean spellings resolve as ``MgrConfig`` resolves them: ``False``
        to ``None`` and ``True`` to ``"cpu-nopin"``. ``MgrConfig`` warns when it
        meets one and stores the resolved value, so a manager configured from a
        config receives a tier name and reports nothing.
        """
        if offload is None or offload is False:
            return None

        if offload is True:
            return OffloadMode.CPU_NOPIN

        if isinstance(offload, OffloadMode):
            return offload

        if isinstance(offload, str):
            key = offload.strip().lower()
            if key == "auto":
                warnings.warn(_OFFLOAD_AUTO_WARNING, DeprecationWarning, stacklevel=2)
                return None
            if key == "gpu":
                warnings.warn(
                    _OFFLOAD_GPU_WARNING.format(passed=offload),
                    DeprecationWarning,
                    stacklevel=2,
                )
                return None
            by_name = {
                "cpu": OffloadMode.CPU,
                "cpu-nopin": OffloadMode.CPU_NOPIN,
                "disk": OffloadMode.DISK,
            }
            if key in by_name:
                if key != offload:
                    _warn_offload_spelling(offload, key)
                return by_name[key]

        raise ValueError(
            f"offload must be one of None, 'cpu', 'cpu-nopin' or 'disk' "
            f"(default None: no offloading); got {offload!r}"
        )

    def _is_tensor_on_exe_device(self, tensor: Tensor) -> bool:
        """Return whether the tensor is already on the configured execution device."""
        return isinstance(tensor, torch.Tensor) and devices_match(tensor.device, self.exe_device)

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
        """Estimate safe batch size from the configured memory budget.

        Uses pre-computed memory coefficients from profiling to estimate how many
        elements fit in the batch budget.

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
        ``batch_size`` is a best-effort estimate: it may be inaccurate and does
        not guarantee that the allocation stays within the memory budget.
        """
        budget_mb = self.memory_budget_mb

        estimated_bs = MemoryEstimator.estimate_batch_size(
            seq_len, budget_mb, self.enc_name, include_inputs, in_dim
        )
        safe_bs = min(max(1, estimated_bs), max_bs)

        # One element can exceed the budget; ``estimate_peak_mem`` needs ``in_dim`` to check that.
        if safe_bs == 1 and (not include_inputs or in_dim is not None):
            smallest_mem = MemoryEstimator.estimate_peak_mem(
                1, seq_len, self.enc_name, include_inputs, in_dim
            )
            if smallest_mem > budget_mb:
                warnings.warn(
                    f"Batch memory budget for '{self.enc_name}' is {budget_mb:.0f}MB, but one "
                    f"element with seq_len={seq_len} needs an estimated {smallest_mem:.0f}MB: the "
                    f"real footprint will exceed the target budget and inference may run out of memory.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if estimated_bs > max_bs and self.verbose:
            print(
                f"Warning: Estimated batch size {estimated_bs} exceeds maximum safe limit. "
                f"Capping batch size to {max_bs}."
            )

        return budget_mb, safe_bs

    def _allocate_output_buffer(
        self,
        mode: Optional[OffloadMode],
        shape: Tuple[int, ...],
        dtype: torch.dtype,
    ) -> Tuple[Union[Tensor, DiskTensor], Dict[str, Any]]:
        """Allocate the output buffer in the requested storage tier."""
        mode_name = "none" if mode is None else mode.name
        info: Dict[str, Any] = {"mode": mode_name, "shape": shape, "dtype": str(dtype)}
        output_mb = self._estimate_tensor_mb(shape, dtype)

        if mode is None:
            out = torch.empty(shape, dtype=dtype, device=self.exe_device)
            return out, info

        if mode in (OffloadMode.CPU, OffloadMode.CPU_NOPIN):
            use_pinned = mode == OffloadMode.CPU and output_mb <= self.max_pinned_memory_mb
            if self.verbose and mode == OffloadMode.CPU and not use_pinned:
                print(
                    f"  Using regular (non-pinned) CPU memory for {output_mb:.0f}MB output (max_pinned={self.max_pinned_memory_mb:.0f}MB)"
                )
            out = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=use_pinned)
            info["pinned"] = use_pinned
            return out, info

        # Disk mode
        if self.disk_offload_dir is None:
            raise ValueError("offload='disk' requires disk_offload_dir to be set")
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

        This method runs the provided forward function on the inputs, splitting
        them into batches sized by ``memory_budget_mb`` and writing each batch's
        output into the requested storage tier.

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
            Combined output tensor from all batches, in the storage tier named by
            the ``offload`` request:

            - ``None``: tensor on the execution device
            - ``"cpu"``: host tensor (pinned or regular)
            - ``"cpu-nopin"``: host tensor, never pinned
            - ``"disk"``: host tensor backed by a memory-mapped file
        """
        if not self._is_configured:
            raise RuntimeError("InferenceManager must be configured before running inference. Call configure() first.")

        # Non-batched execution
        if not auto_batch:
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
                f"\nBatch memory budget: {budget_mb / 1024:.2f}GB ({budget_mb:.0f}MB static budget), "
                f"seq_len: {seq_len}, estimated batch size for {self.enc_name}: {batch_size}"
            )

        # Calculate output shape
        if self.out_no_seq:
            output_shape = (*batch_dims, self.out_dim)
        else:
            output_shape = (*batch_dims, seq_len, self.out_dim)

        # Estimate output size
        output_mb = self._estimate_tensor_mb(tuple(output_shape), input_dtype, repeat=output_repeat)

        mode = self.offload_mode
        if self.verbose:
            mode_name = "none" if mode is None else mode.name
            print(
                f"Offload request: mode={mode_name}, output size: {output_mb / 1024:.2f}GB "
                f"(repeat={output_repeat}), device budget: {budget_mb / 1024:.2f}GB"
            )

        store_cache_keys = {name for name, v in inputs.items() if isinstance(v, KVCache) and not v.is_populated()}

        # Single batch case
        if batch_size >= total_bs:
            out = self._run_forward(forward_fn, self._prepare_inputs(inputs))
            if mode is None:
                return out
            if mode in (OffloadMode.CPU, OffloadMode.CPU_NOPIN):
                return out if self.exe_device.type == "cpu" else out.cpu()
            outputs, _ = self._allocate_output_buffer(mode, tuple(out.shape), input_dtype)
            outputs[...] = out
            outputs.flush()
            return outputs.tensor

        outputs, _ = self._allocate_output_buffer(mode, tuple(output_shape), input_dtype)

        # Async copy stages accelerator-to-host movement; a CPU run writes host
        # memory directly, so it has nothing to stage.
        async_copy: Optional[AsyncCopyManager] = None
        if (
            self.use_async
            and mode in (OffloadMode.CPU, OffloadMode.CPU_NOPIN, OffloadMode.DISK)
            and self.exe_device.type != "cpu"
        ):
            async_copy = AsyncCopyManager(
                self.exe_device,
                max_pending=self.async_depth,
                buffer_pool=self._buffer_pool,
            )

        # Track in MB for consistency with disk_flush_mb
        bytes_since_flush_mb = 0.0

        split_sizes = self.compute_split_sizes(batch_dims, batch_size)
        n_batches = self.compute_n_batches(batch_dims, split_sizes)
        batch_iterator = self.create_multidim_batches(inputs, batch_dims, split_sizes)

        if self.verbose:
            batch_iterator = tqdm(
                batch_iterator, total=n_batches, desc=f"Processing {self.enc_name}", unit="batch"
            )

        for batch_dict, indices in batch_iterator:
            out = self._run_forward(forward_fn, batch_dict)

            # Each batch fills a fresh KVCache, so copy its entries into the pre-allocated one.
            for cache_key in store_cache_keys:
                batch_cache = batch_dict[cache_key]
                if batch_cache.is_populated():
                    original_cache = inputs[cache_key]
                    if not original_cache.is_populated():
                        # First populated batch: use its shapes as a template to
                        # pre-allocate zero tensors with the full batch dimensions.
                        original_cache.preallocate(batch_cache, tuple(batch_dims), device=self.exe_device)
                    original_cache[indices] = batch_cache

            if mode is None:
                outputs[indices] = out
            elif async_copy is not None:
                async_copy.submit_copy(out, outputs, indices)
                # The async manager counts the bytes it writes, so flush on its counter.
                if isinstance(outputs, DiskTensor) and self.disk_flush_mb > 0:
                    if async_copy.get_bytes_written() >= self.disk_flush_mb:
                        outputs.flush()
                        async_copy.reset_bytes_counter()
            else:
                out_host = out.cpu()
                outputs[indices] = out_host
                bytes_since_flush_mb += out_host.numel() * out_host.element_size() / (1024 * 1024)

                if isinstance(outputs, DiskTensor) and self.disk_flush_mb > 0:
                    if bytes_since_flush_mb >= self.disk_flush_mb:
                        outputs.flush()
                        bytes_since_flush_mb = 0.0

            del out
            del batch_dict

        if async_copy is not None:
            async_copy.drain_all()

        if isinstance(outputs, DiskTensor):
            outputs.flush()
            return outputs.tensor

        return outputs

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
