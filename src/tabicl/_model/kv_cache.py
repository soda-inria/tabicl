"""
This module provides cache data structures for storing key-value projections
from attention layers, enabling efficient inference by reusing computed values
across test samples.

The caching strategy focuses on:
1. ColEmbedding: Cache K/V of the second attention layer of ISAB blocks
2. ICLearning: Cache K/V from training data at each layer of the ICL transformer
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass
class KVCacheEntry:
    """A single key-value cache entry for an attention layer.

    Attributes
    ----------
    key : Optional[Tensor]
        Cached key projections of shape ``(batch, num_heads, seq_len, head_dim)``.

    value : Optional[Tensor]
        Cached value projections of shape ``(batch, num_heads, seq_len, head_dim)``.
    """

    key: Optional[Tensor] = None
    value: Optional[Tensor] = None

    def is_valid(self) -> bool:
        """Check if this cache entry contains valid data."""
        return self.key is not None and self.value is not None

    def __getitem__(self, indices) -> KVCacheEntry:
        """Slice key/value along batch dimensions.

        Returns a new KVCacheEntry with sliced tensors, or an empty entry
        if this entry is not valid.
        """
        if not self.is_valid():
            return KVCacheEntry()
        return KVCacheEntry(key=self.key[indices], value=self.value[indices])

    def __setitem__(self, indices, other: KVCacheEntry):
        """Write a batch slice into this entry."""
        if other.is_valid() and self.is_valid():
            self.key[indices] = other.key
            self.value[indices] = other.value

    def to(self, device, dtype=None) -> KVCacheEntry:
        """Move this entry to the given device and optionally cast dtype.

        Returns a new KVCacheEntry.
        """
        if not self.is_valid():
            return KVCacheEntry()
        return KVCacheEntry(
            key=self.key.to(device=device, dtype=dtype),
            value=self.value.to(device=device, dtype=dtype),
        )

    @staticmethod
    def concat(entries: List[KVCacheEntry], dim: int = 0) -> KVCacheEntry:
        """Concatenate multiple KVCacheEntry objects along a dimension.

        Parameters
        ----------
        entries : List[KVCacheEntry]
            Entries to concatenate. All must be valid.

        dim : int, default=0
            Dimension to concatenate along (batch dimension).

        Returns
        -------
        KVCacheEntry
            New entry with concatenated key and value tensors.
        """
        keys = [e.key for e in entries if e.is_valid()]
        values = [e.value for e in entries if e.is_valid()]
        if not keys:
            return KVCacheEntry()
        return KVCacheEntry(key=torch.cat(keys, dim=dim), value=torch.cat(values, dim=dim))


@dataclass
class KVCache:
    """Base class for key-value caches used across model components.

    Provides common structure and operations for caches that store
    ``Dict[int, KVCacheEntry]`` mappings.

    Attributes
    ----------
    kv : Dict[int, KVCacheEntry]
        Maps layer/block index to cached key-value projections.
    """

    kv: Dict[int, KVCacheEntry] = field(default_factory=dict)

    def is_populated(self) -> bool:
        """Check if this cache has valid entries.

        Returns True when the cache contains data (use_cache mode).
        Returns False when the cache is empty (store_cache mode).
        """
        return any(entry.is_valid() for entry in self.kv.values())

    def store(self, idx: int, key: Tensor, value: Tensor) -> None:
        """Store the key and value projections of layer ``idx``."""
        self.kv[idx] = KVCacheEntry(key=key, value=value)

    def __getitem__(self, indices) -> KVCache:
        """Slice all entries along batch dimensions.

        Returns a new cache of the same subclass type with sliced entries.
        """
        sliced_kv = {idx: entry[indices] for idx, entry in self.kv.items()}
        return self.__class__(kv=sliced_kv)

    def __setitem__(self, indices, other: KVCache):
        """Write batch-sliced entries into this pre-allocated cache."""
        for idx, other_entry in other.kv.items():
            if idx in self.kv:
                target = self.kv[idx]
                assert target.is_valid(), f"Cannot write to cache index {idx} because it is not valid."
                self.kv[idx][indices] = other_entry.to(target.key.device, dtype=target.key.dtype)

    def to(self, device, dtype=None) -> KVCache:
        """Move all entries to the given device and optionally cast dtype.

        Returns a new cache of the same subclass type.
        """
        moved_kv = {idx: entry.to(device, dtype=dtype) for idx, entry in self.kv.items()}
        return self.__class__(kv=moved_kv)

    @staticmethod
    def concat(caches: List[KVCache], dim: int = 0) -> KVCache:
        """Concatenate multiple KVCache objects along a dimension.

        Each entry is removed from ``caches`` once it is merged, so that the
        cache is not held twice. ``caches`` are empty afterwards.

        Parameters
        ----------
        caches : List[KVCache]
            Caches to concatenate. All must have the same layer indices.

        dim : int, default=0
            Dimension to concatenate along (batch dimension).

        Returns
        -------
        KVCache
            New cache with concatenated entries at each layer index.
        """
        all_indices = set()
        for cache in caches:
            all_indices.update(cache.kv.keys())
        merged_kv = {}
        for idx in sorted(all_indices):
            entries = [cache.kv.pop(idx) for cache in caches if idx in cache.kv]
            merged_kv[idx] = KVCacheEntry.concat(entries, dim=dim)
        return KVCache(kv=merged_kv)

    def preallocate(self, reference: KVCache, batch_shape: tuple, device="cpu", dtype=None):
        """Pre-allocate entries in this cache based on shapes from a reference.

        K/V tensors always have shape ``(*batch, num_heads, seq_len, head_dim)``.
        This method keeps the last three dimensions from the reference entry and
        prepends ``batch_shape`` as the leading dimensions.

        Parameters
        ----------
        reference : KVCache
            A cache from a single batch whose entry shapes are used as a
            template.

        batch_shape : tuple
            The full batch shape to use for the leading dimensions.

        device : str or torch.device
            Device on which to allocate the tensors.

        dtype : torch.dtype or None
            Data type for the allocated tensors. If None, uses the reference
            entry's dtype.
        """
        for idx, ref_entry in reference.kv.items():
            if ref_entry.is_valid():
                target_dtype = dtype if dtype is not None else ref_entry.key.dtype
                key_shape = batch_shape + ref_entry.key.shape[-3:]
                value_shape = batch_shape + ref_entry.value.shape[-3:]
                self.kv[idx] = KVCacheEntry(
                    key=torch.zeros(key_shape, dtype=target_dtype, device=device),
                    value=torch.zeros(value_shape, dtype=target_dtype, device=device),
                )


@dataclass
class MixedRadixColCache:
    """Column K/V cache with one entry per mixed-radix digit.

    For classification with more classes than ``max_classes``, the labels are
    decomposed into digits and each digit gets its own column K/V cache. The
    digit bases are computed from the training labels when the cache is
    filled, so row chunks that only see a subset of the classes reuse the
    same decomposition.

    Attributes
    ----------
    bases : List[int]
        Balanced mixed-radix bases, one per digit.

    caches : List[KVCache]
        One column K/V cache per digit, in the order of ``bases``.
    """

    bases: List[int] = field(default_factory=list)
    caches: List[KVCache] = field(default_factory=list)

    def is_populated(self) -> bool:
        """Check whether every digit cache holds valid entries."""
        return bool(self.bases) and all(cache.is_populated() for cache in self.caches)

    def __getitem__(self, indices) -> MixedRadixColCache:
        """Slice every digit cache along the batch dimensions."""
        return MixedRadixColCache(bases=list(self.bases), caches=[cache[indices] for cache in self.caches])

    def __setitem__(self, indices, other: MixedRadixColCache):
        """Write batch-sliced digit caches into this pre-allocated cache."""
        for target, other_cache in zip(self.caches, other.caches):
            target[indices] = other_cache

    def to(self, device, dtype=None) -> MixedRadixColCache:
        """Move every digit cache to the given device and optionally cast dtype."""
        return MixedRadixColCache(
            bases=list(self.bases),
            caches=[cache.to(device, dtype=dtype) for cache in self.caches],
        )

    def preallocate(self, reference: MixedRadixColCache, batch_shape: tuple, device="cpu", dtype=None):
        """Pre-allocate entries in every digit cache from a reference wrapper."""
        assert len(self.caches) == len(reference.caches), "MixedRadixColCache digit counts differ."
        for target, ref_cache in zip(self.caches, reference.caches):
            target.preallocate(ref_cache, batch_shape, device=device, dtype=dtype)


@dataclass
class KVCacheBatchWriter:
    """Stores the cache entries of one batch into the cache of the whole forward pass.

    Passed in place of an empty ``KVCache`` when a forward pass that stores a
    cache runs in several batches.

    Attributes
    ----------
    cache : KVCache
        Cache of the whole forward pass. Its tensors are allocated on the first write.

    indices : tuple
        Position of the batch along the batch dimensions.

    batch_shape : tuple
        Batch dimensions of the whole forward pass.
    """

    cache: KVCache
    indices: tuple
    batch_shape: tuple

    def store(self, idx: int, key: Tensor, value: Tensor) -> None:
        """Write the key and value projections of layer ``idx`` at ``indices``."""
        layer = KVCache(kv={idx: KVCacheEntry(key=key, value=value)})
        if idx not in self.cache.kv:
            self.cache.preallocate(layer, self.batch_shape, device=key.device)
        self.cache[self.indices] = layer


@dataclass
class TabICLCache:
    """Top-level cache container for the entire TabICL model.

    This aggregates caches for different components of TabICL:

    - ColEmbedding cache (for ISAB blocks in column embedding)
    - ICLearning cache (for Encoder layers in the ICL transformer)

    Attributes
    ----------
    col_cache : Optional[KVCache]
        Cache for ColEmbedding ISAB blocks.

    row_repr : Optional[Tensor]
        Cached row representations from the model.

    icl_cache : Optional[KVCache]
        Cache for ICLearning Encoder layers.

    train_shape : Tuple[int, int, int]
        Shape ``(batch_size, train_size, num_features)`` of training data the
        cache was built with.

    num_classes : Optional[int]
        Number of classes in classification tasks (0 for regression).
        Stored when caching to ensure consistent output shape during cache use.
    """

    col_cache: Optional[KVCache] = None
    row_repr: Optional[Tensor] = None
    icl_cache: Optional[KVCache] = None
    train_shape: Tuple[int, int, int] = (0, 0, 0)
    num_classes: Optional[int] = None

    def __post_init__(self):
        """Initialize sub-caches if not provided."""
        if self.col_cache is None:
            self.col_cache = KVCache()
        if self.icl_cache is None:
            self.icl_cache = KVCache()

    @property
    def cache_type(self) -> str:
        """Return the cache type: 'kv', 'repr', or 'empty'."""
        if self.row_repr is not None:
            return "repr"
        col_populated = self.col_cache is not None and self.col_cache.kv
        icl_populated = self.icl_cache is not None and self.icl_cache.kv
        if col_populated or icl_populated:
            return "kv"
        return "empty"

    def cache_size_mb(self) -> int:
        """Return the memory occupied by cached tensors in MB."""
        total = 0
        # Count memory from ColEmbedding
        if self.col_cache:
            for kv in self.col_cache.kv.values():
                if kv.key is not None:
                    total += kv.key.numel() * kv.key.element_size()
                if kv.value is not None:
                    total += kv.value.numel() * kv.value.element_size()
        # Count memory from row representations
        if self.row_repr is not None:
            total += self.row_repr.numel() * self.row_repr.element_size()
        # Count memory from ICLearning
        if self.icl_cache:
            for kv in self.icl_cache.kv.values():
                if kv.key is not None:
                    total += kv.key.numel() * kv.key.element_size()
                if kv.value is not None:
                    total += kv.value.numel() * kv.value.element_size()

        return total // (1024 * 1024)

    def is_empty(self) -> bool:
        """Check if the cache is empty."""
        col_empty = self.col_cache is None or not self.col_cache.kv
        row_empty = self.row_repr is None
        icl_empty = self.icl_cache is None or not self.icl_cache.kv

        return col_empty and row_empty and icl_empty

    def slice_batch(self, start: int, end: int) -> TabICLCache:
        """Slice this cache along the batch dimension (dim 0).

        Parameters
        ----------
        start : int
            Start index of the batch slice.

        end : int
            End index of the batch slice (exclusive).

        Returns
        -------
        TabICLCache
            New cache with sliced tensors (views of the original tensors).
        """
        indices = slice(start, end)
        return TabICLCache(
            col_cache=self.col_cache[indices] if self.col_cache else KVCache(),
            row_repr=self.row_repr[indices] if self.row_repr is not None else None,
            icl_cache=self.icl_cache[indices] if self.icl_cache else KVCache(),
            train_shape=(end - start, self.train_shape[1], self.train_shape[2]),
            num_classes=self.num_classes,
        )

    def to(self, device, dtype=None) -> TabICLCache:
        """Move all cached tensors to the given device and optionally cast dtype.

        Parameters
        ----------
        device : str or torch.device
            Target device (e.g. ``'cpu'``, ``'cuda:0'``).

        dtype : torch.dtype or None
            Target dtype. If None, preserves the existing dtype.

        Returns
        -------
        TabICLCache
            New cache with all tensors on the target device.
        """
        return TabICLCache(
            col_cache=self.col_cache.to(device, dtype=dtype) if self.col_cache else KVCache(),
            row_repr=self.row_repr.to(device=device, dtype=dtype) if self.row_repr is not None else None,
            icl_cache=self.icl_cache.to(device, dtype=dtype) if self.icl_cache else KVCache(),
            train_shape=self.train_shape,
            num_classes=self.num_classes,
        )

    @staticmethod
    def concat(caches: List[TabICLCache], dim: int = 0) -> TabICLCache:
        """Concatenate multiple TabICLCache objects along the batch dimension.

        The ``col_cache`` and ``icl_cache`` of ``caches`` are empty afterwards.

        Parameters
        ----------
        caches : List[TabICLCache]
            Caches to concatenate.

        dim : int, default=0
            Dimension to concatenate along (batch dimension).

        Returns
        -------
        TabICLCache
            New cache with concatenated ``col_cache`` and ``icl_cache`` tensors.
        """
        col_caches = [c.col_cache for c in caches if c.col_cache is not None]
        row_reprs = [c.row_repr for c in caches if c.row_repr is not None]
        icl_caches = [c.icl_cache for c in caches if c.icl_cache is not None]

        total_batch = sum(c.train_shape[0] for c in caches)
        train_size = caches[0].train_shape[1]
        n_features = caches[0].train_shape[2]

        return TabICLCache(
            col_cache=KVCache.concat(col_caches, dim=dim) if col_caches else KVCache(),
            row_repr=torch.cat(row_reprs, dim=dim) if row_reprs else None,
            icl_cache=KVCache.concat(icl_caches, dim=dim) if icl_caches else KVCache(),
            train_shape=(total_batch, train_size, n_features),
            num_classes=caches[0].num_classes,
        )
