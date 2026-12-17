from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass
from typing import Dict

import torch

from .._torch_devices import resolve_torch_device


_OFFLOAD_ERROR = (
    "offload must be one of None, 'cpu', 'cpu-nopin' or 'disk' "
    "(default None: no offloading); got {value!r}"
)

# Configuration keys that 2.3.0 still accepts and discards. They are not in
# ``MgrConfig._ALLOWED_KEYS``, so a config never stores them and nothing
# reaches ``InferenceManager``.
_DEPRECATED_KEYS = frozenset(
    {
        "min_batch_size",
        "safety_factor",
        "unified_memory_safety_factor",
        "auto_offload_threshold",
        "cpu_safety_factor",
        "disk_min_free_mb",
        "disk_safety_factor",
    }
)

_DEPRECATED_KEY_WARNING = (
    "'{key}' is deprecated and has no effect in tabicl 2.3.0; it will be removed "
    "in the next release. Remove it from the configuration."
)

_OFFLOAD_AUTO_WARNING = (
    "offload='auto' is deprecated and behaves exactly as None; pass None instead, "
    "it is identical and silences this warning. It will be removed in the next release."
)

# ``"gpu"`` selects no offloading, the same request as ``None``, so ``MgrConfig``
# resolves it to ``None`` before the tier check runs.
_OFFLOAD_GPU_WARNING = (
    "offload={passed!r} is deprecated and behaves exactly as None; pass None instead, "
    "it is identical and silences this warning. It will be removed in the next release."
)

_OFFLOAD_SPELLING_WARNING = (
    "offload={passed!r} is deprecated; pass {canonical!r} instead. Any case and "
    "surrounding whitespace are accepted in tabicl 2.3.0, and only the standard "
    "spelling is accepted in the next release."
)

# ``True`` and ``False`` are the boolean spellings that shipped in 2.2.1,
# kept so a configuration written for that release keeps working.
_OFFLOAD_BOOL_WARNING = (
    "offload={passed!r} is deprecated and behaves exactly as {replacement!r}; pass "
    "{replacement!r} instead. It will be removed in the next release."
)

# A CPU execution device keeps the output in host memory, so a
# ``"cpu"`` request describes no transfer: the value resolves to
# ``None`` here, it warns today, and the next release refuses it.
# ``"cpu-nopin"`` names the host memory of an accelerator, so a CPU
# execution device refuses it.
_OFFLOAD_CPU_DEVICE_WARNING = (
    "offload='cpu' behaves exactly as None on a CPU execution device, where the "
    "output already lives in host memory; pass None instead. It will raise an "
    "error on a CPU execution device in the next release."
)

_OFFLOAD_CPU_NOPIN_ERROR = (
    "offload='cpu-nopin' stores the output in host memory without pinning, which "
    "applies to the host memory of an accelerator; a CPU execution device "
    "already holds the output. Pass None instead."
)

_OFFLOAD_TIERS = ("cpu", "cpu-nopin", "disk")


def _warn_deprecation(message):
    """Report a deprecation notice at the first frame outside ``tabicl``.

    A notice is raised through ``MgrConfig`` construction, a config update or
    ``InferenceManager.configure``, so the number of library frames above the
    warning varies. Reporting the first frame outside ``tabicl`` names the call
    the user wrote in every case.
    """
    stacklevel = 2
    frame = sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__", "").startswith("tabicl"):
        stacklevel += 1
        frame = frame.f_back
    warnings.warn(message, DeprecationWarning, stacklevel=stacklevel)


def _warn_cpu_device_offload():
    """Warn that ``offload="cpu"`` behaves as ``None`` on a CPU execution device."""
    _warn_deprecation(_OFFLOAD_CPU_DEVICE_WARNING)


def _resolve_cpu_device_offload(tier, exe_device):
    """Resolve a CPU storage tier against a CPU execution device.

    ``"cpu"`` asks for the placement a CPU execution device already has, so it
    resolves to ``None`` with a :class:`DeprecationWarning`. ``"cpu-nopin"``
    names the host memory of an accelerator, so a CPU execution device raises
    :class:`ValueError`.

    Parameters
    ----------
    tier : str or None
        Canonical tier name, or ``None`` for no offloading.
    exe_device : torch.device
        Execution device resolved from the configuration.

    Returns
    -------
    str or None
        ``None`` or a canonical tier name.
    """
    if tier is None or exe_device.type != "cpu":
        return tier
    if tier == "cpu":
        _warn_cpu_device_offload()
        return None
    if tier == "cpu-nopin":
        raise ValueError(_OFFLOAD_CPU_NOPIN_ERROR)
    return tier


def _warn_offload_spelling(passed, canonical):
    """Warn that ``passed`` is a deprecated spelling of ``canonical``."""
    _warn_deprecation(_OFFLOAD_SPELLING_WARNING.format(passed=passed, canonical=canonical))


def _is_auto_offload(value) -> bool:
    """Return whether ``value`` is the deprecated ``offload="auto"`` alias."""
    return isinstance(value, str) and value.strip().lower() == "auto"


def _is_gpu_offload(value) -> bool:
    """Return whether ``value`` is the deprecated ``offload="gpu"`` alias."""
    return isinstance(value, str) and value.strip().lower() == "gpu"


def _validate_offload(value):
    """Accept ``None``, a deprecated alias or a tier name in any spelling.

    A tier name written with a different case or with surrounding whitespace is
    deprecated: it is accepted with a :class:`DeprecationWarning` here, and the
    next release accepts the canonical spelling only.

    ``MgrConfig`` resolves the deprecated aliases before this check runs: it
    warns about ``"auto"`` and stores ``None`` in its place, warns about
    ``"gpu"`` and stores ``None``, and warns about ``True`` and ``False`` and
    stores ``"cpu-nopin"`` and ``None``. The check therefore never sees a
    boolean or ``"gpu"``.
    """
    if value is None:
        return True
    if isinstance(value, str):
        canonical = value.strip().lower()
        if canonical in _OFFLOAD_TIERS:
            if canonical != value:
                _warn_offload_spelling(value, canonical)
            return True
        if canonical == "auto":
            return True
    raise ValueError(_OFFLOAD_ERROR.format(value=value))


class MgrConfig:
    """Config class for ``InferenceManager``.

    Allowed Keys
    ------------
    **General:**

    - ``device``: Device to use for inference.
    - ``use_amp``: Whether to use automatic mixed precision during inference.
    - ``use_fa3``: Whether to use Flash Attention 3 during inference.
    - ``verbose``: Whether to print detailed information during inference.

    **Batching:**

    - ``memory_budget_mb``: Memory budget for auto-batching in MB.

    **Offloading:**

    - ``offload``: Storage tier for output tensors during inference.

      - ``None`` (default): No offloading. The output stays on the execution device.
      - ``"cpu"``: Offload to CPU memory. Uses pinned memory for outputs up to
        ``max_pinned_memory_mb``, regular memory above that. On a CPU execution
        device the output already lives in host memory, so the value is
        deprecated there: it behaves as ``None`` and emits a
        :class:`DeprecationWarning`, and the next release raises an error on
        such a device. The value keeps its meaning on an accelerator.
      - ``"cpu-nopin"``: Offload to CPU memory without pinning. Use on unified
        memory, where a pinned buffer cannot be paged. It applies to the host
        memory of an accelerator, so a CPU execution device raises
        :class:`ValueError`.
      - ``"disk"``: Offload to a file-backed memory mapping.
      - ``"gpu"``: Deprecated alias of ``None``. Accepted with a
        :class:`DeprecationWarning`, stores ``None``, and is removed in the next
        release.
      - ``"auto"``: Deprecated alias of ``None``. Accepted with a
        :class:`DeprecationWarning`, stores ``None``, and is removed in the next
        release.
      - ``True``: Deprecated alias of ``"cpu-nopin"``. Accepted with a
        :class:`DeprecationWarning`, stores ``"cpu-nopin"``, and is removed in
        the next release. A CPU execution device refuses it, since it selects
        ``"cpu-nopin"``.
      - ``False``: Deprecated alias of ``None``. Accepted with a
        :class:`DeprecationWarning`, stores ``None``, and is removed in the next
        release.

    **CPU offloading:**

    - ``max_pinned_memory_mb``: Maximum output size (MB) to use pinned memory.
      Larger outputs use regular memory which can be swapped.

    **Disk offloading:**

    - ``disk_offload_dir``: Directory for memory-mapped files. Required when
      ``offload="disk"``.
    - ``disk_flush_mb``: Flush to disk after writing this many MB.
    - ``disk_cleanup``: Auto-cleanup files when tensors are garbage collected.
    - ``disk_file_prefix``: Prefix for memory-mapped file names.
    - ``disk_dtype``: Override dtype for disk storage (e.g. float16 to save space).

    **Async transfer:**

    - ``use_async``: Use async device-to-host transfers with backend stream/event
      primitives when available (falls back to synchronous copy otherwise).
    - ``async_depth``: Max pending async copies before blocking.

    Deprecated keys
    ---------------
    ``min_batch_size``, ``safety_factor``, ``unified_memory_safety_factor``,
    ``auto_offload_threshold``, ``cpu_safety_factor``, ``disk_min_free_mb`` and
    ``disk_safety_factor`` are accepted in 2.3.0 with a
    :class:`DeprecationWarning`. They have no effect: the value is discarded and
    the key is not stored on the config. They are removed in the next release.
    """

    _ALLOWED_KEYS = {
        # General
        "device",
        "use_amp",
        "use_fa3",
        "verbose",
        # Batching
        "memory_budget_mb",
        # Offloading
        "offload",
        # CPU offloading
        "max_pinned_memory_mb",
        # Disk offloading
        "disk_offload_dir",
        "disk_flush_mb",
        "disk_cleanup",
        "disk_file_prefix",
        "disk_dtype",
        # Async transfer
        "use_async",
        "async_depth",
    }
    _TYPE_SPECS = {
        # General
        "device": {
            "expected_type": (type(None), str, torch.device),
            "validator": None,
            "error_msg": "device must be a string or torch.device",
        },
        "use_amp": {"expected_type": bool, "validator": None, "error_msg": "use_amp must be a boolean"},
        "use_fa3": {"expected_type": bool, "validator": None, "error_msg": "use_fa3 must be a boolean"},
        "verbose": {"expected_type": bool, "validator": None, "error_msg": "verbose must be a boolean"},
        # Batching
        "memory_budget_mb": {
            "expected_type": (int, float),
            "validator": lambda x: x > 0,
            "error_msg": "memory_budget_mb must be a positive number",
        },
        # A tier name or None has no single Python type, so ``_validate_offload`` checks it.
        "offload": {
            "expected_type": object,
            "validator": _validate_offload,
            "error_msg": _OFFLOAD_ERROR,
        },
        # CPU offloading
        "max_pinned_memory_mb": {
            "expected_type": (int, float),
            "validator": lambda x: x >= 0,
            "error_msg": "max_pinned_memory_mb must be a non-negative number",
        },
        # Disk offloading
        "disk_offload_dir": {
            "expected_type": (type(None), str),
            "validator": None,
            "error_msg": "disk_offload_dir must be a string path or None",
        },
        "disk_flush_mb": {
            "expected_type": (int, float),
            "validator": lambda x: x >= 0,
            "error_msg": "disk_flush_mb must be a non-negative number",
        },
        "disk_cleanup": {"expected_type": bool, "validator": None, "error_msg": "disk_cleanup must be a boolean"},
        "disk_file_prefix": {"expected_type": str, "validator": None, "error_msg": "disk_file_prefix must be a string"},
        "disk_dtype": {
            "expected_type": (type(None), torch.dtype),
            "validator": None,
            "error_msg": "disk_dtype must be a torch.dtype or None",
        },
        # Async transfer
        "use_async": {"expected_type": bool, "validator": None, "error_msg": "use_async must be a boolean"},
        "async_depth": {
            "expected_type": int,
            "validator": lambda x: x >= 1,
            "error_msg": "async_depth must be an integer >= 1",
        },
    }

    def __init__(self, **kwargs):
        self._validate_device_first(kwargs.items())

    def keys(self):
        """Return set of keys that have values set."""
        return {k for k in self._ALLOWED_KEYS if hasattr(self, k)}

    def items(self):
        """Return items as dict.items()."""
        return {k: getattr(self, k) for k in self.keys()}.items()

    def _validate_device_first(self, items):
        """Validate ``device`` before the other keys.

        ``offload`` is judged against the execution device, and a caller may
        list the two keys in either order, so the device is stored first.
        """
        items = list(items)
        for key, value in items:
            if key == "device":
                self._validate_and_set(key, value)
        for key, value in items:
            if key != "device":
                self._validate_and_set(key, value)

    def _validate_and_set(self, key, value):
        """Validate parameter type and value before setting.

        A key in ``_DEPRECATED_KEYS`` warns with :class:`DeprecationWarning` and
        is dropped: nothing is stored, so the key never appears in ``keys()``,
        ``items()`` or a pickled config, and no value reaches
        ``InferenceManager``.

        A deprecated ``offload`` alias warns here and is stored in the form it
        selects, so a consumer of the config reads one canonical value.

        A CPU tier on a CPU execution device is resolved here by
        :func:`_resolve_cpu_device_offload`.
        """
        if key in _DEPRECATED_KEYS:
            _warn_deprecation(_DEPRECATED_KEY_WARNING.format(key=key))
            return

        if key not in self._ALLOWED_KEYS:
            raise KeyError(f"Invalid config key: {key}. Allowed keys: {self._ALLOWED_KEYS}")

        if key == "offload" and _is_auto_offload(value):
            _warn_deprecation(_OFFLOAD_AUTO_WARNING)
            value = None

        if key == "offload" and _is_gpu_offload(value):
            _warn_deprecation(_OFFLOAD_GPU_WARNING.format(passed=value))
            value = None

        if key == "offload" and isinstance(value, bool):
            replacement = "cpu-nopin" if value else None
            _warn_deprecation(_OFFLOAD_BOOL_WARNING.format(passed=value, replacement=replacement))
            value = replacement

        type_spec = self._TYPE_SPECS.get(key)
        expected_type = type_spec["expected_type"]
        validator = type_spec["validator"]
        error_msg = type_spec["error_msg"]

        if not isinstance(value, expected_type):
            raise TypeError(f"{error_msg}. Got {type(value).__name__}")

        if validator and not validator(value):
            raise ValueError(error_msg)

        # Store the canonical spelling: a manager receives the value from this
        # config, and the deprecation notice belongs to this construction.
        if key == "offload" and isinstance(value, str):
            value = value.strip().lower()

        # The execution device decides what a CPU tier request means. It is
        # resolved from the stored device, which the caller may leave unset.
        if key == "offload" and value in ("cpu", "cpu-nopin"):
            device = getattr(self, "device", None)
            value = _resolve_cpu_device_offload(value, resolve_torch_device(device))

        setattr(self, key, value)

    def __iter__(self):
        """Return iterator over allowed keys that have values set."""
        return iter(k for k in self._ALLOWED_KEYS if hasattr(self, k))

    def __getitem__(self, key):
        if key not in self._ALLOWED_KEYS:
            raise KeyError(f"Invalid config key: {key}. Allowed keys: {self._ALLOWED_KEYS}")
        return getattr(self, key, None)

    def get(self, key, default=None):
        """Get value for key or raise KeyError if key doesn't exist.

        Parameters
        ----------
        key : str
            The configuration key to get.

        default : Any, default=None
            Default value to return if the key exists but the value is None.

        Returns
        -------
        Any
            The value for the key, or default if the value is None.
        """
        try:
            value = self[key]
            return default if value is None else value
        except KeyError:
            raise KeyError(f"Invalid config key: {key}. Allowed keys: {self._ALLOWED_KEYS}")

    def update(self, other):
        """Update configuration with values from another dict-like object."""
        if not isinstance(other, (dict, MgrConfig)):
            raise TypeError(f"Expected dict or MgrConfig, got {type(other)}")

        if isinstance(other, dict):
            items = other.items()
        else:
            items = vars(other).items()
        self._validate_device_first(items)
        return self


@dataclass
class InferenceConfig:
    """Configuration class for inference.

    Three per-component configurations are exposed: ``COL_CONFIG`` (column
    embedding), ``ROW_CONFIG`` (row interaction) and ``ICL_CONFIG`` (in-context
    learning). Each is a :class:`MgrConfig` accepting the keys described there.

    ``offload`` names the storage tier for outputs: ``None`` keeps them on the
    execution device, ``"cpu"`` in host memory and ``"disk"`` in a file-backed
    mapping. A CPU execution device already holds the output in host memory, so
    ``"cpu"`` behaves as ``None`` there with a :class:`DeprecationWarning`, and
    ``"cpu-nopin"`` is refused with :class:`ValueError`.
    """

    COL_CONFIG: MgrConfig = None
    ROW_CONFIG: MgrConfig = None
    ICL_CONFIG: MgrConfig = None

    def __post_init__(self):
        if isinstance(self.COL_CONFIG, dict):
            self.COL_CONFIG = MgrConfig(**self.COL_CONFIG)
        elif self.COL_CONFIG is None:
            self.COL_CONFIG = MgrConfig(
                # General
                device=None,
                use_amp=True,
                use_fa3=True,
                verbose=False,
                # Batching
                memory_budget_mb=1024.0,
                # Offloading
                offload=None,
                # CPU offloading
                max_pinned_memory_mb=32768.0,  # 32 GB
                # Disk offloading
                disk_offload_dir=None,
                disk_flush_mb=8192.0,  # 8 GB
                disk_cleanup=True,
                disk_file_prefix="",
                disk_dtype=None,
                # Async transfer
                use_async=True,
                async_depth=4,
            )
        elif not isinstance(self.COL_CONFIG, MgrConfig):
            raise TypeError(f"COL_CONFIG must be a dict or MgrConfig, got {type(self.COL_CONFIG)}")

        if isinstance(self.ROW_CONFIG, dict):
            self.ROW_CONFIG = MgrConfig(**self.ROW_CONFIG)
        elif self.ROW_CONFIG is None:
            self.ROW_CONFIG = MgrConfig(
                # General
                device=None,
                use_amp=True,
                use_fa3=True,
                verbose=False,
                # Batching
                memory_budget_mb=1024.0,
                # Offloading
                offload=None,
                # CPU offloading
                max_pinned_memory_mb=32768.0,  # 32 GB
                # Disk offloading
                disk_offload_dir=None,
                disk_flush_mb=8192.0,  # 8 GB
                disk_cleanup=True,
                disk_file_prefix="",
                disk_dtype=None,
                # Async transfer
                use_async=True,
                async_depth=4,
            )
        elif not isinstance(self.ROW_CONFIG, MgrConfig):
            raise TypeError(f"ROW_CONFIG must be a dict or MgrConfig, got {type(self.ROW_CONFIG)}")

        if isinstance(self.ICL_CONFIG, dict):
            self.ICL_CONFIG = MgrConfig(**self.ICL_CONFIG)
        elif self.ICL_CONFIG is None:
            self.ICL_CONFIG = MgrConfig(
                # General
                device=None,
                use_amp=True,
                use_fa3=True,
                verbose=False,
                # Batching
                memory_budget_mb=1024.0,
                # Offloading
                offload=None,
                # CPU offloading
                max_pinned_memory_mb=32768.0,  # 32 GB
                # Disk offloading
                disk_offload_dir=None,
                disk_flush_mb=8192.0,  # 8 GB
                disk_cleanup=True,
                disk_file_prefix="",
                disk_dtype=None,
                # Async transfer
                use_async=True,
                async_depth=4,
            )
        elif not isinstance(self.ICL_CONFIG, MgrConfig):
            raise TypeError(f"ICL_CONFIG must be a dict or MgrConfig, got {type(self.ICL_CONFIG)}")

    def update_from_dict(self, config_dict: Dict[str, Dict]):
        """Update configurations from a dictionary.

        Parameters
        ----------
        config_dict : Dict[str, Dict]
            Dictionary containing configuration updates for ``COL_CONFIG``,
            ``ROW_CONFIG``, and/or ``ICL_CONFIG``.

        Raises
        ------
        KeyError
            If dictionary contains keys other than the allowed configuration
            names.
        """
        allowed_keys = {"COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG"}
        for key in config_dict:
            if key not in allowed_keys:
                raise KeyError(f"Invalid config key: {key}. Allowed keys: {allowed_keys}")

            getattr(self, key).update(config_dict[key])
