"""
Memory usage at inference
=========================

TabICL does most of its computation in ``predict``. This tutorial helps you
estimate the memory a prediction needs, understand where it goes, and keep a
run within the memory of your hardware. Go to the part that matches what you
want to do:

- Find out whether a table fits on your hardware: `Will my table fit?`_
- Understand where the memory goes: `How TabICL uses memory`_
- Get numbers for your own tables: `Estimate your own table`_
- Prepare a run on your hardware: `Set up a run`_
- Look up a parameter, a hardware limit or a PyTorch version: `Reference`_
- Use the estimates in your own code: `Build on the estimates`_
- Fix a run that failed: `When memory runs out`_
"""

# %%
# Will my table fit?
# ------------------
#
# Three quantities decide the peak: the number of training rows ``n``, the
# number of test rows ``t``, and the number of features ``m``. As a rule of
# thumb, a prediction needs 2.3 GB, plus
#
# - 1 GB for every 500,000 cells with the default settings, or
# - 1 GB for every 2,000,000 cells with ``batch_size=1``,
#
# where the number of cells is ``(n + t) * (m + 8)``.
#
# Compare this with the memory of the card on a discrete GPU, and with the
# memory that is free on the machine on an integrated GPU, on Apple silicon or
# on the CPU (see `Hardware`_).
#
# The function below is the same rule with all its terms, as an upper estimate
# in GB (of 1024 MB). It can give more than the rule of thumb for long tables
# with few features. It is for a prediction without a cache
# (``kv_cache=False``, the default); `What a cache changes`_ gives the
# estimates with a cache.


def embedding_phase_gb(
    rows, n_features, n_cls_tokens, tables_per_pass, memory_budget_mb
):
    embeddings_gb = tables_per_pass * rows * (n_features + n_cls_tokens) / 2e6
    representations_gb = tables_per_pass * rows * n_cls_tokens / 2e6
    batch_gb = 1.3 * memory_budget_mb / 1024
    return embeddings_gb + representations_gb + batch_gb


def icl_phase_gb(rows, n_cls_tokens, tables_per_pass, memory_budget_mb):
    representations_gb = tables_per_pass * rows * n_cls_tokens / 2e6
    batch_gb = 1.3 * memory_budget_mb / 1024
    one_table_gb = rows / 50_000
    return representations_gb + max(batch_gb, one_table_gb)


def estimated_memory_gb(
    n_train,
    n_test,
    n_features,
    n_cls_tokens=4,
    tables_per_pass=4,
    memory_budget_mb=1024,
):
    rows = n_train + n_test
    settings = (n_cls_tokens, tables_per_pass, memory_budget_mb)
    return 1 + max(
        embedding_phase_gb(rows, n_features, *settings),
        icl_phase_gb(rows, *settings),
    )


# %%
# ``tables_per_pass`` is ``min(batch_size, n_estimators / 2)`` with the default
# two normalization methods, so 4 with the default settings and 1 with
# ``batch_size=1``. Over a range of table sizes:

import matplotlib.pyplot as plt
import numpy as np

rows = np.logspace(3, 5, 50)
colors = plt.cm.Blues([0.4, 0.65, 0.9])
_, axes = plt.subplots(
    1, 2, figsize=(8, 3.5), sharey=True, constrained_layout=True
)
for ax, tables_per_pass in zip(axes, (4, 1)):
    for m, color in zip((10, 100, 1_000), colors):
        estimate = [
            estimated_memory_gb(r, 0, m, tables_per_pass=tables_per_pass)
            for r in rows
        ]
        ax.plot(rows, estimate, color=color, label=f"{m:,} features")
    ax.set(xscale="log", yscale="log", xlabel="Training + test rows")
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set(title="Default settings", ylabel="Estimated peak memory (GB)")
axes[1].set(title="batch_size=1")
axes[0].legend(frameon=False)

# %%
# The estimate is deliberately on the high side (see
# `How the estimates were obtained`_).

# %%
# How TabICL uses memory
# ----------------------
#
# Two phases
# ~~~~~~~~~~
#
# TabICL processes a table in three stages. Column embedding computes an
# embedding for every feature of every row, row interaction reduces them to
# one representation per row, and in-context learning predicts from these
# representations. For memory, this makes two phases:
#
# 1. **Embedding** (column embedding and row interaction). The embeddings of
#    the whole table are held until row interaction has finished.
# 2. **In-context learning.** The embeddings have been released, and only the
#    row representations remain.
#
# The two phases do not overlap, so the peak is that of the larger one, not
# their sum. Each phase holds:
#
# .. list-table::
#    :header-rows: 1
#
#    * - In memory
#      - Size
#      - Embedding
#      - In-context learning
#    * - Fixed part
#      - about 1 GB
#      - yes
#      - yes
#    * - Embeddings
#      - 0.5 KB per table, row and feature
#      - yes
#      - no
#    * - Row representations
#      - 2 KB per table and row
#      - yes
#      - yes
#    * - Batch being processed
#      - ``memory_budget_mb``
#      - yes
#      - yes, and at least one table
#
# - A *table* is one ensemble member. The number of tables processed together
#   is set by ``batch_size`` (see `The two batching parameters`_).
# - Every row gets 4 class tokens, which count as 4 more features.
# - The fixed part is mostly a margin. The model weights take about 0.1 GB.
#   The rest covers memory that PyTorch keeps reserved on a GPU after freeing
#   it, so that the device reports more than is in use.
# - A batch cannot be smaller than one element. In in-context learning one
#   element is a whole table, which takes about 20 KB per row. With the default
#   budget a single table exceeds the budget from about 45,000 rows, and its
#   size then replaces the budget.
#
# The embedding phase is the larger one for most tables. In-context learning
# takes over only for long tables with few features: with ``batch_size=1``
# from roughly 100,000 rows at 10 features, and with the default settings only
# at 5 features or fewer.
#
# The two batching parameters
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ``batch_size`` and ``memory_budget_mb`` split the work into smaller pieces,
# at two different levels. Neither changes the predictions beyond
# floating-point rounding.
#
# ``batch_size`` (default 8)
#     The number of ensemble members that go through the model together. The
#     members are first grouped by normalization method, so with
#     ``n_estimators=8`` at most 4 run together, and ``batch_size=1`` runs them
#     one at a time. This scales the embeddings, which are the largest part
#     for all but small tables, and the row representations.
#
# ``memory_budget_mb`` (default 1024)
#     The target memory of one batch inside each of the three stages: how many
#     columns are embedded at once, how many rows go through row interaction
#     at once, and how many tables go through in-context learning
#     at once. It does not shrink the embeddings or the row representations.
#     Values below about 150 have no further effect, because every batch is
#     then a single element.
#
# When a single element is estimated to exceed the budget, it runs anyway and a
# ``RuntimeWarning`` is emitted. With the default budget this happens in the
# in-context learning stage from about 45,000 rows in total, where one table
# takes about 20 KB per row.
#
# The calculator below shows both levels for one table with the default 8
# estimators. Move the sliders to see how the tables are grouped into forward
# passes, how each stage is split into batches, and what ``estimated_memory_gb``
# gives for these settings.
#
# .. raw:: html
#    :file: ../_static/batching_calculator.html
#
# What a cache changes
# ~~~~~~~~~~~~~~~~~~~~
#
# By default (``kv_cache=False``), ``fit`` does not run the model: every
# ``predict`` call processes the training rows together with the test rows.
# This is the right choice for a single ``predict`` call. With ``kv_cache``,
# ``fit`` runs the training rows through the model once and keeps what later
# calls need, so that each ``predict`` call only embeds the test rows. There
# are two modes:
#
# - ``kv_cache="repr"`` keeps the row representations of the training rows.
#   In-context learning still runs on all ``n + t`` rows at each call.
# - ``kv_cache=True``, or equivalently ``"kv"``, keeps the attention keys and
#   values of in-context learning instead, so that in-context learning only
#   processes the test rows. It gives the fastest predictions and the largest
#   cache.
#
# Both modes also keep the state of the column embedding. For each of the
# ``n_estimators`` ensemble members, the cache holds:
#
# .. list-table::
#    :header-rows: 1
#
#    * - In the cache
#      - Size per estimator
#      - Mode
#    * - Column-embedding state
#      - 192 KB per feature
#      - both
#    * - Row representations
#      - 2 KB per training row
#      - ``"repr"``
#    * - Keys and values
#      - 24 KB per training row
#      - ``True``
#
# As for the embeddings, the 4 class tokens count as 4 more features. Without
# mixed precision, the column-embedding state and the keys and values are
# twice as large.
#
# The cache is built during ``fit`` and stays in memory for as long as the
# fitted estimator exists. ``estimated_memory_gb`` does not include it. With a
# cache, ``fit`` and ``predict`` each go through the two phases with different
# rows, and the cache comes on top:
#
# .. list-table::
#    :header-rows: 1
#
#    * - Mode and method
#      - Embedding phase
#      - In-context learning
#    * - ``"repr"``, ``fit``
#      - ``n`` rows
#      - not run
#    * - ``"repr"``, ``predict``
#      - ``t`` rows
#      - ``n + t`` rows
#    * - ``True``, ``fit``
#      - ``n`` rows
#      - ``n`` rows
#    * - ``True``, ``predict``
#      - ``t`` rows
#      - ``t`` rows
#
# With ``kv_cache=True``, ``fit`` copies keys and values while it builds the
# cache, and briefly holds up to half of the cache twice. The estimate counts
# the cache 1.5 times for this.
#
# ``estimated_memory_repr_gb`` is for ``kv_cache="repr"`` and
# ``estimated_memory_kv_gb`` for ``kv_cache=True``. Both return the peak of
# ``fit`` and of each ``predict`` call.


def estimated_memory_repr_gb(
    n_train,
    n_test,
    n_features,
    n_estimators=8,
    mixed_precision=True,
    n_cls_tokens=4,
    tables_per_pass=4,
    memory_budget_mb=1024,
):
    settings = (n_cls_tokens, tables_per_pass, memory_budget_mb)
    column_state_kb = (192 if mixed_precision else 384) * (n_features + n_cls_tokens)
    representations_kb = 2 * n_train
    cache_gb = n_estimators * (column_state_kb + representations_kb) / 1024**2

    fit_gb = 1 + cache_gb + embedding_phase_gb(n_train, n_features, *settings)
    predict_gb = 1 + cache_gb + max(
        embedding_phase_gb(n_test, n_features, *settings),
        icl_phase_gb(n_train + n_test, *settings),
    )
    return {"fit": fit_gb, "predict": predict_gb}


def estimated_memory_kv_gb(
    n_train,
    n_test,
    n_features,
    n_estimators=8,
    mixed_precision=True,
    n_cls_tokens=4,
    tables_per_pass=4,
    memory_budget_mb=1024,
):
    settings = (n_cls_tokens, tables_per_pass, memory_budget_mb)
    column_state_kb = 192 * (n_features + n_cls_tokens)
    keys_and_values_kb = 24 * n_train
    cache_gb = n_estimators * (column_state_kb + keys_and_values_kb) / 1024**2
    if not mixed_precision:
        cache_gb *= 2

    fit_gb = 1 + max(
        cache_gb + embedding_phase_gb(n_train, n_features, *settings),
        1.5 * cache_gb + icl_phase_gb(n_train, *settings),
    )
    predict_gb = 1 + cache_gb + max(
        embedding_phase_gb(n_test, n_features, *settings),
        icl_phase_gb(n_test, *settings),
    )
    return {"fit": fit_gb, "predict": predict_gb}


# %%
# Estimate your own table
# -----------------------
#
# The estimates only need the size of a table, not the data. Replace ``sizes``
# with your own tables: the links at the end of this page download it as a
# script or a notebook. Without a cache, in GB:

import pandas as pd

sizes = [
    (1_000, 200, 20),
    (10_000, 1_000, 100),
    (10_000, 1_000, 1_000),
    (50_000, 5_000, 100),
    (100_000, 10_000, 100),
]
columns = ["Training rows", "Test rows", "Features"]
table = pd.DataFrame(sizes, columns=columns)
table["Default settings (GB)"] = [estimated_memory_gb(*s) for s in sizes]
table["batch_size=1 (GB)"] = [
    estimated_memory_gb(*s, tables_per_pass=1) for s in sizes
]
table.round(1)

# %%
# With a cache, for ``fit`` and for each ``predict`` call, with the default
# settings and in GB:

records = []
for size in sizes:
    with_repr = estimated_memory_repr_gb(*size)
    with_kv = estimated_memory_kv_gb(*size)
    records.append(
        (
            *size,
            estimated_memory_gb(*size),
            with_repr["fit"],
            with_repr["predict"],
            with_kv["fit"],
            with_kv["predict"],
        )
    )
cache_columns = [
    "Training rows",
    "Test rows",
    "Features",
    "No cache: predict",
    '"repr": fit',
    '"repr": predict',
    "True: fit",
    "True: predict",
]
pd.DataFrame(records, columns=cache_columns).round(1)

# %%
# Set up a run
# ------------
#
# Install a suitable PyTorch version
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# TabICL runs with PyTorch 2.2 or later. The functions that limit device
# memory are more recent on some hardware, so the version to install depends
# on the device (see `PyTorch versions`_).
#
# For an Intel GPU, install PyTorch from its XPU package index before
# installing TabICL. Support for Intel GPUs is recent and still growing, so
# prefer the latest release there.
#
# .. code-block:: bash
#
#     pip install "torch>=2.10" --index-url https://download.pytorch.org/whl/xpu
#     pip install tabicl
#
# Limit memory on an integrated GPU
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# On an integrated GPU, running out of memory can freeze the system or get the
# process killed instead of raising an error. Set a limit on the allocator
# first, so that an oversized run fails with ``torch.OutOfMemoryError``.
#
# The limit is a fraction of the total memory the device reports. The example
# below allows the device to take what is currently available, minus a reserve
# for the rest of the system, and restores the previous limit afterwards. Use
# ``"cuda"`` in place of ``"xpu"`` for an integrated NVIDIA GPU.
#
# .. code-block:: python
#
#     import psutil
#     import torch
#
#     device = torch.device("xpu")
#     backend = getattr(torch, device.type)
#
#     total = backend.get_device_properties(device).total_memory
#     available = psutil.virtual_memory().available
#     reserve = 4 * 1024**3  # for the rest of the system
#     allowed = backend.memory_reserved(device) + available - reserve
#
#     previous = backend.get_per_process_memory_fraction(device)
#     backend.set_per_process_memory_fraction(min(previous, allowed / total), device)
#     try:
#         proba = clf.predict_proba(X_test)
#     finally:
#         backend.set_per_process_memory_fraction(previous, device)
#
# Where ``get_per_process_memory_fraction`` is missing (see
# `PyTorch versions`_), set the limit once and leave it in place.
#
# Compare ``allowed`` with ``estimated_memory_gb`` before calling ``predict``,
# and `reduce the memory of a prediction`_ if the estimate is larger. The limit
# covers only the memory that PyTorch allocates on the device. The Python
# process itself needs about 1 to 2 GB on top, which the reserve has to cover.
#
# After a prediction, PyTorch keeps freed device memory for reuse. Call
# ``torch.xpu.empty_cache()`` to return it to the system.
#
# Limit memory on the CPU
# ~~~~~~~~~~~~~~~~~~~~~~~
#
# On Linux, a control group (cgroup) limits the memory of a process and of
# everything it starts. With systemd, this needs no administrator rights:
#
# .. code-block:: bash
#
#     systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 python predict.py
#
# ``MemoryMax`` is the limit. ``MemorySwapMax=0`` keeps the process from using
# swap space instead. Start a Jupyter server the same way to limit a notebook.
# A container memory limit, such as ``docker run --memory=8g``, is also a
# cgroup limit.
#
# The limit counts the whole process, including the data and the Python
# interpreter. A process that exceeds it is killed by the operating system and
# gets no Python exception, so compare the limit with ``estimated_memory_gb``
# first.
#
# Reduce the memory of a prediction
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# Apply these in order, and stop at the first that is enough:
#
# 1. Set ``batch_size=1``. This divides the embeddings and the row
#    representations by up to 4.
# 2. Lower ``memory_budget_mb`` to 256. This saves up to 1 GB.
# 3. Store the embeddings outside the device with ``offload_mode``: ``"cpu"``
#    on a discrete GPU, or ``"disk"`` together with ``disk_offload_dir`` on any
#    hardware. The file takes as much disk space as the embeddings would take
#    in memory.
# 4. Lower ``n + t``: predict the test rows in several smaller calls, or
#    subsample the training rows.
#
# Steps 1 and 3 act on the embedding phase. When a single table in in-context
# learning sets the peak, only step 4 reduces it.
#
# Smaller batches can make prediction slower. Raising ``memory_budget_mb`` above
# the default only helps speed, never memory.
#
# .. code-block:: python
#
#     from tabicl import TabICLClassifier
#
#     clf = TabICLClassifier(batch_size=1, memory_budget_mb=256)
#
# Keep ``use_amp`` at its default. On an integrated Intel GPU, turning mixed
# precision off makes the attention memory grow with ``n * (n + t)`` and can
# multiply the peak several times.
#
# Reuse the training rows across predictions
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# For several ``predict`` calls on the same training set, build a cache during
# ``fit``. Check the estimate for ``fit`` first, because the cache is built
# and kept there (see `What a cache changes`_).
#
# .. code-block:: python
#
#     clf = TabICLClassifier(kv_cache="repr")  # or kv_cache=True
#     clf.fit(X_train, y_train)  # runs the model and builds the cache
#     proba = clf.predict_proba(X_test)  # embeds only the test rows

# %%
# Reference
# ---------
#
# Parameters
# ~~~~~~~~~~
#
# .. list-table::
#    :header-rows: 1
#
#    * - Parameter
#      - Default
#      - Effect on memory
#    * - ``batch_size``
#      - 8
#      - Tables processed together: at most 4 with 8 estimators. Scales the
#        embeddings and the row representations.
#    * - ``memory_budget_mb``
#      - 1024
#      - Target memory of one batch in each stage. No further effect below
#        about 150.
#    * - ``offload_mode``
#      - ``None``
#      - ``"cpu"`` or ``"disk"`` (with ``disk_offload_dir``) stores the
#        embeddings outside the device.
#    * - ``kv_cache``
#      - ``False``
#      - ``"repr"`` or ``True`` builds a cache during ``fit``, which stays in
#        memory.
#    * - ``n_estimators``
#      - 8
#      - Number of tables in total. Scales the cache.
#    * - ``use_amp``
#      - ``"auto"``
#      - Mixed precision. Off on the CPU by default. Keep the default.
#
# The sizes of what a prediction holds are in the tables of `Two phases`_ and
# `What a cache changes`_.
#
# Hardware
# ~~~~~~~~
#
# Discrete GPU
#     The limit is the memory of the card, which ``torch.cuda.mem_get_info()``
#     reports. Running out raises ``torch.OutOfMemoryError``.
#     ``offload_mode="cpu"`` moves the embeddings to host memory.
#
# Integrated GPU
#     The device allocates from system memory, so the limit is the memory that
#     is free on the machine, and ``offload_mode="cpu"`` does not help. Running
#     out can freeze the system or get the process killed instead of raising an
#     error, unless a limit is set (see `Limit memory on an integrated GPU`_).
#
# Apple silicon (MPS)
#     Memory is shared with the system as on an integrated GPU. The estimates
#     in this tutorial were not measured on MPS.
#     ``torch.mps.set_per_process_memory_fraction`` sets an allocator limit.
#
# CPU
#     The estimate applies to the memory of the Python process. Mixed precision
#     is off by default on CPU and turning it on saves little. Only
#     ``offload_mode="disk"`` reduces memory. PyTorch has no limit for CPU
#     memory, but the operating system can enforce one (see
#     `Limit memory on the CPU`_).
#
# PyTorch versions
# ~~~~~~~~~~~~~~~~
#
# .. list-table::
#    :header-rows: 1
#
#    * - Hardware
#      - PyTorch
#      - Why
#    * - Integrated Intel GPU
#      - 2.10 or later
#      - ``torch.xpu.set_per_process_memory_fraction`` was added in 2.10.
#        Earlier versions cannot limit the memory of an Intel GPU.
#    * - Integrated NVIDIA GPU
#      - 2.6 or later
#      - The limit can be set in every supported version. Reading it back
#        with ``torch.cuda.get_per_process_memory_fraction`` needs 2.6.
#    * - Apple silicon
#      - 2.2 or later
#      - The limit can be set, but not read back.
#    * - Discrete GPU, CPU
#      - 2.2 or later
#      - A discrete GPU needs no limit, and PyTorch has none for the CPU.

# %%
# Build on the estimates
# ----------------------
#
# Check before predicting
# ~~~~~~~~~~~~~~~~~~~~~~~
#
# In code that receives tables of unknown size, the estimate can choose the
# settings before ``predict`` is called. The function below returns the first
# settings that fit into the available memory, in the order of
# `Reduce the memory of a prediction`_:


def settings_that_fit(n_train, n_test, n_features, available_gb):
    candidates = [
        {"batch_size": 8, "memory_budget_mb": 1024},
        {"batch_size": 1, "memory_budget_mb": 1024},
        {"batch_size": 1, "memory_budget_mb": 256},
    ]
    for settings in candidates:
        needed_gb = estimated_memory_gb(
            n_train,
            n_test,
            n_features,
            tables_per_pass=min(settings["batch_size"], 4),
            memory_budget_mb=settings["memory_budget_mb"],
        )
        if needed_gb <= available_gb:
            return settings
    return None


settings_that_fit(50_000, 5_000, 100, available_gb=8)

# %%
# The result can be passed on, as in ``TabICLClassifier(**settings)``. ``None``
# means that the embeddings have to be offloaded or the table made smaller.
#
# Measure the peak on your hardware
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The estimates are a rule of thumb, not a guarantee. Measure on your own data
# when an estimate is close to the limit. On a GPU:
#
# .. code-block:: python
#
#     import torch
#
#     backend = torch.cuda  # torch.xpu on an Intel GPU
#     backend.reset_peak_memory_stats()
#     proba = clf.predict_proba(X_test)
#     in_use_gb = backend.max_memory_allocated() / 1024**3
#     reserved_gb = backend.max_memory_reserved() / 1024**3
#
# ``in_use_gb`` is the peak of the memory in use. ``reserved_gb`` also counts
# what PyTorch keeps after freeing it, and is what the device reports.
#
# On Apple silicon, ``torch.mps`` has no peak statistics. With PyTorch 2.13 or
# later, use ``torch.accelerator`` in place of ``backend``. Earlier versions
# only report the memory currently in use, with
# ``torch.mps.current_allocated_memory()``.
#
# How the estimates were obtained
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The sizes of the embeddings and the row representations follow from the
# shapes of the tensors. The cost of one table in in-context learning comes
# from the memory estimate that TabICL uses to size its batches. The fixed part
# and the factor of 1.3 on the budget were set from peak-memory measurements of
# ``TabICLClassifier`` on one discrete NVIDIA GPU (up to 64,000 training rows
# and 4,000 features), one integrated Intel GPU (up to 96,000 training rows and
# 2,000 features) and one CPU (up to 5,000 training rows).
#
# The cache sizes also follow from the shapes of the tensors. The estimates
# with a cache were checked on the same two GPUs, up to 24,000 training rows
# and 4,000 features.
#
# In these measurements the estimate was above the measured peak, and it was
# not checked on larger tables. It is deliberately on the high side: it counts
# 1.3 times the budget for a batch, which is the most we measured without
# mixed precision. With mixed precision on a GPU, a batch took about half of
# its budget, and one table in in-context learning about 15 KB per row.

# %%
# When memory runs out
# --------------------
#
# ``torch.OutOfMemoryError``
#     The run needs more than the device has, or more than the limit that was
#     set. `Reduce the memory of a prediction`_.
#
# The process is killed, or the system freezes
#     On an integrated GPU and on the CPU, memory comes from the system, and
#     running out can end this way instead of raising an error. Set a limit
#     first (see `Limit memory on an integrated GPU`_ and
#     `Limit memory on the CPU`_), then `reduce the memory of a prediction`_.
#
# A ``RuntimeWarning`` that starts with ``Batch memory budget for 'tf_icl'``
#     A single table in in-context learning is estimated to exceed
#     ``memory_budget_mb``. The full message reads ``Batch memory budget for
#     'tf_icl' is 1024MB, but one element with seq_len=70000 needs an estimated
#     1510MB``. The prediction continues and takes more than the budget.
#     Lowering the budget does not help: only fewer rows do.
#
# ``fit`` runs out of memory
#     This only happens with ``kv_cache``, where ``fit`` runs the model on the
#     training rows and builds the cache. Compare the memory with
#     ``estimated_memory_repr_gb`` or ``estimated_memory_kv_gb``, use ``"repr"``
#     instead of ``True``, or predict without a cache.
#
# The device reports more memory than is in use, or keeps it after ``predict``
#     PyTorch keeps freed device memory reserved and reuses it for later
#     allocations. ``torch.cuda.empty_cache()`` or ``torch.xpu.empty_cache()``
#     returns it to the system. A cache stays in memory for as long as the
#     fitted estimator exists.
#
# The peak multiplied after turning mixed precision off
#     On an integrated Intel GPU, the attention memory then grows with
#     ``n * (n + t)``. Keep ``use_amp`` at its default.
