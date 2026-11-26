2.2.1
=====

Behaviour changes
-----------------

- Auto-batching on accelerators sizes batches from a fixed memory budget:
  `base_budget_mb + memory_fraction × total device memory`, with the same formula on
  every device class, including integrated GPUs (Intel XPU, CUDA) and Apple Silicon MPS.
  `memory_fraction` is the share of **total** device memory added to the flat base and
  defaults to `0.10`; the flat base itself is now the inference config option
  `base_budget_mb` (default `1024.0` MB), accepted per stage alongside
  `memory_fraction`. Total device memory is fetched once per device for the whole
  process from the backend's own API, so sizing no longer synchronizes the device,
  flushes the allocator cache or reads free memory before each prediction. The
  unified-memory protections introduced by
  [#179](https://github.com/soda-inria/tabicl/pull/179) are deliberately withdrawn here
  and deferred to the larger overhaul: after this change the only protection on a
  unified-memory device is the static budget plus the out-of-memory retry, which halves
  the batch size down to one element. The dynamic clamp of the budget against the
  currently available host RAM is gone, and so is the allocator ceiling that made an
  oversized allocation raise `torch.OutOfMemoryError` -- `unified_memory_safety_factor`
  is removed with it. On integrated GPUs an overshoot that the allocator would
  previously have refused is now handled by the OS, up to and including the process
  being killed without a traceback. That is the owner's accepted trade-off, recorded
  here, not an oversight. A sequence that exceeds the budget even as a single element
  warns instead of silently overshooting.

- `offload="auto"` compares the output size against the same static budget, with
  `auto_offload_threshold` setting the share of the budget an output may occupy while it
  stays on the device. Set `memory_fraction` (or an explicit `offload` mode) to tune both.

- Auto-batching now also runs on CPU, with the same formula and no CPU-specific constant
  or knob: `base_budget_mb + memory_fraction × CPU total memory`. `torch.cpu` exposes no
  device memory API, so the CPU total is the physical RAM clipped to this process's
  cgroup memory limit —
  `min(psutil.virtual_memory().total, cgroup memory.max / memory.limit_in_bytes)`, read
  once per process like any other device total. Both figures are static: the cgroup
  *limit*, never its remaining headroom, so the CPU sizing path reads no free memory and
  does not depend on how busy the machine is. CPU outputs are written into a plain host
  tensor, and `offload` settings are ignored for CPU execution because a GPU→CPU copy, a
  pinned buffer and disk offload have no meaning when the output is already in host
  memory. A CPU allocation failure arrives as `MemoryError` rather than
  `torch.OutOfMemoryError`, and the halving retry now catches both. As on
  unified-memory accelerators, an allocation large enough to make the kernel OOM-kill the
  process (SIGKILL) cannot be caught by any handler: static sizing plus the retry protect
  a CPU run only up to that point.

Bug fixes
---------

- Fix numpy `bool` columns of a pandas DataFrame being silently dropped with pandas >= 3.1. They
  are now ordinal-encoded like the other categorical columns, and columns that are dropped because
  of their dtype now raise a warning listing their dtypes. ([PR#190](https://github.com/soda-inria/tabicl/pull/190))

- Fix storing a `kv_cache="repr"` cache on an accelerator when the row representations are
  offloaded to CPU memory or disk (`ROW_CONFIG` offload settings, or the fallback when they do not
  fit on the device), which failed with a device mismatch error. ([PR#181](https://github.com/soda-inria/tabicl/pull/181))

- Fix predictions changing when inference retries with smaller batches after running out of GPU
  memory: the label embeddings were added in place to the in-context learning inputs, so batches
  that had already run got them added a second time. ([PR#185](https://github.com/soda-inria/tabicl/pull/185))

- Fix `TabICLRegressor.predict(output_type="variance")` returning incorrectly scaled values.
  Variance now scales by the squared target scale without adding the target mean.
  ([PR#189](https://github.com/soda-inria/tabicl/pull/189))

Performance
-----------

- Speed up `fit` on tables with many features: the Latin-square feature shuffles are built without
  recursion. The ensembles and predictions are unchanged. ([PR#196](https://github.com/soda-inria/tabicl/pull/196))

Maintenance
-----------

- Add a CI job that runs the tests with the minimum dependency versions declared in
  `pyproject.toml`. It showed that finetuning was broken with torch 2.2 and scikit-learn 1.3
  and SHAP explanations with shapiq 1.0, which are now supported. ([PR#182](https://github.com/soda-inria/tabicl/pull/182))


2.2.0
=====

New features
------------

- Add TabICLv2 pre-training code (`python -m tabicl.train`): quantile regression training via a
  pinball loss (`--regression_method quantile`) in addition to classification, and the Muon
  optimizer (`--muon True`) alongside AdamW. The training CLI now also exposes the `graph_scm`
  prior options, layernorm-without-bias (`--norm_type layernorm_nobias`), SSMax
  (`--col_ssmax`/`--icl_ssmax` with `--ssmax_type`), feature grouping and target-aware embeddings
  (`--col_feature_group`, `--col_target_aware`, `--col_affine`), the RoPE variant
  (`--row_rope_interleaved`; v1 interleaved by default, v2 uses `False`), residual initialization
  (`--zero_init`; v2 uses `False`), FlashAttention-3 during training (`--use_flash_attn3`;
  the v2 recipe enables it for stages 2 and 3 only). The cuDNN SDPA backend is now
  automatically disabled during training (slower than Flash Attention on Hopper). `--dtype` now
  supports `bfloat16` in addition to `float16`/`float32`; the GradScaler is only enabled when the
  computation graph contains a float16 path (either float16, 
  or float32 with FlashAttention-3 enabled since it runs in float16 then). 
  All CLI defaults reproduce the TabICLv1 model
  configuration; resuming a run re-seeds the data stream with the current step.
  ([PR#135](https://github.com/soda-inria/tabicl/pull/135))

- Remove the GluonTS dependency from the forecasting module. ([PR#108](https://github.com/soda-inria/tabicl/pull/108), @daidahao)

- Improve non-CUDA GPU inference reliability and performance (including XPU and Apple Silicon MPS): inference now consistently runs on the configured backend device, uses backend-appropriate autocast, and queries available memory plus async stream/event primitives through backend-agnostic `torch.<backend>` APIs (with safe synchronous fallbacks when async is unavailable). This fixes pathological auto-batch sizing (e.g. batch size forced to 1) and restores expected accelerated inference behavior on supported non-CUDA GPU backends. MPS now uses the same AMP, auto-batching, and memory-aware inference path as other accelerators instead of falling back to the CPU path. `use_amp="auto"` is device-aware (off on CPU; size heuristic on CUDA/XPU/MPS), and float16 KV caches are kept on MPS when AMP is enabled. When `device=None`, estimators now default to CUDA when available, otherwise XPU, then MPS, and then CPU. ([PR#144](https://github.com/soda-inria/tabicl/pull/144))

Bug fixes
---------

- Respect cgroup memory limits when estimating available CPU memory at inference, so
  ``offload="auto"`` inside Docker or Kubernetes does not treat host RAM as free and get
  OOM-killed with no traceback. ([PR#152](https://github.com/soda-inria/tabicl/pull/152))

- Fix the pre-training `GradScaler` being disabled for `--dtype float32 --use_flash_attn3 True` (the TabICLv2 stage 2 and 3 recipes), which degraded pre-training quality: FlashAttention-3 runs its backward pass in `float16` there, so loss scaling is still needed. (reported by @wangzhengli in [#153](https://github.com/soda-inria/tabicl/issues/153))

- Finetuning now supports string/categorical features in DataFrames, matching the behavior of the base `TabICLClassifier` and `TabICLRegressor`. Previously, `FinetunedTabICLClassifier` and `FinetunedTabICLRegressor` would raise `ValueError: could not convert string to float` when the input contained categorical columns. ([PR#151](https://github.com/soda-inria/tabicl/pull/151); reported by @zehua-jerry-yu in [#118](https://github.com/soda-inria/tabicl/issues/118))

- Fix `DatetimeEncoder` sin/cos encoding off-by-one error that caused the first and last elements of a period to map to identical angles (e.g. Monday and Sunday getting the same encoding). The denominator was incorrectly `p-1` instead of `p`. ([PR#151](https://github.com/soda-inria/tabicl/pull/151); reported by @christophM in [#136](https://github.com/soda-inria/tabicl/issues/136))

- Fix `float16` input arrays crashing during Yeo-Johnson normalization in the preprocessing pipeline. The `PreprocessingPipeline` now upcasts `float16` to `float32` before fitting/transforming, avoiding scipy's narrow-exponent bound error. ([PR#151](https://github.com/soda-inria/tabicl/pull/151); reported by @SebastienMelo in [#140](https://github.com/soda-inria/tabicl/issues/140))

- Fix `predict_proba`/`predict` crashing with `TypeError` when a categorical column is all-NaN in the prediction batch. Removed the batch-global all-NaN feature-masking detection from the prediction path — it was intended for SHAP but did not work correctly with SHAP's coalition batching, and made predictions depend on batch composition. All-NaN columns now flow through normal preprocessing (OrdinalEncoder/SimpleImputer handle NaN natively). ([PR#151](https://github.com/soda-inria/tabicl/pull/151); reported by @Innixma in [#143](https://github.com/soda-inria/tabicl/issues/143))

- Fix PyTorch autograd error when fine-tuning with partial module freezing (e.g. `freeze_col=True, freeze_row=True, freeze_icl=False`). An in-place operation on a tensor view from frozen modules conflicted with autograd; resolved by detaching before the in-place write. ([PR#151](https://github.com/soda-inria/tabicl/pull/151); reported by @denisfouchard in [#128](https://github.com/soda-inria/tabicl/issues/128))

- When unpickling a TabICL estimator, the fitted attributes `device_`, `model_`, etc. are only set if the pickled model was fitted. ([PR#121](https://github.com/soda-inria/tabicl/pull/121), @jeromedockes)

- Fix `get_state`/`set_state` for `model_kv_cache_`. ([PR#124](https://github.com/soda-inria/tabicl/pull/124), @jeromedockes)

- Fix default behaviour on NumPy arrays with string-valued columns. ([PR#123](https://github.com/soda-inria/tabicl/pull/123), @marineLM)

- `n_threads` is now set to the minimum of `n_logical_cores` and `n_jobs`, rather than maximum. ([PR#107](https://github.com/soda-inria/tabicl/pull/107), @douglas-boubert)

- Keep all-NaN columns in `SimpleImputer` so `predict_proba` does not crash on datasets where an entire feature is missing at prediction time. ([PR#148](https://github.com/soda-inria/tabicl/pull/148), @axsaucedo)

- Fix `UnicodeEncodeError` in fine-tuning tutorials on Windows. ([PR#141](https://github.com/soda-inria/tabicl/pull/141), @maxdemarzi)

- Fix `mix_probs` key in `SCMPrior`. ([PR#106](https://github.com/soda-inria/tabicl/pull/106), @nightcityblade)

- Fix `early_stopping=False` silently discarding all fine-tuning updates: `best_state` was only updated inside the early-stopping branch, so disabling early stopping caused the pretrained weights to be restored after training. ([PR#151](https://github.com/soda-inria/tabicl/pull/151), @dholzmueller)

- Fix `IndexError: Cannot choose from an empty sequence` crash when all input features are constant. The `UniqueFeatureFilter` now preserves at least one feature when all would otherwise be removed, allowing the model to gracefully degrade to predicting the target's marginal distribution instead of crashing. ([PR#150](https://github.com/soda-inria/tabicl/pull/150), @klemens-floege)

Documentation
-------------

- Document `skrub.tabular_pipeline`'s new support for TabICL. ([PR#139](https://github.com/soda-inria/tabicl/pull/139), @ashwinvis)

- Remove ambiguity on classification/regression in README. ([PR#134](https://github.com/soda-inria/tabicl/pull/134), @MarieSacksick)

- Fix broken star history chart in README. ([PR#149](https://github.com/soda-inria/tabicl/pull/149), @FaintFlower)

Maintenance
-----------

- Rename prior config variables for consistency. ([PR#105](https://github.com/soda-inria/tabicl/pull/105), @ChristopheMuller)

- Add `pytest` to the `test` dependency group. ([PR#122](https://github.com/soda-inria/tabicl/pull/122), @jeromedockes)


2.1.1
=====

New features
------------

- Add fine-tuning support for TabICL via `FinetunedTabICLClassifier` and `FinetunedTabICLRegressor`: full PyTorch training loop with AdamW, cosine-warmup schedule, early stopping, gradient clipping, AMP, DDP, partial module freezing, and checkpointing in the pre-training schema. ([PR#101](https://github.com/soda-inria/tabicl/pull/101), @JingangQu)


2.1.0
=====

New features
------------

- Add SHAP and ShapIQ support with NaN-based feature masking to explain TabICL predictions, plus a dedicated tutorial and a faster SHAP path. ([PR#90](https://github.com/soda-inria/tabicl/pull/90))

- Add support for some unsupervised learning tasks. ([PR#82](https://github.com/soda-inria/tabicl/pull/82))

- Add support for raw quantiles (direct outputs of TabICL) in regression, enabling native quantile regression without post-hoc calibration. ([PR#42](https://github.com/soda-inria/tabicl/pull/42))

- Add preprocessing for NumPy array inputs, consistent with existing behavior for Pandas inputs: ordinal encoding for categorical features, mean imputation for numerical features, and encoding missing values as a separate category for categorical columns. ([PR#51](https://github.com/soda-inria/tabicl/pull/51))

API changes
-----------

- Clarify the public vs. private API boundary following scikit-learn conventions. Internal modules are now prefixed with an underscore (`_model`, `_sklearn`, `_unsupervised`, etc.); import public estimators (`TabICLClassifier`, `TabICLRegressor`, `TabICLForecaster`) from the top-level `tabicl` package. ([PR#84](https://github.com/soda-inria/tabicl/pull/84))

Performance
-----------

- Replace broadcasting with `searchsorted` in `QuantileDistribution` for faster quantile evaluation.

Documentation
-------------

- New documentation site built with Sphinx + Sphinx Gallery and published on Read the Docs, including a redesigned landing page. ([PR#52](https://github.com/soda-inria/tabicl/pull/52), [PR#54](https://github.com/soda-inria/tabicl/pull/54), [PR#58](https://github.com/soda-inria/tabicl/pull/58), [PR#60](https://github.com/soda-inria/tabicl/pull/60), [PR#67](https://github.com/soda-inria/tabicl/pull/67), [PR#81](https://github.com/soda-inria/tabicl/pull/81))

- Add a project logo. ([PR#74](https://github.com/soda-inria/tabicl/pull/74))

- New tutorials: quantile regression ([PR#61](https://github.com/soda-inria/tabicl/pull/61)), probabilistic classification ([PR#73](https://github.com/soda-inria/tabicl/pull/73)), time series forecasting ([PR#77](https://github.com/soda-inria/tabicl/pull/77)), and skrub integration with string-handling fixes ([PR#78](https://github.com/soda-inria/tabicl/pull/78)).

Maintenance
-----------

- Tweak dependency management and test against the development versions of dependencies in CI. ([PR#53](https://github.com/soda-inria/tabicl/pull/53), [PR#63](https://github.com/soda-inria/tabicl/pull/63))

- Set explicit read permissions in CI workflows. ([PR#76](https://github.com/soda-inria/tabicl/pull/76))

2.0.3
=====

- Drop Python 3.9 support and now requires Python >= 3.10

- `kv_cache` moved from `fit()` to `__init__()` following scikit-learn convention. `kv_cache` is now a constructor parameter for both `TabICLClassifier` and `TabICLRegressor`.

- `TabICLForecaster` API changes — `output_selection` renamed to `point_estimate`

- Fix KV cache dtype mismatch. When AMP is enabled, cached projections stored in float16 caused errors when loaded on CPU/MPS/CUDA without AMP. The cache is now auto-upcast to float32 during loading.

- Refactor time series forecasting module
