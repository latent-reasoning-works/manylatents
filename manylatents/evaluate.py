"""Unified metric evaluation API.

Provides both Hydra-free (registry-based) and Hydra (DictConfig-based)
metric evaluation through a single ``evaluate()`` entry point. Also
contains the cache pre-warming infrastructure (``extract_k_requirements``,
``prewarm_cache``) that was previously in experiment.py.

This module has NO imports from ``manylatents.experiment``.
"""
from __future__ import annotations

import copy as _copy
import inspect
import logging
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from manylatents.metrics.registry import get_metric
from manylatents.outputs import collect_outputs
from manylatents.utils.exceptions import MeasurementUnavailable
from manylatents.utils.metrics import _content_key, compute_eigenvalues, compute_knn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _flatten_metric_result(metric_name: str, raw_result: Any) -> dict[str, Any]:
    """Flatten a metric result into a dict of name->value pairs."""
    if isinstance(raw_result, dict):
        return {f"{metric_name}.{k}": v for k, v in raw_result.items()}
    return {metric_name: raw_result}


def _benchmark_options(benchmark):
    """Validate benchmark keys without filling in omitted defaults."""
    run_keys = ("readers", "folds", "seeds", "n_boot", "n_permutations",
                "alpha", "margin", "max_rows")
    evaluate_keys = ("pre", "fit_scope", "training_cutoff")
    allowed = run_keys + evaluate_keys
    if benchmark is None:
        return {}, {}
    if not isinstance(benchmark, Mapping):
        raise TypeError("benchmark must be a Mapping or None")
    unknown = [key for key in benchmark if key not in allowed]
    if unknown:
        raise ValueError(
            f"Unknown benchmark keys: {unknown!r}; allowed keys: {', '.join(allowed)}"
        )
    return (
        {key: value for key, value in benchmark.items() if key in run_keys},
        {key: value for key, value in benchmark.items() if key in evaluate_keys},
    )


def _read_from(dataset, source: str) -> np.ndarray:
    """Read a target or group source from a dataset as a NumPy array.

    Args:
        dataset: Dataset supplying labels, attributes, or metadata.
        source: ``labels``, ``attr:<name>``, or ``metadata.<column>``.

    Returns:
        Array containing the source values.

    Raises:
        ValueError: If the source is invalid or unavailable.
    """
    import pandas as pd
    import torch

    if source == "labels":
        get_labels = getattr(dataset, "get_labels", None)
        value = get_labels() if callable(get_labels) else None
        if value is None:
            raise ValueError(f"Source {source!r} requires dataset.get_labels() to return labels")
    elif isinstance(source, str) and source.startswith("attr:") and source[5:]:
        try:
            value = getattr(dataset, source[5:])
        except AttributeError as exc:
            raise ValueError(f"Source {source!r} requires a dataset attribute") from exc
    elif isinstance(source, str) and source.startswith("metadata.") and source[9:]:
        metadata = getattr(dataset, "metadata", None)
        if not isinstance(metadata, pd.DataFrame):
            raise ValueError(f"Source {source!r} requires a metadata DataFrame")
        try:
            value = metadata[source[9:]]
        except KeyError as exc:
            raise ValueError(f"Source {source!r} requires a metadata column") from exc
    else:
        raise ValueError(f"Unknown target source: {source!r}")

    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    if isinstance(value, (pd.Series, pd.Index, pd.DataFrame)):
        return value.to_numpy()
    return np.asarray(value)


def _resolve_targets(targets, dataset):
    """Resolve targets against the original dataset before post-fit sampling."""
    from manylatents.benchmarking import Target

    message = (
        'targets must be a Target, a list/tuple of Targets or target specs (mappings), '
        'or "labels"'
    )
    if isinstance(targets, str):
        if targets != "labels":
            raise ValueError(message)
        return [Target("labels", _read_from(dataset, "labels"), kind="categorical")]
    if isinstance(targets, Target):
        return [targets]
    if not isinstance(targets, (list, tuple)):
        raise TypeError(message)
    allowed = ("from", "name", "kind", "role", "source", "groups")
    resolved = []
    for spec in targets:
        if isinstance(spec, Target):
            resolved.append(spec)
            continue
        if not isinstance(spec, Mapping):
            raise TypeError(message)
        unknown = [key for key in spec if key not in allowed]
        if unknown:
            raise ValueError(
                f"Unknown target spec keys: {unknown!r}; allowed keys: {', '.join(allowed)}"
            )
        if "from" not in spec:
            raise ValueError("Target spec requires 'from'")
        source = spec["from"]
        if "kind" not in spec:
            raise ValueError(f"Target spec {source!r} requires 'kind'")
        values = _read_from(dataset, source)
        name = source[5:] if source.startswith("attr:") else source.removeprefix("metadata.")
        options = {key: spec[key] for key in ("kind", "role", "source") if key in spec}
        if "groups" in spec:
            options["groups"] = _read_from(dataset, spec["groups"])
        resolved.append(Target(spec.get("name", name), values, **options))
    return resolved


def _run_targets(embeddings, dataset, targets, options, evaluate_options, n_original, indices):
    """Align target rows and validate representations before running the benchmark."""
    import torch
    from scipy.sparse import issparse
    from manylatents.benchmarking import Representation, run_benchmark

    layers = embeddings if isinstance(embeddings, Mapping) else {"embedding": embeddings}
    fit_scope = evaluate_options.get("fit_scope", "unknown")
    cutoff = evaluate_options.get("training_cutoff")
    meta = {"training_cutoff": cutoff} if cutoff is not None else {}
    representations = [
        Representation(name, array, stage="post", fit_scope=fit_scope, meta=meta)
        for name, array in layers.items()
    ]
    n_rows = representations[0].n_rows
    aligned = []
    for target in targets:
        if indices is not None and target.n_rows == n_original:
            target = replace(
                target, values=target.values[indices],
                groups=target.groups[indices] if target.groups is not None else None,
            )
        if target.n_rows != n_rows:
            raise ValueError(f"Target {target.name!r} row count differs from embeddings")
        aligned.append(target)

    pre_option = evaluate_options.get("pre")
    if pre_option is None:
        data = getattr(dataset, "data", None)
        if torch.is_tensor(data):
            data = data.detach().cpu().numpy()
        numeric_matrix = (
            isinstance(data, np.ndarray) and data.ndim == 2 and data.dtype.kind in "biuf"
        )
        pre_arrays = {"data": data} if numeric_matrix or issparse(data) else {}
        if pre_arrays and "data" in layers:
            raise ValueError(
                "the layer name 'data' is reserved for the dataset's pre representation; "
                "rename the layer, or pass benchmark pre=False or a pre Mapping"
            )
    elif pre_option is False:
        pre_arrays = {}
    elif isinstance(pre_option, Mapping):
        pre_arrays = pre_option
    else:
        raise TypeError("benchmark pre must be None, False, or a Mapping of name to array")

    for name, array in pre_arrays.items():
        if torch.is_tensor(array):
            array = array.detach().cpu().numpy()
        if isinstance(pre_option, Mapping) and indices is not None:
            if not issparse(array):
                array = np.asarray(array)
            if array.ndim > 0 and array.shape[0] == n_original:
                array = array[indices]
        pre = Representation(name, array, stage="pre")
        if pre.n_rows != n_rows:
            if pre_option is None:
                raise ValueError("Dataset data row count differs from embeddings")
            raise ValueError(f"Pre {name!r} row count differs from embeddings")
        representations.append(pre)
    if len(layers) >= 2:
        options = {
            **options,
            "comparisons": ("post_minus_pre", "reader_minus_baseline", "model_minus_model"),
        }
    return run_benchmark(representations, aligned, **options)


# ---------------------------------------------------------------------------
# Cache infrastructure
# ---------------------------------------------------------------------------


def extract_k_requirements(metrics) -> dict:
    """Scan metrics for kNN and spectral requirements, grouped by ``at`` value.

    Args:
        metrics: Either a Dict[str, DictConfig] (Hydra configs from
                 flatten_and_unroll_metrics) or a list[str] (metric registry
                 names from the programmatic API).

    Returns:
        Dict with keys:
            knn: dict mapping at_value -> set of k values needed
            spectral: whether eigendecomposition is needed
    """
    knn: dict[str, set[int]] = {}
    spectral = False

    if isinstance(metrics, list):
        # Registry path -- no ``at`` field, assume embedding
        for name in metrics:
            spec = get_metric(name)
            sig = inspect.signature(spec.func)
            k_val = None
            for param_name in ("k", "n_neighbors"):
                if param_name in spec.params:
                    val = spec.params[param_name]
                    if isinstance(val, (int, float)) and val > 0:
                        k_val = int(val)
                        break
                elif param_name in sig.parameters:
                    default = sig.parameters[param_name].default
                    if default is not inspect.Parameter.empty and isinstance(default, (int, float)) and default > 0:
                        k_val = int(default)
                        break

            if k_val is not None:
                knn.setdefault("embedding", set()).add(k_val)

    else:
        # DictConfig path -- use ``at`` field for routing
        for metric_name, metric_cfg in metrics.items():
            at_value = getattr(metric_cfg, "at", "embedding")

            # Module metrics need eigendecomposition
            if at_value == "module":
                spectral = True

            # Extract k value
            k_val = None
            for param in ("k", "n_neighbors"):
                if hasattr(metric_cfg, param):
                    val = getattr(metric_cfg, param)
                    if isinstance(val, (int, float)) and val > 0:
                        k_val = int(val)
                        break

            if k_val is not None:
                knn.setdefault(at_value, set()).add(k_val)

    return {"knn": knn, "spectral": spectral}


def prewarm_cache(
    metrics,  # Dict[str, DictConfig] or list[str]
    embeddings: np.ndarray,
    dataset,
    module=None,
    knn_cache_dir=None,
    cache: dict | None = None,
    outputs: dict | None = None,
) -> dict:
    """Pre-compute kNN and eigenvalues based on metric requirements.

    Uses the ``at`` field from each metric config to determine which data
    source needs kNN pre-computation.

    Args:
        metrics: Flattened metric configs (Dict[str, DictConfig]) or
            list of metric registry names (list[str]).
        embeddings: Embedding array.
        dataset: Dataset object with .data attribute.
        module: Optional fitted LatentModule.
        knn_cache_dir: Optional directory for disk-persisted dataset kNN.
        cache: Optional pre-existing cache dict. Created if None.
        outputs: Optional dict mapping at_value -> data arrays.
            Allows prewarming for any ``at`` value.

    Returns:
        Populated cache dict.
    """
    reqs = extract_k_requirements(metrics)
    if cache is None:
        cache = {}

    # kNN for each at_value that has requirements
    for at_value, k_set in reqs["knn"].items():
        data = None
        if outputs and at_value in outputs:
            data = outputs[at_value]
        elif at_value == "embedding":
            data = embeddings
        elif at_value == "dataset" and dataset is not None and hasattr(dataset, "data"):
            data = dataset.data

        if data is not None and k_set:
            max_k = max(k_set)
            # Prewarming is speculative (registry kwargs can override defaults).
            # Let the metric validate its actual request against the sample count.
            if max_k >= len(data):
                continue

            # Disk cache for dataset kNN
            if at_value == "dataset" and knn_cache_dir is not None:
                content_hash = _content_key(data)
                npz_path = Path(knn_cache_dir) / "knn" / f"{content_hash}_k{max_k}.npz"
                if npz_path.exists():
                    saved = np.load(npz_path)
                    cache[content_hash] = (max_k, saved["distances"], saved["indices"])
                    logger.info(f"Loaded dataset kNN from disk cache: {npz_path}")
                    continue

            logger.info(f"Pre-warming cache: {at_value} kNN with max_k={max_k}")
            compute_knn(data, k=max_k, cache=cache)

            # Save dataset kNN to disk cache
            if at_value == "dataset" and knn_cache_dir is not None:
                content_hash = _content_key(data)
                knn_dir = Path(knn_cache_dir) / "knn"
                knn_dir.mkdir(parents=True, exist_ok=True)
                npz_path = knn_dir / f"{content_hash}_k{max_k}.npz"
                _, dists, idxs = cache[content_hash]
                np.savez(npz_path, distances=dists, indices=idxs)
                logger.info(f"Saved dataset kNN to disk cache: {npz_path}")

    # Eigenvalues if spectral metrics present
    if reqs["spectral"] and module is not None:
        logger.info("Pre-warming cache: eigenvalue decomposition")
        compute_eigenvalues(module, cache=cache)

    return cache


# ---------------------------------------------------------------------------
# Internal dispatch helpers
# ---------------------------------------------------------------------------


def _evaluate_registry(
    embeddings: np.ndarray,
    *,
    metrics: list[str],
    dataset=None,
    module=None,
    cache: dict,
    **kwargs,
) -> dict[str, Any]:
    """Evaluate metrics resolved from the registry by name.

    Args:
        embeddings: (n_samples, n_features) array.
        metrics: List of metric names or aliases from the registry.
        dataset: Optional dataset object.
        module: Optional fitted LatentModule.
        cache: Shared cache dict (already pre-warmed).
        **kwargs: Additional params forwarded to all metrics.

    Returns:
        Flat dict of metric results. MeasurementUnavailable is stored under
        the metric's name without a traceback; other metrics still run.
    """
    results: dict[str, Any] = {}
    for name in metrics:
        spec = get_metric(name)
        try:
            raw_result = spec(
                embeddings=embeddings,
                dataset=dataset,
                module=module,
                cache=cache,
                **kwargs,
            )
        except MeasurementUnavailable as exc:
            results[name] = exc.with_traceback(None)
            continue
        results.update(_flatten_metric_result(name, raw_result))
    return results


def _evaluate_hydra(
    embeddings: np.ndarray,
    *,
    metrics: dict,
    outputs: dict[str, Any],
    dataset=None,
    module=None,
    cache: dict,
) -> dict[str, Any]:
    """Evaluate metrics from Hydra DictConfig with ``at`` field routing.

    Args:
        embeddings: (n_samples, n_features) array.
        metrics: Dict[str, DictConfig] from flatten_and_unroll_metrics.
        outputs: Dict mapping output names to data arrays.
        dataset: Optional dataset object.
        module: Optional fitted LatentModule.
        cache: Shared cache dict (already pre-warmed).

    Returns:
        Flat dict of metric results (with ColormapInfo viz metadata).
        Metrics that raise MeasurementUnavailable retain that exception under
        their own name without a traceback; other metrics still run.
        Each sweep must have at least one measurable entry;
        successes from other metrics do not make an unavailable sweep valid.
    """
    import hydra as _hydra
    from omegaconf import open_dict
    from manylatents.callbacks.embedding.base import ColormapInfo

    results: dict[str, Any] = {}
    sweep_entries: dict[str, list[str]] = {}
    measured_sweeps: set[str] = set()
    for metric_name, metric_cfg in metrics.items():
        # Read and pop 'at' before instantiation so it is not passed to the
        # metric function as a keyword argument.
        cfg_copy = _copy.deepcopy(metric_cfg)
        with open_dict(cfg_copy):
            sweep_group = cfg_copy.pop("_sweep_group_", None)
        if sweep_group is not None:
            sweep_entries.setdefault(sweep_group, []).append(metric_name)
        at_value = getattr(cfg_copy, "at", "embedding")  # default for safety
        if hasattr(cfg_copy, "at"):
            try:
                delattr(cfg_copy, "at")
            except (AttributeError, TypeError):
                pass  # read-only struct flags -- safe to ignore

        # Resolve primary data from outputs dict
        if at_value == "module":
            # Module metrics don't substitute the embeddings kwarg
            primary_data = None
        else:
            primary_data = outputs.get(at_value)
            if primary_data is None:
                algo_name = type(module).__name__ if module else "unknown"
                if sweep_group is not None:
                    results[metric_name] = MeasurementUnavailable(
                        f"Metric '{metric_name}': output '{at_value}' not available from {algo_name}"
                    )
                    continue
                logger.warning(
                    f"Skipping metric '{metric_name}': output '{at_value}' "
                    f"not available from {algo_name}. "
                    f"Check that the algorithm produces this output."
                )
                continue

        metric_fn = _hydra.utils.instantiate(cfg_copy)

        # Call with standard signature -- route primary data to embeddings kwarg
        try:
            raw_result = metric_fn(
                embeddings=primary_data if primary_data is not None else embeddings,
                dataset=dataset,
                module=module,
                cache=cache,
            )
        except MeasurementUnavailable as exc:
            results[metric_name] = exc.with_traceback(None)
            continue

        if sweep_group is not None:
            measured_sweeps.add(sweep_group)

        # Unpack (value, ColormapInfo) tuples from metrics that provide viz metadata
        if (
            isinstance(raw_result, tuple)
            and len(raw_result) == 2
            and isinstance(raw_result[1], ColormapInfo)
        ):
            value, viz_info = raw_result
            results[metric_name] = value
            results[f"{metric_name}__viz"] = viz_info
        else:
            results.update(_flatten_metric_result(metric_name, raw_result))

    for group, entries in sweep_entries.items():
        if group not in measured_sweeps:
            reasons = "; ".join(f"{name}: {results[name]}" for name in entries)
            raise MeasurementUnavailable(f"Metric sweep '{group}' has no measurable values: {reasons}")
    return results


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def evaluate(
    embeddings: np.ndarray | Mapping[str, Any],
    *,
    dataset=None,
    module=None,
    metrics=None,
    sampling: dict | None = None,
    cache_dir: str | None = None,
    cache: dict | None = None,
    targets=None,
    benchmark: dict | None = None,
    **kwargs,
) -> dict[str, Any]:
    """Unified metric evaluation entry point.

    Handles both ``list[str]`` (registry names from the programmatic API)
    and ``dict[str, DictConfig]`` (Hydra configs from
    ``flatten_and_unroll_metrics``).

    Args:
        embeddings: (n_samples, n_features) array or tensor, or a Mapping of
            layer names to arrays or tensors. Layers require targets and
            metrics=None, and do not support post-fit sampling.
        dataset: Dataset object with ``.data`` attribute.
        module: Optional fitted LatentModule.
        metrics: Either a list[str] of registry metric names or a
            dict[str, DictConfig] of Hydra metric configs.
        sampling: Optional dict mapping output names to already-instantiated
            sampler objects for post-fit sampling.
        cache_dir: Optional directory for disk-persisted kNN caches.
        cache: Optional shared cache dict. Created internally if None.
        targets: A ``manylatents.benchmarking.Target``, a list/tuple of them, or
            ``"labels"`` from dataset.get_labels(). Adds a benchmark of the
            embedding and available dataset data; never forwarded to metrics.
            A list/tuple of target specs can read labels, attributes, or metadata columns.
        benchmark: Optional Mapping with keys readers, folds, seeds, n_boot,
            n_permutations, alpha, margin, max_rows, pre, fit_scope, training_cutoff.
            The first eight keys are run_benchmark options. pre=None uses numeric
            dataset data; pre=False omits pre representations; a Mapping supplies
            named pre arrays instead of dataset data. fit_scope sets every post
            representation's fit scope, defaulting to "unknown". A non-None
            training_cutoff is stored in every post representation's metadata.
            Requires targets. Omitted keys use defaults; never forwarded to metrics.
        **kwargs: Additional params forwarded to metrics (registry path only).

    Returns:
        Flat dict of metric results, plus ``"benchmark"`` holding a
        BenchmarkResult when targets are given. Sampling also aligns targets.
    """
    import torch

    if isinstance(embeddings, Mapping):
        if targets is None or metrics is not None:
            raise ValueError("a mapping of layers needs targets and metrics=None")
        if sampling is not None:
            raise ValueError("post-fit sampling is not supported with a mapping of layers")
        if not embeddings:
            raise ValueError("a mapping of layers must not be empty")
        embeddings = {
            name: array.detach().cpu().numpy() if torch.is_tensor(array) else array
            for name, array in embeddings.items()
        }
        for name, array in embeddings.items():
            if not hasattr(array, "shape"):
                raise TypeError(
                    f"layer {name!r} must be an array or a tensor, not {type(array).__name__}"
                )

    if benchmark is not None and targets is None:
        raise ValueError("benchmark requires targets")
    if targets is not None:
        options, evaluate_options = _benchmark_options(benchmark)
        targets = _resolve_targets(targets, dataset)
        n_original = (next(iter(embeddings.values())).shape[0]
                      if isinstance(embeddings, Mapping) else len(embeddings))

    if metrics is None and targets is None:
        return {}

    # Ensure embeddings are numpy
    if torch.is_tensor(embeddings):
        if targets is not None:
            embeddings = embeddings.detach()
        embeddings = embeddings.cpu().numpy()
        logger.debug(f"Converted embeddings from tensor to numpy: {embeddings.shape}")

    if cache is None:
        cache = {}

    # Build outputs dict for routing
    outputs: dict[str, Any] = {}
    if dataset is not None and hasattr(dataset, "data"):
        outputs["dataset"] = dataset.data
    outputs["embedding"] = embeddings
    if module is not None:
        outputs["module"] = module
        # The SAME collect as experiment.py's — this is the second merge point, and it is
        # the one `at: <key>` routing reads from (`data = outputs[at_value]` below). Once
        # the subclass overrides stopped calling super().extra_outputs(), reading
        # `module.extra_outputs()` here would have made `at: affinity` resolve to nothing
        # for PCA/Reeb/SelectiveCorrection while still working for PHATE/UMAP/tSNE — a
        # silent, per-algorithm hole in the routing surface.
        outputs.update(collect_outputs(module))

    # --- Post-fit sampling: dynamic over outputs dict ---
    embedding_sample_indices = None
    if sampling is not None:
        for output_name, sampler in sampling.items():
            if output_name == "dataset":
                continue  # pre-fit sampling handled upstream
            if output_name not in outputs or not isinstance(outputs[output_name], np.ndarray):
                continue
            indices = sampler.get_indices(outputs[output_name])
            outputs[output_name] = outputs[output_name][indices]
            logger.info(f"Post-fit sampling on '{output_name}': {len(indices)} samples using {type(sampler).__name__}")
            if output_name == "embedding":
                embedding_sample_indices = indices
        # If embedding was sampled, slice dataset to matching indices
        if embedding_sample_indices is not None and dataset is not None and hasattr(dataset, "data"):
            from manylatents.utils.sampling import _subsample_dataset_metadata
            dataset = _subsample_dataset_metadata(dataset, embedding_sample_indices)
            outputs["dataset"] = dataset.data
        # Sync local var with sampled output
        embeddings = outputs["embedding"]

    # Log dataset capabilities
    if dataset is not None:
        from manylatents.data.capabilities import log_capabilities
        log_capabilities(dataset)

    # --- Dispatch based on metrics type ---
    if metrics is None:
        result = {}
    elif isinstance(metrics, list):
        # Registry path (programmatic API)
        prewarm_cache(metrics, embeddings, dataset, module, cache=cache)
        result = _evaluate_registry(
            embeddings,
            metrics=metrics,
            dataset=dataset,
            module=module,
            cache=cache,
            **kwargs,
        )
    else:
        # Hydra DictConfig path
        prewarm_cache(
            metrics, embeddings, dataset, module,
            knn_cache_dir=cache_dir, cache=cache, outputs=outputs,
        )
        result = _evaluate_hydra(
            embeddings,
            metrics=metrics,
            outputs=outputs,
            dataset=dataset,
            module=module,
            cache=cache,
        )

    if targets is not None:
        result["benchmark"] = _run_targets(
            embeddings, dataset, targets, options, evaluate_options,
            n_original, embedding_sample_indices,
        )
    return result


def evaluate_metrics(
    embeddings: np.ndarray,
    *,
    metrics: list[str],
    module: object | None = None,
    dataset: object | None = None,
    cache: dict | None = None,
    targets=None,
    benchmark: dict | None = None,
    **kwargs,
) -> dict[str, Any]:
    """Evaluate named metrics on embeddings without Hydra.

    Backward-compatible alias for ``evaluate()`` with ``list[str]`` metrics.

    Args:
        embeddings: (n_samples, n_features) array.
        metrics: List of metric names or aliases from the registry.
        module: Optional fitted LatentModule (for module-context metrics).
        dataset: Optional dataset object (for dataset-context metrics).
        cache: Optional shared cache dict. Created internally if None.
            Pass a dict to share kNN/eigenvalue caches across calls.
        targets: As in ``evaluate()``.
        benchmark: As in ``evaluate()``.
        **kwargs: Additional params forwarded to all metrics.

    Returns:
        Flat dict of metric results. Dict-returning metrics are flattened
        with dotted keys (e.g., "k_eff.mean_k_eff").
    """
    return evaluate(
        embeddings,
        metrics=metrics,
        module=module,
        dataset=dataset,
        cache=cache,
        targets=targets,
        benchmark=benchmark,
        **kwargs,
    )
