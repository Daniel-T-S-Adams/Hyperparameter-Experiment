import itertools
import math
import random
from typing import Dict, List, Tuple


def _sample_log_uniform(rng: random.Random, min_val: float, max_val: float) -> float:
    log_min = math.log(min_val)
    log_max = math.log(max_val)
    return math.exp(rng.uniform(log_min, log_max))


def _sample_uniform(rng: random.Random, min_val: float, max_val: float) -> float:
    return rng.uniform(min_val, max_val)


def _sample_parameter(rng: random.Random, cfg: Dict) -> float:
    if "choices" in cfg:
        return float(rng.choice(cfg["choices"]))

    scale = cfg.get("scale", "uniform")
    if scale == "log":
        return _sample_log_uniform(rng, cfg["min"], cfg["max"])
    if scale == "uniform":
        return _sample_uniform(rng, cfg["min"], cfg["max"])

    raise ValueError(f"Unsupported scale '{scale}' in search space config")


def _transform_value(value: float, cfg: Dict) -> float:
    scale = cfg.get("scale", "uniform")
    if scale == "log":
        return math.log(value)
    if scale == "uniform":
        return value
    raise ValueError(f"Unsupported scale '{scale}' in search space config")


def _inverse_transform_value(value: float, cfg: Dict) -> float:
    scale = cfg.get("scale", "uniform")
    if scale == "log":
        return math.exp(value)
    if scale == "uniform":
        return value
    raise ValueError(f"Unsupported scale '{scale}' in search space config")


def _linspace(start: float, stop: float, count: int) -> List[float]:
    if count <= 0:
        raise ValueError("Grid counts must be positive integers.")
    if count == 1:
        return [(start + stop) / 2.0]
    step = (stop - start) / (count - 1)
    return [start + step * idx for idx in range(count)]


def get_searchable_parameters(search_space: Dict, optimizer_name: str) -> Dict[str, Dict]:
    parameters = {}

    optimizer_space = search_space.get(optimizer_name)
    if optimizer_space is None:
        raise ValueError(
            f"Search space does not define parameters for optimizer '{optimizer_name}'."
        )
    parameters.update(optimizer_space)

    model_space = search_space.get("model", {})
    parameters.update(model_space)
    return parameters


def sample_hyperparameters(
    search_space: Dict,
    optimizer_name: str,
    rng: random.Random,
) -> Dict[str, float]:
    parameter_space = get_searchable_parameters(search_space, optimizer_name)
    return {
        name: _sample_parameter(rng, cfg)
        for name, cfg in parameter_space.items()
    }


def build_grid_trials(
    parameter_space: Dict[str, Dict],
    grid_sizes: Dict[str, int],
    bounds: Dict[str, Tuple[float, float]] | None = None,
) -> tuple[List[Dict[str, object]], Dict[str, List[float]]]:
    if set(grid_sizes.keys()) != set(parameter_space.keys()):
        raise ValueError(
            "Grid sizes must be provided for exactly the searchable parameters: "
            f"{list(parameter_space.keys())}"
        )

    axes = {}
    for name, cfg in parameter_space.items():
        count = int(grid_sizes[name])
        if count <= 0:
            raise ValueError(f"Grid size for '{name}' must be positive.")
        lower, upper = bounds.get(name, (cfg["min"], cfg["max"])) if bounds else (
            cfg["min"],
            cfg["max"],
        )
        transformed_values = _linspace(
            _transform_value(float(lower), cfg),
            _transform_value(float(upper), cfg),
            count,
        )
        axes[name] = [
            _inverse_transform_value(transformed_value, cfg)
            for transformed_value in transformed_values
        ]

    param_names = list(parameter_space.keys())
    trials = []
    axis_entries = [list(enumerate(axes[name])) for name in param_names]
    for axis_choice in itertools.product(*axis_entries):
        hparams = {}
        grid_indices = {}
        for name, (index, value) in zip(param_names, axis_choice):
            hparams[name] = float(value)
            grid_indices[name] = int(index)
        trials.append({"hparams": hparams, "grid_indices": grid_indices})

    return trials, axes


def build_refinement_trials(
    parameter_space: Dict[str, Dict],
    coarse_axes: Dict[str, List[float]],
    best_indices: Dict[str, int],
    refinement_grid_sizes: Dict[str, int],
) -> tuple[List[Dict[str, object]], Dict[str, List[float]]]:
    refinement_bounds = {}

    for name, cfg in parameter_space.items():
        values = coarse_axes[name]
        if not values:
            raise ValueError(f"Coarse grid for '{name}' is empty.")
        best_index = int(best_indices[name])
        transformed_values = [_transform_value(value, cfg) for value in values]

        if len(values) == 1:
            lower = transformed_values[0]
            upper = transformed_values[0]
        elif best_index == 0:
            lower = transformed_values[0]
            upper = (transformed_values[0] + transformed_values[1]) / 2.0
        elif best_index == len(values) - 1:
            lower = (transformed_values[-2] + transformed_values[-1]) / 2.0
            upper = transformed_values[-1]
        else:
            lower = (transformed_values[best_index - 1] + transformed_values[best_index]) / 2.0
            upper = (transformed_values[best_index] + transformed_values[best_index + 1]) / 2.0

        refinement_bounds[name] = (
            _inverse_transform_value(lower, cfg),
            _inverse_transform_value(upper, cfg),
        )

    return build_grid_trials(
        parameter_space=parameter_space,
        grid_sizes=refinement_grid_sizes,
        bounds=refinement_bounds,
    )
