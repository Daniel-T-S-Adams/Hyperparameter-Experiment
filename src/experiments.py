import os
import random
from typing import Dict, List

import torch
import yaml

from .data import create_dataloaders, get_datasets
from .model import MLP
from .reporting import (
    compute_stats,
    load_dicts_csv,
    running_best,
    save_search_seed_loss_plot,
    save_dicts_csv,
    save_history_csv,
    save_plot,
)
from .search import (
    build_grid_trials,
    build_refinement_trials,
    get_searchable_parameters,
    sample_hyperparameters,
)
from .train import evaluate, train_with_early_stopping
from .utils import ensure_dir, save_yaml, set_seed


def _architecture_name(layers: List[int]) -> str:
    layer_str = "x".join(str(l) for l in layers)
    return f"mlp_{len(layers)}x_{layer_str}"


def generate_architectures(arch_cfg: Dict) -> List[Dict]:
    architectures: List[Dict] = []

    layer_keys = [key for key in arch_cfg.keys() if key.endswith("_layer_widths")]
    for key in layer_keys:
        for layers in arch_cfg[key]:
            architectures.append(
                {
                    "name": _architecture_name(layers),
                    "layers": layers,
                }
            )

    return architectures


def _dataset_signature(dataset_info: Dict) -> Dict:
    return {
        "name": dataset_info.get("name"),
        "class_subset": dataset_info.get("class_subset"),
        "label_map": dataset_info.get("label_map"),
        "num_classes": dataset_info.get("num_classes"),
        "input_shape": dataset_info.get("input_shape"),
    }


def _legacy_full_mnist_dataset_info() -> Dict:
    return {
        "name": "mnist",
        "class_subset": None,
        "label_map": {label: label for label in range(10)},
        "num_classes": 10,
        "input_shape": [1, 28, 28],
    }


def _load_search_meta(search_dir: str) -> Dict:
    search_meta_path = os.path.join(search_dir, "search_meta.yaml")
    if not os.path.exists(search_meta_path):
        return {"dataset": _legacy_full_mnist_dataset_info()}

    with open(search_meta_path, "r", encoding="utf-8") as f:
        search_meta = yaml.safe_load(f) or {}
    search_meta.setdefault("dataset", _legacy_full_mnist_dataset_info())
    return search_meta


def _assert_transfer_dataset_compatibility(current_dataset: Dict, search_dataset: Dict) -> None:
    current_signature = _dataset_signature(current_dataset)
    search_signature = _dataset_signature(search_dataset)
    if current_signature != search_signature:
        raise ValueError(
            "Transfer dataset mismatch between current config and search artifacts: "
            f"current={current_signature}, search={search_signature}"
        )


def _resolve_model_hyperparameters(cfg: Dict, hparams: Dict) -> Dict[str, float]:
    model_cfg = cfg.get("model", {})
    return {
        "dropout": float(hparams.get("dropout", model_cfg.get("dropout", 0.0))),
        "leaky_relu_alpha": float(
            hparams.get("leaky_relu_alpha", model_cfg.get("leaky_relu_alpha", 0.01))
        ),
    }


def _build_model(
    arch: Dict,
    hparams: Dict,
    cfg: Dict,
    dataset_info: Dict,
    device: torch.device,
) -> torch.nn.Module:
    model_hparams = _resolve_model_hyperparameters(cfg, hparams)
    model = MLP(
        layers=arch["layers"],
        dropout=model_hparams["dropout"],
        leaky_relu_alpha=model_hparams["leaky_relu_alpha"],
        input_dim=dataset_info["input_dim"],
        num_classes=dataset_info["num_classes"],
    )
    return model.to(device)


def _create_optimizer(
    model,
    hparams: Dict,
    training_cfg: Dict,
) -> torch.optim.Optimizer:
    optimizer_name = str(training_cfg.get("optimizer", "adamw")).lower()

    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=hparams["lr"],
            betas=(hparams["beta1"], hparams["beta2"]),
            eps=hparams["eps"],
            weight_decay=hparams["weight_decay"],
        )

    if optimizer_name == "sgd":
        weight_decay = float(
            hparams.get(
                "regularization_strength",
                hparams.get("weight_decay", training_cfg.get("weight_decay", 0.0)),
            )
        )
        return torch.optim.SGD(
            model.parameters(),
            lr=float(hparams["lr"]),
            momentum=float(training_cfg.get("momentum", 0.0)),
            weight_decay=weight_decay,
        )

    raise ValueError(f"Unsupported optimizer '{optimizer_name}'.")


def _get_search_eval_seeds(cfg: Dict) -> List[int]:
    eval_seeds = cfg.get("search", {}).get("eval_seeds")
    if eval_seeds:
        return [int(seed) for seed in eval_seeds]
    return [int(cfg["seed"])]


def _run_trial(
    arch: Dict,
    hparams: Dict,
    datasets,
    dataset_info: Dict,
    cfg: Dict,
    device: torch.device,
    seed: int,
    output_dir: str | None,
    compute_test: bool,
    log_interval: int = 0,
    log_prefix: str | None = None,
    save_history: bool = True,
    save_plot_flag: bool = True,
    save_config: bool = True,
) -> Dict[str, object]:
    set_seed(seed, cfg["deterministic"])

    train_dataset, val_dataset, test_dataset = datasets
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset,
        val_dataset,
        test_dataset,
        cfg["training"],
        cfg["evaluation"],
        cfg["data"],
        seed,
    )

    model = _build_model(arch, hparams, cfg, dataset_info, device)
    optimizer = _create_optimizer(model, hparams, cfg["training"])

    if log_prefix:
        print(f"[{log_prefix}] starting", flush=True)

    history, best_state, best_epoch, best_val_loss, terminating_epoch = (
        train_with_early_stopping(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            max_epochs=cfg["training"]["max_epochs"],
            patience=cfg["training"]["patience"],
            min_delta=cfg["training"]["min_delta"],
            pin_memory=cfg["data"]["pin_memory"],
            val_interval=cfg["training"].get("val_interval", 1),
            val_schedule=cfg["training"].get("val_schedule"),
            log_interval=log_interval,
            log_prefix=log_prefix,
        )
    )

    model.load_state_dict(best_state)
    test_loss = None
    if compute_test:
        test_loss = evaluate(
            model,
            test_loader,
            torch.nn.CrossEntropyLoss(reduction="mean"),
            device,
            cfg["data"]["pin_memory"],
        )

    if output_dir and save_config:
        ensure_dir(output_dir)
        if save_history:
            save_history_csv(os.path.join(output_dir, "metrics.csv"), history)
            if cfg["artifacts"]["save_plots"] and save_plot_flag:
                save_plot(os.path.join(output_dir, "loss_curve.png"), history)

        trial_config = {
            "architecture": arch,
            "dataset": dataset_info,
            "hyperparameters": hparams,
            "seed": seed,
            "best_validation_loss": best_val_loss,
            "best_epoch": best_epoch,
            "terminating_epoch": terminating_epoch,
            "test_loss": test_loss,
        }
        save_yaml(os.path.join(output_dir, "config.yaml"), trial_config)

    if log_prefix:
        test_str = f"{test_loss:.4f}" if test_loss is not None else "n/a"
        print(
            f"[{log_prefix}] done "
            f"best_val={best_val_loss:.4f} "
            f"best_epoch={best_epoch} "
            f"terminating_epoch={terminating_epoch} "
            f"test_loss={test_str}",
            flush=True,
        )

    return {
        "history": history,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "terminating_epoch": terminating_epoch,
        "test_loss": test_loss,
    }


def _run_search_candidate(
    arch: Dict,
    hparams: Dict,
    datasets,
    dataset_info: Dict,
    cfg: Dict,
    device: torch.device,
    seeds: List[int],
    log_interval: int,
    log_prefix: str,
) -> Dict[str, object]:
    seed_results = []
    representative_result = None
    representative_seed = None
    representative_val = float("inf")

    for seed in seeds:
        seed_result = _run_trial(
            arch=arch,
            hparams=hparams,
            datasets=datasets,
            dataset_info=dataset_info,
            cfg=cfg,
            device=device,
            seed=seed,
            output_dir=None,
            compute_test=True,
            log_interval=log_interval,
            log_prefix=f"{log_prefix} seed {seed}",
            save_history=False,
            save_plot_flag=False,
            save_config=False,
        )
        seed_results.append({"seed": seed, **seed_result})
        if seed_result["best_val_loss"] < representative_val:
            representative_val = seed_result["best_val_loss"]
            representative_seed = seed
            representative_result = seed_result

    validation_losses = [result["best_val_loss"] for result in seed_results]
    test_losses = [result["test_loss"] for result in seed_results]
    best_epochs = [result["best_epoch"] for result in seed_results]
    terminating_epochs = [result["terminating_epoch"] for result in seed_results]

    return {
        "history": representative_result["history"] if representative_result else [],
        "representative_seed": representative_seed,
        "best_val_loss": compute_stats(validation_losses)["mean"],
        "validation_loss_stats": compute_stats(validation_losses),
        "test_loss": compute_stats(test_losses)["mean"],
        "test_loss_stats": compute_stats(test_losses),
        "best_epoch_mean": sum(best_epochs) / len(best_epochs) if best_epochs else float("nan"),
        "terminating_epoch_mean": (
            sum(terminating_epochs) / len(terminating_epochs)
            if terminating_epochs
            else float("nan")
        ),
        "seed_results": seed_results,
    }


def _evaluate_search_trials(
    arch: Dict,
    trial_specs: List[Dict[str, object]],
    stage_name: str,
    start_trial_idx: int,
    datasets,
    dataset_info: Dict,
    cfg: Dict,
    device: torch.device,
    eval_seeds: List[int],
    log_interval: int,
) -> Dict[str, object]:
    rows = []
    best_candidate = None

    for offset, trial_spec in enumerate(trial_specs):
        trial_idx = start_trial_idx + offset
        hparams = dict(trial_spec["hparams"])
        result = _run_search_candidate(
            arch=arch,
            hparams=hparams,
            datasets=datasets,
            dataset_info=dataset_info,
            cfg=cfg,
            device=device,
            seeds=eval_seeds,
            log_interval=log_interval,
            log_prefix=f"search {arch['name']} {stage_name} trial {offset + 1}/{len(trial_specs)}",
        )

        row = {
            "trial": trial_idx,
            "stage": stage_name,
            "stage_trial": offset,
            "best_val_loss": result["best_val_loss"],
            "validation_loss_var": result["validation_loss_stats"]["var"],
            "test_loss": result["test_loss"],
            "test_loss_var": result["test_loss_stats"]["var"],
            "best_epoch_mean": result["best_epoch_mean"],
            "terminating_epoch_mean": result["terminating_epoch_mean"],
            "representative_seed": result["representative_seed"],
            **hparams,
        }
        rows.append(row)

        if best_candidate is None or result["best_val_loss"] < best_candidate["best_val_loss"]:
            best_candidate = {
                "trial_idx": trial_idx,
                "stage": stage_name,
                "trial_spec": trial_spec,
                "result": result,
                "hparams": hparams,
                "best_val_loss": result["best_val_loss"],
            }

    return {
        "rows": rows,
        "best_candidate": best_candidate,
        "next_trial_idx": start_trial_idx + len(trial_specs),
    }


def _write_search_summary_artifacts(
    output_dir: str,
    arch_names: List[str],
    save_plots: bool,
) -> None:
    stats_rows = []
    seed_rows = []
    losses_by_arch = {}
    found_summaries = 0

    for arch_name in arch_names:
        arch_dir = os.path.join(output_dir, arch_name)
        summary_path = os.path.join(arch_dir, "summary.yaml")
        if not os.path.exists(summary_path):
            continue

        found_summaries += 1
        with open(summary_path, "r", encoding="utf-8") as f:
            summary_data = yaml.safe_load(f) or {}

        test_stats = summary_data.get("test_loss_stats", {})
        stats_rows.append(
            {
                "architecture": arch_name,
                "mean": test_stats.get("mean"),
                "var": test_stats.get("var"),
                "min": test_stats.get("min"),
                "max": test_stats.get("max"),
            }
        )

        retrain_csv_path = os.path.join(arch_dir, "retrain", "seed_losses.csv")
        losses = []
        if os.path.exists(retrain_csv_path):
            rows = load_dicts_csv(retrain_csv_path)
            for row in rows:
                seed = int(row["seed"])
                test_loss = float(row["test_loss"])
                losses.append(test_loss)
                seed_rows.append(
                    {
                        "architecture": arch_name,
                        "seed": seed,
                        "test_loss": test_loss,
                    }
                )
        losses_by_arch[arch_name] = losses

    if found_summaries == 0:
        raise FileNotFoundError(f"No architecture summary files found in {output_dir}")

    save_dicts_csv(os.path.join(output_dir, "search_test_loss_stats.csv"), stats_rows)
    save_dicts_csv(os.path.join(output_dir, "search_seed_losses.csv"), seed_rows)

    if save_plots:
        save_search_seed_loss_plot(
            os.path.join(output_dir, "search_test_loss_over_seeds.png"),
            losses_by_arch,
        )


def run_search_report(cfg: Dict, arch_cfg: Dict) -> None:
    output_dir = cfg["output_dir"]
    if not os.path.isdir(output_dir):
        raise FileNotFoundError(f"Search output directory not found: {output_dir}")

    configured_arch_names = [arch["name"] for arch in generate_architectures(arch_cfg)]
    discovered_arch_names = [
        name
        for name in sorted(os.listdir(output_dir))
        if os.path.exists(os.path.join(output_dir, name, "summary.yaml"))
    ]

    arch_names = [name for name in configured_arch_names if name in discovered_arch_names]
    for name in discovered_arch_names:
        if name not in arch_names:
            arch_names.append(name)

    _write_search_summary_artifacts(
        output_dir=output_dir,
        arch_names=arch_names,
        save_plots=cfg["artifacts"]["save_plots"],
    )


def run_search(cfg: Dict, arch_cfg: Dict, search_space: Dict, device: torch.device) -> None:
    output_dir = cfg["output_dir"]
    ensure_dir(output_dir)

    train_dataset, val_dataset, test_dataset, dataset_info = get_datasets(
        cfg["data"], cfg["seed"], device
    )
    datasets = (train_dataset, val_dataset, test_dataset)
    architectures = generate_architectures(arch_cfg)
    log_interval = cfg["training"].get("log_interval", 0)
    search_method = str(cfg["search"].get("method", "random")).lower()
    optimizer_name = str(cfg["training"].get("optimizer", "adamw")).lower()
    parameter_space = get_searchable_parameters(search_space, optimizer_name)
    eval_seeds = _get_search_eval_seeds(cfg)
    retrain_seeds = [int(seed) for seed in cfg.get("retrain", {}).get("seeds", [])]
    rng = random.Random(cfg["search"].get("seed", cfg["seed"]))

    if not eval_seeds:
        raise ValueError("search.eval_seeds must contain at least one seed.")

    overall_summary = []

    for arch in architectures:
        arch_dir = os.path.join(output_dir, arch["name"])
        ensure_dir(arch_dir)

        search_results = []
        best_candidate = None
        next_trial_idx = 0

        if search_method == "random":
            num_trials = int(cfg["search"]["num_trials"])
            trial_specs = [
                {
                    "hparams": sample_hyperparameters(
                        search_space,
                        optimizer_name,
                        rng,
                    ),
                    "grid_indices": {},
                }
                for _ in range(num_trials)
            ]
            stage_eval = _evaluate_search_trials(
                arch=arch,
                trial_specs=trial_specs,
                stage_name="random",
                start_trial_idx=next_trial_idx,
                datasets=datasets,
                dataset_info=dataset_info,
                cfg=cfg,
                device=device,
                eval_seeds=eval_seeds,
                log_interval=log_interval,
            )
            search_results.extend(stage_eval["rows"])
            best_candidate = stage_eval["best_candidate"]
            next_trial_idx = stage_eval["next_trial_idx"]
        elif search_method == "two_stage_grid":
            coarse_trials, coarse_axes = build_grid_trials(
                parameter_space,
                cfg["search"]["coarse_grid"],
            )
            coarse_eval = _evaluate_search_trials(
                arch=arch,
                trial_specs=coarse_trials,
                stage_name="coarse",
                start_trial_idx=next_trial_idx,
                datasets=datasets,
                dataset_info=dataset_info,
                cfg=cfg,
                device=device,
                eval_seeds=eval_seeds,
                log_interval=log_interval,
            )
            search_results.extend(coarse_eval["rows"])
            best_candidate = coarse_eval["best_candidate"]
            next_trial_idx = coarse_eval["next_trial_idx"]

            refinement_trials, _ = build_refinement_trials(
                parameter_space=parameter_space,
                coarse_axes=coarse_axes,
                best_indices=best_candidate["trial_spec"]["grid_indices"],
                refinement_grid_sizes=cfg["search"]["refinement_grid"],
            )
            refinement_eval = _evaluate_search_trials(
                arch=arch,
                trial_specs=refinement_trials,
                stage_name="refinement",
                start_trial_idx=next_trial_idx,
                datasets=datasets,
                dataset_info=dataset_info,
                cfg=cfg,
                device=device,
                eval_seeds=eval_seeds,
                log_interval=log_interval,
            )
            search_results.extend(refinement_eval["rows"])
            next_trial_idx = refinement_eval["next_trial_idx"]
            refinement_best = refinement_eval["best_candidate"]
            if refinement_best and refinement_best["best_val_loss"] < best_candidate["best_val_loss"]:
                best_candidate = refinement_best
        else:
            raise ValueError(f"Unsupported search method '{search_method}'.")

        if best_candidate is None:
            raise ValueError(f"Search produced no candidates for architecture {arch['name']}.")

        best_hparams = best_candidate["hparams"]
        best_result = best_candidate["result"]
        best_history = best_result["history"]
        best_trial_idx = best_candidate["trial_idx"]

        save_dicts_csv(os.path.join(arch_dir, "search_results.csv"), search_results)

        best_trial_dir = os.path.join(arch_dir, "best_trial")
        ensure_dir(best_trial_dir)
        save_history_csv(os.path.join(best_trial_dir, "metrics.csv"), best_history or [])
        if cfg["artifacts"]["save_plots"] and best_history:
            save_plot(os.path.join(best_trial_dir, "loss_curve.png"), best_history)

        save_yaml(
            os.path.join(arch_dir, "best_hyperparameters.yaml"),
            {
                "architecture": arch,
                "dataset": dataset_info,
                "hyperparameters": best_hparams,
                "best_trial_idx": best_trial_idx,
                "best_trial_stage": best_candidate["stage"],
                "search_method": search_method,
                "search_eval_seeds": eval_seeds,
                "best_validation_loss": best_result["best_val_loss"],
                "validation_loss_stats": best_result["validation_loss_stats"],
                "test_loss_stats": best_result["test_loss_stats"],
                "best_epoch_mean": best_result["best_epoch_mean"],
                "terminating_epoch_mean": best_result["terminating_epoch_mean"],
                "representative_seed": best_result["representative_seed"],
            },
        )

        test_stats = best_result["test_loss_stats"]
        if retrain_seeds:
            retrain_dir = os.path.join(arch_dir, "retrain")
            ensure_dir(retrain_dir)
            test_losses = []
            seed_rows = []
            for seed in retrain_seeds:
                seed_dir = os.path.join(retrain_dir, f"seed_{seed}")
                result = _run_trial(
                    arch=arch,
                    hparams=best_hparams,
                    datasets=datasets,
                    dataset_info=dataset_info,
                    cfg=cfg,
                    device=device,
                    seed=seed,
                    output_dir=seed_dir,
                    compute_test=True,
                    log_interval=log_interval,
                    log_prefix=f"search {arch['name']} retrain seed {seed}",
                    save_history=False,
                    save_plot_flag=False,
                    save_config=True,
                )
                test_losses.append(result["test_loss"])
                seed_rows.append({"seed": seed, "test_loss": result["test_loss"]})

            save_dicts_csv(os.path.join(retrain_dir, "seed_losses.csv"), seed_rows)
            test_stats = compute_stats(test_losses)

        summary = {
            "architecture": arch,
            "dataset": dataset_info,
            "best_validation_loss": best_result["best_val_loss"],
            "test_loss_stats": test_stats,
        }
        save_yaml(os.path.join(arch_dir, "summary.yaml"), summary)
        overall_summary.append(summary)

    save_yaml(os.path.join(output_dir, "summary.yaml"), {"architectures": overall_summary})
    save_yaml(
        os.path.join(output_dir, "search_meta.yaml"),
        {
            "dataset": dataset_info,
            "search_method": search_method,
            "search_eval_seeds": eval_seeds,
            **({"search_training_seed": eval_seeds[0]} if len(eval_seeds) == 1 else {}),
        },
    )
    _write_search_summary_artifacts(
        output_dir=output_dir,
        arch_names=[arch["name"] for arch in architectures],
        save_plots=cfg["artifacts"]["save_plots"],
    )


def run_transfer(cfg: Dict, arch_cfg: Dict, device: torch.device) -> None:
    output_dir = cfg["output_dir"]
    ensure_dir(output_dir)

    train_dataset, val_dataset, test_dataset, dataset_info = get_datasets(
        cfg["data"], cfg["seed"], device
    )
    datasets = (train_dataset, val_dataset, test_dataset)
    architectures = generate_architectures(arch_cfg)
    log_interval = cfg["training"].get("log_interval", 0)

    # Load best hyperparameters from search phase
    search_dir = cfg["transfer"]["search_dir"]
    search_meta = _load_search_meta(search_dir)
    _assert_transfer_dataset_compatibility(dataset_info, search_meta["dataset"])
    best_hparams = {}
    best_trial_indices = {}

    # Retrain results: {arch_name: {seed: test_loss}}
    retrain_test_losses = {}
    # Search results: {arch_name: {trial_idx: test_loss}}
    search_test_losses = {}

    for arch in architectures:
        arch_dir = os.path.join(search_dir, arch["name"])
        hparams_path = os.path.join(arch_dir, "best_hyperparameters.yaml")
        summary_path = os.path.join(arch_dir, "summary.yaml")
        if not os.path.exists(hparams_path) or not os.path.exists(summary_path):
            raise FileNotFoundError(
                f"Missing search phase artifacts for {arch['name']} in {arch_dir}"
            )
        with open(hparams_path, "r", encoding="utf-8") as f:
            hparams_data = yaml.safe_load(f)

        best_hparams[arch["name"]] = hparams_data["hyperparameters"]

        # Load best trial index (may be absent in older search outputs)
        if "best_trial_idx" in hparams_data:
            best_trial_indices[arch["name"]] = hparams_data["best_trial_idx"]

        # Load retrain seed losses
        retrain_csv_path = os.path.join(arch_dir, "retrain", "seed_losses.csv")
        if os.path.exists(retrain_csv_path):
            rows = load_dicts_csv(retrain_csv_path)
            retrain_test_losses[arch["name"]] = {
                int(row["seed"]): float(row["test_loss"]) for row in rows
            }

        # Load search results with test losses
        search_csv_path = os.path.join(arch_dir, "search_results.csv")
        if os.path.exists(search_csv_path):
            rows = load_dicts_csv(search_csv_path)
            if rows and "test_loss" in rows[0]:
                search_test_losses[arch["name"]] = {
                    int(row["trial"]): float(row["test_loss"]) for row in rows
                }

    # Load search training seed (may be absent in older search outputs)
    search_training_seed = search_meta.get("search_training_seed")

    has_search_cache = bool(search_test_losses and best_trial_indices and search_training_seed is not None)
    has_retrain_cache = bool(retrain_test_losses)
    if has_retrain_cache or has_search_cache:
        cache_parts = []
        if has_retrain_cache:
            cache_parts.append("retrain results (diagonal)")
        if has_search_cache:
            cache_parts.append(f"search results (seed={search_training_seed})")
        print(f"[transfer] reusing search phase {', '.join(cache_parts)}", flush=True)
    else:
        print("[transfer] no search phase cache available, training all combinations", flush=True)

    def _hparam_signature(hparams: Dict[str, float]) -> tuple:
        return tuple(sorted((name, float(value)) for name, value in hparams.items()))

    source_signature = {
        arch["name"]: _hparam_signature(best_hparams[arch["name"]]) for arch in architectures
    }
    sources_by_signature = {}
    for source_name, signature in source_signature.items():
        sources_by_signature.setdefault(signature, []).append(source_name)

    unique_hparam_sets = len(sources_by_signature)
    total_sources = len(architectures)
    if unique_hparam_sets < total_sources:
        print(
            f"[transfer] found {unique_hparam_sets} unique hyperparameter sets "
            f"across {total_sources} source architectures; reusing equivalent columns",
            flush=True,
        )

    transfer_results = []
    transfer_seed_rows = []
    reused_count = 0
    trained_count = 0
    eval_cache = {}

    for target_arch in architectures:
        for source_arch in architectures:
            source_name = source_arch["name"]
            target_name = target_arch["name"]
            hparams = best_hparams[source_name]
            signature = source_signature[source_name]

            test_losses = []
            for seed in cfg["transfer"]["seeds"]:
                log_prefix = (
                    f"transfer target {target_name} "
                    f"source {source_name} seed {seed}"
                )
                test_loss = None
                cache_key = (target_name, seed, signature)

                if cache_key in eval_cache:
                    test_loss = eval_cache[cache_key]
                    reused_count += 1
                    print(
                        f"[{log_prefix}] reusing equivalent hyperparameters: "
                        f"test_loss={test_loss:.4f}",
                        flush=True,
                    )

                # Check if we can reuse a search phase result.
                # If the target's own optimum is equivalent to this source optimum,
                # prefer the target retrain cache and share it across equivalent sources.
                if (
                    test_loss is None
                    and has_retrain_cache
                    and target_name in sources_by_signature.get(signature, [])
                ):
                    cached = retrain_test_losses.get(target_name, {}).get(seed)
                    if cached is not None:
                        test_loss = cached
                        reused_count += 1
                        print(
                            f"[{log_prefix}] reusing retrain result "
                            f"(target-equivalent): test_loss={test_loss:.4f}",
                            flush=True,
                        )

                if test_loss is None and has_search_cache and seed == search_training_seed:
                    for equivalent_source in sources_by_signature.get(signature, []):
                        trial_idx = best_trial_indices.get(equivalent_source)
                        if trial_idx is None:
                            continue
                        cached = search_test_losses.get(target_name, {}).get(trial_idx)
                        if cached is None:
                            continue
                        test_loss = cached
                        reused_count += 1
                        print(
                            f"[{log_prefix}] reusing search result "
                            f"(source {equivalent_source}, trial {trial_idx}): "
                            f"test_loss={test_loss:.4f}",
                            flush=True,
                        )
                        break

                if test_loss is None:
                    result = _run_trial(
                        arch=target_arch,
                        hparams=hparams,
                        datasets=datasets,
                        dataset_info=dataset_info,
                        cfg=cfg,
                        device=device,
                        seed=seed,
                        output_dir=None,
                        compute_test=True,
                        log_interval=log_interval,
                        log_prefix=log_prefix,
                        save_history=False,
                        save_plot_flag=False,
                        save_config=False,
                    )
                    test_loss = result["test_loss"]
                    trained_count += 1
                eval_cache[cache_key] = test_loss

                test_losses.append(test_loss)
                transfer_seed_rows.append(
                    {
                        "target_arch": target_name,
                        "source_arch": source_name,
                        "seed": seed,
                        "test_loss": test_loss,
                    }
                )

            stats = compute_stats(test_losses)
            transfer_results.append(
                {
                    "target_arch": target_arch["name"],
                    "source_arch": source_name,
                    **stats,
                }
            )

    total = reused_count + trained_count
    print(
        f"[transfer] done: {trained_count} trained, {reused_count} reused, "
        f"{total} total",
        flush=True,
    )

    save_dicts_csv(os.path.join(output_dir, "transfer_results.csv"), transfer_results)
    save_dicts_csv(os.path.join(output_dir, "transfer_seed_losses.csv"), transfer_seed_rows)

    # Compute regret matrix
    regret_matrix = []
    relative_regret_matrix = []
    diagonal_means = {
        result["target_arch"]: result["mean"]
        for result in transfer_results
        if result["target_arch"] == result["source_arch"]
    }
    for result in transfer_results:
        target = result["target_arch"]
        source = result["source_arch"]
        baseline = diagonal_means.get(target)
        regret_matrix.append(
            {
                "target_arch": target,
                "source_arch": source,
                "mean_regret": result["mean"] - baseline if baseline is not None else float("nan"),
                "var_regret": result["var"],
                "min_regret": result["min"] - baseline if baseline is not None else float("nan"),
                "max_regret": result["max"] - baseline if baseline is not None else float("nan"),
            }
        )
        relative_regret_matrix.append(
            {
                "target_arch": target,
                "source_arch": source,
                "mean_relative_regret": (
                    result["mean"] / baseline
                    if baseline not in (None, 0.0)
                    else float("nan")
                ),
            }
        )

    save_dicts_csv(os.path.join(output_dir, "regret_matrix.csv"), regret_matrix)
    save_dicts_csv(os.path.join(output_dir, "relative_regret_matrix.csv"), relative_regret_matrix)

    if cfg["artifacts"]["save_plots"]:
        try:
            import matplotlib.pyplot as plt

            arch_names = [arch["name"] for arch in architectures]
            index = {name: idx for idx, name in enumerate(arch_names)}
            size = len(arch_names)

            # --- Transfer test loss heatmap ---
            loss_matrix = [[float("nan") for _ in range(size)] for _ in range(size)]
            for result in transfer_results:
                i = index[result["target_arch"]]
                j = index[result["source_arch"]]
                loss_matrix[i][j] = result["mean"]

            fig_w = max(6.0, size * 0.7)
            fig_h = max(5.0, size * 0.6)
            plt.figure(figsize=(fig_w, fig_h))
            plt.imshow(loss_matrix, cmap="viridis")
            plt.colorbar(label="Mean Test Loss")
            plt.xticks(range(size), arch_names, rotation=45, ha="right")
            plt.yticks(range(size), arch_names)
            plt.xlabel("Source Architecture (Hyperparameters)")
            plt.ylabel("Target Architecture")
            for i in range(size):
                for j in range(size):
                    val = loss_matrix[i][j]
                    if val == val:
                        plt.text(j, i, f"{val:.4f}", ha="center", va="center", fontsize=8)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "transfer_test_loss.png"))
            plt.close()

            # --- Regret heatmap ---
            regret_vals = [[float("nan") for _ in range(size)] for _ in range(size)]
            for row in regret_matrix:
                i = index[row["target_arch"]]
                j = index[row["source_arch"]]
                regret_vals[i][j] = row["mean_regret"]

            vals = [v for row in regret_vals for v in row if v == v]
            vmin = vmax = None
            if vals:
                max_abs = max(abs(min(vals)), abs(max(vals)))
                vmin, vmax = -max_abs, max_abs

            plt.figure(figsize=(fig_w, fig_h))
            plt.imshow(regret_vals, cmap="coolwarm", vmin=vmin, vmax=vmax)
            plt.colorbar(label="Mean Regret (Test Loss)")
            plt.xticks(range(size), arch_names, rotation=45, ha="right")
            plt.yticks(range(size), arch_names)
            plt.xlabel("Source Architecture (Hyperparameters)")
            plt.ylabel("Target Architecture")
            for i in range(size):
                for j in range(size):
                    val = regret_vals[i][j]
                    if val == val:
                        plt.text(j, i, f"{val:.4f}", ha="center", va="center", fontsize=8)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "regret_matrix_mean.png"))
            plt.close()

            # --- Relative regret heatmap ---
            rel_matrix = [[float("nan") for _ in range(size)] for _ in range(size)]
            for row in relative_regret_matrix:
                i = index[row["target_arch"]]
                j = index[row["source_arch"]]
                rel_matrix[i][j] = row["mean_relative_regret"]

            rel_vals = [v for row in rel_matrix for v in row if v == v]
            rel_vmin = rel_vmax = None
            if rel_vals:
                max_dev = max(abs(v - 1.0) for v in rel_vals)
                rel_vmin, rel_vmax = 1.0 - max_dev, 1.0 + max_dev

            plt.figure(figsize=(fig_w, fig_h))
            plt.imshow(rel_matrix, cmap="coolwarm", vmin=rel_vmin, vmax=rel_vmax)
            plt.colorbar(label="Relative Test Loss (transferred / own)")
            plt.xticks(range(size), arch_names, rotation=45, ha="right")
            plt.yticks(range(size), arch_names)
            plt.xlabel("Source Architecture (Hyperparameters)")
            plt.ylabel("Target Architecture")
            for i in range(size):
                for j in range(size):
                    val = rel_matrix[i][j]
                    if val == val:
                        plt.text(j, i, f"{val:.4f}", ha="center", va="center", fontsize=8)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "relative_regret_matrix.png"))
            plt.close()
        except Exception:
            pass
