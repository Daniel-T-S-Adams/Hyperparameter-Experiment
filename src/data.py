from typing import Dict, List

import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms

from .utils import seed_worker

MNIST_INPUT_DIM = 28 * 28
MNIST_INPUT_SHAPE = [1, 28, 28]
MNIST_LABELS = list(range(10))


def _mnist_to_tensors(mnist):
    data = mnist.data.float().unsqueeze(1).div(255.0)
    targets = mnist.targets.long()
    return data, targets


def _maybe_preload(mnist, preload: str, device: torch.device):
    data, targets = _mnist_to_tensors(mnist)
    if preload == "cuda" and device.type == "cuda":
        data = data.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
    return TensorDataset(data, targets)


def _normalize_class_subset(data_cfg: dict) -> List[int] | None:
    class_subset = data_cfg.get("class_subset")
    if class_subset is None:
        return None

    if not isinstance(class_subset, list):
        raise ValueError("data.class_subset must be a list of distinct MNIST labels.")
    if len(class_subset) < 2:
        raise ValueError("data.class_subset must include at least two labels.")

    normalized: List[int] = []
    seen = set()
    for label in class_subset:
        if isinstance(label, bool) or not isinstance(label, int):
            raise ValueError("data.class_subset labels must be integers in the range 0..9.")
        if label < 0 or label > 9:
            raise ValueError("data.class_subset labels must be integers in the range 0..9.")
        if label in seen:
            raise ValueError("data.class_subset must not contain duplicate labels.")
        seen.add(label)
        normalized.append(label)

    if not data_cfg.get("remap_subset_labels", True):
        raise ValueError(
            "data.remap_subset_labels must be true when data.class_subset is set."
        )

    return normalized


def _filter_mnist_classes(
    mnist,
    class_subset: List[int] | None,
    split_name: str,
) -> Dict[int, int]:
    if class_subset is None:
        return {label: label for label in MNIST_LABELS}

    targets = mnist.targets.long()
    present_labels = set(targets.unique().tolist())
    missing = [label for label in class_subset if label not in present_labels]
    if missing:
        raise ValueError(
            f"Requested labels {missing} are missing from the {split_name} split."
        )

    mask = torch.zeros_like(targets, dtype=torch.bool)
    for label in class_subset:
        mask |= targets == label

    mnist.data = mnist.data[mask]
    filtered_targets = targets[mask]
    label_map = {original: remapped for remapped, original in enumerate(class_subset)}
    remapped_targets = filtered_targets.clone()
    for original, remapped in label_map.items():
        remapped_targets[filtered_targets == original] = remapped
    mnist.targets = remapped_targets
    return label_map


def _resolve_split_sizes(data_cfg: dict, dataset_size: int) -> tuple[int, int]:
    val_fraction = data_cfg.get("val_fraction")
    if val_fraction is not None:
        val_fraction = float(val_fraction)
        if not 0.0 < val_fraction < 1.0:
            raise ValueError("data.val_fraction must be strictly between 0 and 1.")
        val_size = int(round(dataset_size * val_fraction))
        train_size = dataset_size - val_size
        if train_size <= 0 or val_size <= 0:
            raise ValueError(
                "data.val_fraction yields an invalid split with zero train or validation examples."
            )
        return train_size, val_size

    train_size = data_cfg.get("train_size")
    val_size = data_cfg.get("val_size")
    if train_size is None or val_size is None:
        raise ValueError(
            "data.train_size and data.val_size must be set when data.val_fraction is not provided."
        )
    train_size = int(train_size)
    val_size = int(val_size)
    if train_size + val_size != dataset_size:
        raise ValueError(
            f"train_size + val_size must equal {dataset_size}; "
            f"got {train_size} + {val_size}."
        )
    return train_size, val_size


def _build_dataset_info(
    class_subset: List[int] | None,
    label_map: Dict[int, int],
    train_examples: int,
    val_examples: int,
    test_examples: int,
) -> Dict[str, object]:
    return {
        "name": "mnist",
        "class_subset": list(class_subset) if class_subset is not None else None,
        "label_map": dict(label_map),
        "num_classes": len(label_map),
        "input_shape": list(MNIST_INPUT_SHAPE),
        "input_dim": MNIST_INPUT_DIM,
        "train_examples": int(train_examples),
        "val_examples": int(val_examples),
        "test_examples": int(test_examples),
    }


def get_datasets(data_cfg: dict, seed: int, device: torch.device):
    transform = transforms.ToTensor()
    preload = str(data_cfg.get("preload", "none")).lower()
    class_subset = _normalize_class_subset(data_cfg)

    train_dataset = datasets.MNIST(
        root=data_cfg["root"],
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=data_cfg["root"],
        train=False,
        download=True,
        transform=transform,
    )

    train_label_map = _filter_mnist_classes(train_dataset, class_subset, "train")
    test_label_map = _filter_mnist_classes(test_dataset, class_subset, "test")
    if train_label_map != test_label_map:
        raise ValueError("Train and test label mappings do not match.")

    if preload in {"cpu", "cuda"}:
        train_dataset = _maybe_preload(train_dataset, preload, device)
        test_dataset = _maybe_preload(test_dataset, preload, device)

    train_size, val_size = _resolve_split_sizes(data_cfg, len(train_dataset))

    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        train_dataset, [train_size, val_size], generator=generator
    )

    dataset_info = _build_dataset_info(
        class_subset=class_subset,
        label_map=train_label_map,
        train_examples=len(train_subset),
        val_examples=len(val_subset),
        test_examples=len(test_dataset),
    )

    return train_subset, val_subset, test_dataset, dataset_info


def create_dataloaders(
    train_dataset,
    val_dataset,
    test_dataset,
    training_cfg: dict,
    evaluation_cfg: dict,
    data_cfg: dict,
    seed: int,
):
    generator = torch.Generator().manual_seed(seed)
    num_workers = data_cfg.get("num_workers", 0)
    pin_memory = data_cfg.get("pin_memory", False)
    prefetch_factor = data_cfg.get("prefetch_factor", 2)
    persistent_workers = data_cfg.get("persistent_workers", False)
    preload = str(data_cfg.get("preload", "none")).lower()

    if preload == "cuda":
        num_workers = 0
        pin_memory = False
        persistent_workers = False

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "worker_init_fn": seed_worker,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor
        loader_kwargs["persistent_workers"] = persistent_workers

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_cfg["batch_size"],
        shuffle=True,
        **loader_kwargs,
        generator=generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=training_cfg["batch_size"],
        shuffle=False,
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=evaluation_cfg["test_batch_size"],
        shuffle=False,
        **loader_kwargs,
    )

    return train_loader, val_loader, test_loader
