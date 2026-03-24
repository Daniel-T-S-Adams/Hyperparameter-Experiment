import unittest
from unittest.mock import patch

import torch

from src.data import get_datasets


class FakeMNIST:
    def __init__(self, root, train, download, transform):
        del root, download
        self.transform = transform
        labels = (
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 3, 8]
            if train
            else [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        )
        data = torch.arange(len(labels) * 28 * 28, dtype=torch.int64).reshape(
            len(labels), 28, 28
        )
        self.data = (data % 256).to(torch.uint8)
        self.targets = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = self.data[index].numpy()
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.targets[index])


class MissingEightTestMNIST(FakeMNIST):
    def __init__(self, root, train, download, transform):
        super().__init__(root=root, train=train, download=download, transform=transform)
        if not train:
            keep = self.targets != 8
            self.data = self.data[keep]
            self.targets = self.targets[keep]


class GetDatasetsTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")

    def _base_data_cfg(self):
        return {
            "root": "unused",
            "class_subset": None,
            "remap_subset_labels": True,
            "val_fraction": None,
            "train_size": 10,
            "val_size": 2,
            "num_workers": 0,
            "pin_memory": False,
            "prefetch_factor": 2,
            "persistent_workers": False,
            "preload": "none",
        }

    def test_full_mnist_config_remains_compatible(self):
        with patch("src.data.datasets.MNIST", FakeMNIST):
            train_dataset, val_dataset, test_dataset, dataset_info = get_datasets(
                self._base_data_cfg(),
                seed=1,
                device=self.device,
            )

        self.assertEqual(len(train_dataset), 10)
        self.assertEqual(len(val_dataset), 2)
        self.assertEqual(len(test_dataset), 10)
        self.assertIsNone(dataset_info["class_subset"])
        self.assertEqual(dataset_info["label_map"], {label: label for label in range(10)})
        self.assertEqual(dataset_info["num_classes"], 10)
        self.assertEqual(dataset_info["input_dim"], 28 * 28)
        self.assertEqual(dataset_info["input_shape"], [1, 28, 28])

    def test_binary_subset_filters_and_remaps_labels(self):
        data_cfg = self._base_data_cfg()
        data_cfg.update(
            {
                "class_subset": [3, 8],
                "train_size": 3,
                "val_size": 1,
            }
        )

        with patch("src.data.datasets.MNIST", FakeMNIST):
            train_dataset, val_dataset, test_dataset, dataset_info = get_datasets(
                data_cfg,
                seed=1,
                device=self.device,
            )

        self.assertEqual(len(train_dataset), 3)
        self.assertEqual(len(val_dataset), 1)
        self.assertEqual(len(test_dataset), 2)
        self.assertEqual(sorted(test_dataset.targets.tolist()), [0, 1])
        self.assertEqual(dataset_info["class_subset"], [3, 8])
        self.assertEqual(dataset_info["label_map"], {3: 0, 8: 1})
        self.assertEqual(dataset_info["num_classes"], 2)

    def test_subset_order_controls_label_remapping(self):
        data_cfg = self._base_data_cfg()
        data_cfg.update(
            {
                "class_subset": [8, 3],
                "train_size": 3,
                "val_size": 1,
            }
        )

        with patch("src.data.datasets.MNIST", FakeMNIST):
            _, _, test_dataset, dataset_info = get_datasets(
                data_cfg,
                seed=1,
                device=self.device,
            )

        self.assertEqual(test_dataset.targets.tolist(), [1, 0])
        self.assertEqual(dataset_info["label_map"], {8: 0, 3: 1})

    def test_val_fraction_overrides_explicit_sizes(self):
        data_cfg = self._base_data_cfg()
        data_cfg.update(
            {
                "class_subset": [3, 8],
                "val_fraction": 0.25,
                "train_size": 999,
                "val_size": 999,
            }
        )

        with patch("src.data.datasets.MNIST", FakeMNIST):
            train_dataset, val_dataset, _, dataset_info = get_datasets(
                data_cfg,
                seed=1,
                device=self.device,
            )

        self.assertEqual(len(train_dataset), 3)
        self.assertEqual(len(val_dataset), 1)
        self.assertEqual(dataset_info["train_examples"], 3)
        self.assertEqual(dataset_info["val_examples"], 1)

    def test_invalid_subset_and_fraction_configs_raise(self):
        cases = [
            {"class_subset": [3]},
            {"class_subset": [3, 3]},
            {"class_subset": [3, 10]},
            {"class_subset": [3, 8], "val_fraction": 0.0},
            {"class_subset": [3, 8], "val_fraction": 1.0},
            {"class_subset": [3, 8], "remap_subset_labels": False},
        ]

        with patch("src.data.datasets.MNIST", FakeMNIST):
            for overrides in cases:
                data_cfg = self._base_data_cfg()
                data_cfg.update(overrides)
                if data_cfg["class_subset"] is not None:
                    data_cfg["train_size"] = 3
                    data_cfg["val_size"] = 1
                with self.subTest(overrides=overrides):
                    with self.assertRaises(ValueError):
                        get_datasets(data_cfg, seed=1, device=self.device)

    def test_missing_subset_label_in_split_raises(self):
        data_cfg = self._base_data_cfg()
        data_cfg.update(
            {
                "class_subset": [3, 8],
                "train_size": 3,
                "val_size": 1,
            }
        )

        with patch("src.data.datasets.MNIST", MissingEightTestMNIST):
            with self.assertRaises(ValueError):
                get_datasets(data_cfg, seed=1, device=self.device)


if __name__ == "__main__":
    unittest.main()
