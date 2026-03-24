import os
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from src import experiments


class ExperimentsTest(unittest.TestCase):
    def setUp(self):
        self.dataset_info = {
            "name": "mnist",
            "class_subset": [3, 8],
            "label_map": {3: 0, 8: 1},
            "num_classes": 2,
            "input_shape": [1, 28, 28],
            "input_dim": 28 * 28,
            "train_examples": 3,
            "val_examples": 1,
            "test_examples": 2,
        }
        self.hparams = {
            "lr": 0.001,
            "beta1": 0.9,
            "beta2": 0.999,
            "eps": 1.0e-08,
            "weight_decay": 0.0,
            "dropout": 0.1,
            "leaky_relu_alpha": 0.01,
        }
        self.arch_cfg = {"one_layer_widths": [[16]]}

    def test_build_model_uses_dataset_num_classes(self):
        model = experiments._build_model(
            arch={"layers": [16]},
            hparams={"dropout": 0.1, "leaky_relu_alpha": 0.01},
            cfg={"model": {}},
            dataset_info=self.dataset_info,
            device=torch.device("cpu"),
        )

        self.assertEqual(model.net[-1].out_features, 2)
        self.assertEqual(model.net[0].in_features, 28 * 28)

    def test_create_optimizer_supports_vanilla_sgd_regularization_strength(self):
        model = torch.nn.Linear(4, 2)
        optimizer = experiments._create_optimizer(
            model=model,
            hparams={"lr": 0.1, "regularization_strength": 0.01},
            training_cfg={"optimizer": "sgd", "momentum": 0.0},
        )

        self.assertIsInstance(optimizer, torch.optim.SGD)
        self.assertEqual(optimizer.defaults["lr"], 0.1)
        self.assertEqual(optimizer.defaults["weight_decay"], 0.01)
        self.assertEqual(optimizer.defaults["momentum"], 0.0)

    def test_run_search_writes_dataset_metadata(self):
        cfg = {
            "output_dir": None,
            "seed": 1,
            "deterministic": False,
            "data": {"pin_memory": False},
            "training": {"log_interval": 0, "optimizer": "adamw"},
            "evaluation": {"test_batch_size": 2},
            "artifacts": {"save_plots": False},
            "search": {"seed": 7, "num_trials": 1},
            "retrain": {"seeds": [1]},
            "model": {},
        }
        trial_result = {
            "history": [{"epoch": 1, "training_loss": 0.5, "validation_loss": 0.4}],
            "best_val_loss": 0.4,
            "best_epoch": 1,
            "terminating_epoch": 1,
            "test_loss": 0.3,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg["output_dir"] = tmpdir
            with patch(
                "src.experiments.get_datasets",
                return_value=(object(), object(), object(), self.dataset_info),
            ), patch(
                "src.experiments.sample_hyperparameters",
                return_value=self.hparams,
            ), patch(
                "src.experiments._run_trial",
                return_value=trial_result,
            ):
                experiments.run_search(
                    cfg=cfg,
                    arch_cfg=self.arch_cfg,
                    search_space={"adamw": {"lr": {"min": 1.0e-04, "max": 1.0e-02, "scale": "log"}}},
                    device=torch.device("cpu"),
                )

            arch_dir = os.path.join(tmpdir, "mlp_1x_16")
            with open(
                os.path.join(arch_dir, "best_hyperparameters.yaml"),
                "r",
                encoding="utf-8",
            ) as f:
                best_hparams = yaml.safe_load(f)
            with open(
                os.path.join(tmpdir, "search_meta.yaml"),
                "r",
                encoding="utf-8",
            ) as f:
                search_meta = yaml.safe_load(f)

        self.assertEqual(best_hparams["dataset"], self.dataset_info)
        self.assertEqual(search_meta["dataset"], self.dataset_info)
        self.assertEqual(search_meta["search_eval_seeds"], [1])

    def test_run_transfer_rejects_mismatched_search_dataset(self):
        cfg = {
            "output_dir": None,
            "seed": 1,
            "data": {"pin_memory": False},
            "training": {"log_interval": 0},
            "artifacts": {"save_plots": False},
            "transfer": {"search_dir": None, "seeds": [1]},
        }
        search_dataset = {
            "name": "mnist",
            "class_subset": None,
            "label_map": {label: label for label in range(10)},
            "num_classes": 10,
            "input_shape": [1, 28, 28],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            search_dir = os.path.join(tmpdir, "search")
            output_dir = os.path.join(tmpdir, "transfer")
            os.makedirs(search_dir, exist_ok=True)
            with open(
                os.path.join(search_dir, "search_meta.yaml"),
                "w",
                encoding="utf-8",
            ) as f:
                yaml.safe_dump(
                    {
                        "search_training_seed": 1,
                        "dataset": search_dataset,
                    },
                    f,
                    sort_keys=False,
                )

            cfg["output_dir"] = output_dir
            cfg["transfer"]["search_dir"] = search_dir

            with patch(
                "src.experiments.get_datasets",
                return_value=(object(), object(), object(), self.dataset_info),
            ):
                with self.assertRaisesRegex(ValueError, "Transfer dataset mismatch"):
                    experiments.run_transfer(
                        cfg=cfg,
                        arch_cfg=self.arch_cfg,
                        device=torch.device("cpu"),
                    )


if __name__ == "__main__":
    unittest.main()
