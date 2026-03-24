import unittest

from src.search import build_grid_trials, build_refinement_trials, get_searchable_parameters


class SearchUtilitiesTest(unittest.TestCase):
    def setUp(self):
        self.search_space = {
            "sgd": {
                "lr": {"min": 1.0e-04, "max": 1.0e00, "scale": "log"},
                "regularization_strength": {
                    "min": 1.0e-06,
                    "max": 1.0e-02,
                    "scale": "log",
                },
            }
        }

    def test_get_searchable_parameters_uses_selected_optimizer(self):
        parameter_space = get_searchable_parameters(self.search_space, "sgd")

        self.assertEqual(list(parameter_space.keys()), ["lr", "regularization_strength"])

    def test_two_stage_grid_counts_match_experiment_shape(self):
        parameter_space = get_searchable_parameters(self.search_space, "sgd")
        coarse_trials, coarse_axes = build_grid_trials(
            parameter_space=parameter_space,
            grid_sizes={"lr": 6, "regularization_strength": 5},
        )

        self.assertEqual(len(coarse_trials), 30)
        self.assertEqual(len(coarse_axes["lr"]), 6)
        self.assertEqual(len(coarse_axes["regularization_strength"]), 5)

        best_indices = coarse_trials[len(coarse_trials) // 2]["grid_indices"]
        refinement_trials, refinement_axes = build_refinement_trials(
            parameter_space=parameter_space,
            coarse_axes=coarse_axes,
            best_indices=best_indices,
            refinement_grid_sizes={"lr": 5, "regularization_strength": 4},
        )

        self.assertEqual(len(refinement_trials), 20)
        self.assertEqual(len(refinement_axes["lr"]), 5)
        self.assertEqual(len(refinement_axes["regularization_strength"]), 4)

        for trial in refinement_trials:
            self.assertGreaterEqual(trial["hparams"]["lr"], self.search_space["sgd"]["lr"]["min"])
            self.assertLessEqual(trial["hparams"]["lr"], self.search_space["sgd"]["lr"]["max"])
            self.assertGreaterEqual(
                trial["hparams"]["regularization_strength"],
                self.search_space["sgd"]["regularization_strength"]["min"],
            )
            self.assertLessEqual(
                trial["hparams"]["regularization_strength"],
                self.search_space["sgd"]["regularization_strength"]["max"],
            )


if __name__ == "__main__":
    unittest.main()
