"""evaluation.py için temel doğruluk testleri."""

import unittest

from evaluation.evaluation import evaluate_predictions


class EvaluationTests(unittest.TestCase):
    def test_metrics_are_computed_correctly(self) -> None:
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 1]

        result = evaluate_predictions(y_true, y_pred, model_name="TestModel")

        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["precision_fake"], 2 / 3)
        self.assertAlmostEqual(result["recall_fake"], 1.0)
        self.assertAlmostEqual(result["f1_fake"], 0.8)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 0.8) / 2)
        self.assertEqual(result["tn"], 1)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["fn"], 0)
        self.assertEqual(result["tp"], 2)

    def test_mismatched_lengths_raise_error(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_predictions([0, 1], [0])


if __name__ == "__main__":
    unittest.main()
