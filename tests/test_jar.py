import importlib.util
import unittest

import numpy as np

from jar import evaluate as ev
from jar.app import assess, create_app
from jar.data import JET_GROUPS, PROTECTED, USELESS, load
from jar.models import logistic

HAS_TF = importlib.util.find_spec("tensorflow") is not None


class DataTests(unittest.TestCase):
    def test_target_is_complete_and_useless_columns_are_gone(self):
        x, y, extra_x, extra_y = load()
        self.assertEqual((len(x), len(extra_x)), (1470, 500))
        self.assertEqual(set(y), {0, 1})
        self.assertEqual(int(y.isna().sum() + extra_y.isna().sum()), 0)
        self.assertFalse(set(USELESS + ["Attrition"]) & set(x.columns))

    def test_embeddedness_groups_name_real_columns_once(self):
        x = load()[0]
        names = [c for columns in JET_GROUPS.values() for c in columns]
        self.assertTrue(set(names) <= set(x.columns))
        self.assertEqual(len(names), len(set(names)))


class ModelTests(unittest.TestCase):
    def test_preprocessing_learns_from_training_rows_only(self):
        x, y, _, _ = load()
        model = logistic(x).fit(x.iloc[:700], y.iloc[:700])
        numbers = model[0].named_transformers_["numbers"]
        first_numeric = model[0].transformers_[0][2][0]
        self.assertAlmostEqual(numbers.mean_[0], x.iloc[:700][first_numeric].mean())

    def test_folds_never_share_rows(self):
        x, y, _, _ = load()
        for train, test in ev.folds(x, y, repeats=1):
            self.assertFalse(set(train) & set(test))

    def test_logistic_regression_beats_chance_clearly(self):
        x, y, _, _ = load()
        result = ev.cross_validate(lambda s: logistic(x), x, y, repeats=1)
        self.assertGreater(result["roc_auc"]["mean"], 0.75)

    def test_threshold_choice(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(ev.best_f1_threshold(y, np.array([0.1, 0.2, 0.3, 0.9])), 0.3)

    @unittest.skipUnless(HAS_TF, "TensorFlow not installed")
    def test_neural_models_give_probabilities(self):
        from jar.models import MLP, AutoencoderMLP, FeatureAttention

        x, y, _, _ = load()
        for cls in (MLP, AutoencoderMLP, FeatureAttention):
            probability = cls(seed=1).fit(x.iloc[:300], y.iloc[:300]).predict_proba(x.iloc[300:320])
            self.assertEqual(probability.shape, (20, 2), cls.__name__)
            self.assertTrue(np.all((probability >= 0) & (probability <= 1)), cls.__name__)


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()

    def test_page_and_health(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/health").json, {"status": "ok"})

    def test_overtime_raises_the_estimate(self):
        low = assess({"OverTime": "No"})["probability"]
        high = assess({"OverTime": "Yes"})["probability"]
        self.assertGreater(high, low)

    def test_protected_attributes_change_nothing(self):
        base = assess({})["probability"]
        for column in PROTECTED:
            self.assertEqual(assess({column: "anything"})["probability"], base)

    def test_bad_input_is_rejected(self):
        for payload in ({"OverTime": "Maybe"}, {"MonthlyIncome": "lots"}, {"JobLevel": 99}, {"JobLevel": "nan"}):
            self.assertEqual(self.client.post("/api/assess", json=payload).status_code, 400, payload)
        self.assertEqual(self.client.post("/api/assess", data="x").status_code, 400)

    def test_form_post_shows_a_result(self):
        response = self.client.post("/", data={"OverTime": "Yes"})
        self.assertIn(b"estimated chance of leaving", response.data)


if __name__ == "__main__":
    unittest.main()
