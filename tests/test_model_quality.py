"""
tests/test_model_quality.py → the non-regression tests run by Agent QA (pytest).

These tests don't load anything themselves. Agent QA starts pytest with a small plugin that
provides the fixtures below (model, X_test, y_test, cfg, metrics), so the SAME tests check
whatever candidate model is in the shared state.
"""

import numpy as np
import pytest

MIN_ACCURACY_GAIN = 0.0      # → the model must beat "always predict <=50K"
MIN_F1 = 0.55
MIN_ROC_AUC = 0.80


def test_predicts_one_label_per_row(model, X_test):
    assert len(model.predict(X_test)) == len(X_test)


def test_labels_are_only_0_or_1(model, X_test):
    assert set(np.unique(model.predict(X_test))) <= {0, 1}


def test_probabilities_are_valid(model, X_test):
    proba = model.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    assert np.all((proba >= 0) & (proba <= 1))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_predictions_are_deterministic(model, X_test):
    sample = X_test.head(500)
    assert np.array_equal(model.predict(sample), model.predict(sample))


def test_single_row_prediction(model, X_test):
    assert model.predict(X_test.head(1)).shape == (1,)


def test_unseen_category_does_not_crash(model, X_test, cfg):
    row = X_test.head(1).copy()
    row[cfg["expected_columns"]["categorical"][0]] = "a-value-never-seen-in-training"
    assert model.predict(row).shape == (1,)


def test_predicts_both_classes(model, X_test):
    assert len(np.unique(model.predict(X_test))) == 2


def test_beats_majority_baseline(model, X_test, y_test):
    baseline = max(y_test.mean(), 1 - y_test.mean())
    assert (model.predict(X_test) == y_test).mean() > baseline + MIN_ACCURACY_GAIN


def test_f1_is_acceptable(metrics):
    assert metrics["f1"] >= MIN_F1


def test_roc_auc_is_acceptable(metrics):
    assert metrics["roc_auc"] >= MIN_ROC_AUC


def test_metrics_match_what_training_reported(model, X_test, y_test, metrics):
    accuracy = float((model.predict(X_test) == y_test).mean())
    assert accuracy == pytest.approx(metrics["accuracy"], abs=0.005)