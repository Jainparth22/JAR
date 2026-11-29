"""Cross-validation, metrics and threshold choice."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

SEED = 42


def folds(x, y, repeats=3):
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
    return list(splitter.split(x, y))


def metrics(y, probability, threshold=0.5):
    predicted = (probability >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
    }


def cross_validate(make, x, y, repeats=3):
    """
    `make(seed)` returns an unfitted model. Returns the mean and standard
    deviation of each metric over the folds, plus the per-fold ROC AUC so two
    models can be compared fold by fold.
    """
    results = []
    for number, (train, test) in enumerate(folds(x, y, repeats)):
        model = make(number).fit(x.iloc[train], y.iloc[train])
        results.append(metrics(y.iloc[test], model.predict_proba(x.iloc[test])[:, 1]))
    summary = {k: {"mean": float(np.mean([r[k] for r in results])),
                   "std": float(np.std([r[k] for r in results]))} for k in results[0]}
    summary["fold_roc_auc"] = [r["roc_auc"] for r in results]
    return summary


def out_of_fold(make, x, y):
    """A prediction for every training row from a model that did not see it."""
    probability = np.zeros(len(y))
    for number, (train, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y)):
        model = make(number).fit(x.iloc[train], y.iloc[train])
        probability[test] = model.predict_proba(x.iloc[test])[:, 1]
    return probability


def best_f1_threshold(y, probability):
    precision, recall, thresholds = precision_recall_curve(y, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])
