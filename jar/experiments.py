"""
Run every experiment and write results/ (numbers and figures).

    python -m jar.experiments            # all experiments (needs TensorFlow)
    python -m jar.experiments --no-deep  # scikit-learn models only

Protocol, fixed before running:
  * 20% of the 1,470 rows are set aside first and used once, in E7.
  * Everything else is compared by 5-fold cross-validation, repeated 3 times,
    on the remaining 80%.
  * Preprocessing, early stopping and thresholds never see evaluation rows.
"""
import argparse
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split

from . import evaluate as ev
from .data import JET_GROUPS, PROTECTED, load
from .models import (MLP, AutoencoderMLP, FeatureAttention, always_stays, boosting, logistic,
                     random_forest)

RESULTS = Path(__file__).resolve().parent.parent / "results"


def short(summary):
    return {k: v for k, v in summary.items() if k != "fold_roc_auc"}


def show(title, table):
    print(f"\n== {title}")
    for name, result in table.items():
        print(f"{name:40}" + "  ".join(
            f"{k} {result[k]['mean']:.3f}±{result[k]['std']:.3f}"
            for k in ("roc_auc", "average_precision", "recall", "accuracy")))


def paired(a, b):
    """How often model a beats model b on the same fold, and by how much on average."""
    difference = np.array(a["fold_roc_auc"]) - np.array(b["fold_roc_auc"])
    return {"mean_difference": float(difference.mean()), "std": float(difference.std()),
            "folds_won": int((difference > 0).sum()), "folds": len(difference)}


def run(deep=True, repeats=3):
    RESULTS.mkdir(exist_ok=True)
    x, y, extra_x, extra_y = load()
    x_dev, x_test, y_dev, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=ev.SEED)
    cv = lambda make, frame=x_dev, target=y_dev: ev.cross_validate(make, frame, target, repeats)
    report = {
        "rows": {"used": len(x), "development": len(x_dev), "held_out_test": len(x_test),
                 "left_the_company": int(y.sum()), "extra_rows_not_used": len(extra_x)},
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
        "protocol": f"5-fold cross-validation x {repeats} on development rows",
    }

    # E1: which model is best?
    models = {
        "Always predicts 'stays'": lambda s: always_stays(x_dev),
        "Logistic regression": lambda s: logistic(x_dev),
        "Random forest": lambda s: random_forest(x_dev, s),
        "Gradient boosting": lambda s: boosting(x_dev, s),
    }
    if deep:
        import tensorflow as tf

        report["versions"]["tensorflow"] = tf.__version__
        models.update({
            "Neural network (MLP)": lambda s: MLP(seed=s),
            "Autoencoder + logistic regression": lambda s: AutoencoderMLP(seed=s),
            "Feature attention network": lambda s: FeatureAttention(seed=s),
        })
    e1 = {}
    for name, make in models.items():
        print("running", name, flush=True)
        e1[name] = cv(make)
    show("E1 model comparison", e1)
    base = e1["Logistic regression"]
    report["E1_models"] = {name: short(r) for name, r in e1.items()}
    report["E1_compared_with_logistic"] = {
        name: paired(r, base) for name, r in e1.items() if name != "Logistic regression"}

    # E2: handling the imbalance
    e2 = {"No weighting": base,
          "Balanced class weights": cv(lambda s: logistic(x_dev, class_weight="balanced"))}
    show("E2 imbalance (logistic regression, threshold 0.5)", e2)
    plain = ev.out_of_fold(lambda s: logistic(x_dev), x_dev, y_dev)
    threshold = ev.best_f1_threshold(y_dev, plain)
    report["E2_imbalance"] = {name: short(r) for name, r in e2.items()}
    report["E2_threshold_tuning"] = {
        "chosen_threshold": threshold,
        "at_0.5": ev.metrics(y_dev, plain, 0.5),
        "at_chosen_threshold": ev.metrics(y_dev, plain, threshold),
        "note": "the threshold was chosen on these same out-of-fold predictions; E7 is the fair check",
    }

    # E3: what does leaving out protected attributes cost?
    fair_columns = [c for c in x_dev.columns if c not in PROTECTED]
    without = cv(lambda s: logistic(x_dev[fair_columns]), x_dev[fair_columns])
    e3 = {"All columns": base, "Without age, gender, marital status": without}
    show("E3 protected attributes", e3)
    report["E3_protected_attributes"] = {name: short(r) for name, r in e3.items()}
    report["E3_difference"] = paired(without, base)

    # E4: Job Embeddedness groups
    e4 = {}
    for group, columns in JET_GROUPS.items():
        kept = [c for c in x_dev.columns if c not in columns]
        e4[f"without {group}"] = cv(lambda s, k=kept: logistic(x_dev[k]), x_dev[kept])
        e4[f"only {group}"] = cv(lambda s, k=columns: logistic(x_dev[k]), x_dev[columns])
    named = {c for columns in JET_GROUPS.values() for c in columns}
    other = [c for c in x_dev.columns if c not in named]
    e4["only the other columns"] = cv(lambda s: logistic(x_dev[other]), x_dev[other])
    show("E4 Job Embeddedness groups", e4)
    report["E4_embeddedness"] = {name: short(r) for name, r in e4.items()}
    report["E4_other_columns"] = other

    # E5: the 500 rows of unknown origin
    with_extra, base_only, on_extra = [], [], []
    for train, test in ev.folds(x_dev, y_dev, repeats):
        model = logistic(x_dev).fit(x_dev.iloc[train], y_dev.iloc[train])
        base_only.append(ev.metrics(y_dev.iloc[test], model.predict_proba(x_dev.iloc[test])[:, 1])["roc_auc"])
        on_extra.append(ev.metrics(extra_y, model.predict_proba(extra_x)[:, 1])["roc_auc"])
        frame = pd.concat([x_dev.iloc[train], extra_x])
        target = pd.concat([y_dev.iloc[train], extra_y])
        model = logistic(x_dev).fit(frame, target)
        with_extra.append(ev.metrics(y_dev.iloc[test], model.predict_proba(x_dev.iloc[test])[:, 1])["roc_auc"])
    report["E5_extra_rows"] = {
        "trained on base rows, tested on base rows": float(np.mean(base_only)),
        "trained on base + 500 extra, tested on base rows": float(np.mean(with_extra)),
        "trained on base rows, tested on the 500 extra": float(np.mean(on_extra)),
        "extra_attrition_rate": float(extra_y.mean()),
        "base_attrition_rate": float(y.mean()),
        "most_repeated_income_in_extra": int(extra_x["MonthlyIncome"].value_counts().iloc[0]),
    }
    print("\n== E5", report["E5_extra_rows"])

    # E6: how much data is enough?
    sizes = {}
    for share in (0.1, 0.25, 0.5, 0.75, 1.0):
        scores = []
        for number, (train, test) in enumerate(ev.folds(x_dev, y_dev, repeats)):
            part = train
            if share < 1:
                part, _ = train_test_split(train, train_size=share, stratify=y_dev.iloc[train],
                                           random_state=number)
            model = logistic(x_dev).fit(x_dev.iloc[part], y_dev.iloc[part])
            scores.append(ev.metrics(y_dev.iloc[test], model.predict_proba(x_dev.iloc[test])[:, 1])["roc_auc"])
        sizes[str(int(round(share * len(x_dev) * 0.8)))] = float(np.mean(scores))
    report["E6_learning_curve"] = sizes
    print("== E6", sizes)

    # E7: the held-out test rows, used once, for the model the demo serves
    final = logistic(x_dev[fair_columns]).fit(x_dev[fair_columns], y_dev)
    probability = final.predict_proba(x_test[fair_columns])[:, 1]
    fair_oof = ev.out_of_fold(lambda s: logistic(x_dev[fair_columns]), x_dev[fair_columns], y_dev)
    final_threshold = ev.best_f1_threshold(y_dev, fair_oof)
    by_gender = {}
    for value in sorted(x_test["Gender"].unique()):
        mask = (x_test["Gender"] == value).to_numpy()
        predicted = probability[mask] >= final_threshold
        truth = y_test.to_numpy()[mask]
        by_gender[value] = {"people": int(mask.sum()), "left": int(truth.sum()),
                            "flagged_share": float(predicted.mean()),
                            "recall": float(predicted[truth == 1].mean())}
    rng = np.random.default_rng(ev.SEED)
    resampled = []
    for _ in range(2000):
        pick = rng.integers(0, len(y_test), len(y_test))
        if 0 < y_test.to_numpy()[pick].sum() < len(pick):
            resampled.append(ev.metrics(y_test.to_numpy()[pick], probability[pick])["roc_auc"])
    report["E7_held_out_test"] = {
        "model": "logistic regression without age, gender, marital status",
        "rows": len(y_test), "left": int(y_test.sum()),
        "threshold": final_threshold,
        "at_threshold": ev.metrics(y_test, probability, final_threshold),
        "at_0.5": ev.metrics(y_test, probability, 0.5),
        "roc_auc_95_interval": [float(np.quantile(resampled, 0.025)), float(np.quantile(resampled, 0.975))],
        "always_stays_accuracy": float(1 - y_test.mean()),
        "by_gender": by_gender,
    }
    print("== E7", json.dumps(report["E7_held_out_test"], indent=1))

    figures(report, y_test, probability, final, fair_columns)
    (RESULTS / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\nwritten to", RESULTS)
    return report


def figures(report, y_test, probability, final, columns):
    def save(name):
        plt.tight_layout()
        plt.savefig(RESULTS / name, dpi=140)
        plt.close()

    names = list(report["E1_models"])
    means = [report["E1_models"][n]["roc_auc"]["mean"] for n in names]
    spread = [report["E1_models"][n]["roc_auc"]["std"] for n in names]
    plt.figure(figsize=(9, 4.2))
    plt.barh(names[::-1], means[::-1], xerr=spread[::-1], color="#3b6ea8", capsize=3)
    plt.axvline(0.5, color="grey", linestyle="--", linewidth=1)
    plt.xlim(0.4, 0.9)
    plt.xlabel("ROC AUC, cross-validation (line = spread across folds)")
    plt.title("E1: model comparison")
    save("e1_models.png")

    labels = list(report["E4_embeddedness"])
    plt.figure(figsize=(9, 4))
    plt.barh(labels[::-1], [report["E4_embeddedness"][n]["roc_auc"]["mean"] for n in labels][::-1], color="#6a8f5a")
    plt.axvline(report["E1_models"]["Logistic regression"]["roc_auc"]["mean"], color="black",
                linestyle="--", linewidth=1, label="all columns")
    plt.xlim(0.5, 0.9)
    plt.xlabel("ROC AUC")
    plt.title("E4: Job Embeddedness column groups")
    plt.legend()
    save("e4_embeddedness.png")

    sizes = report["E6_learning_curve"]
    plt.figure(figsize=(7, 4))
    plt.plot([int(k) for k in sizes], list(sizes.values()), marker="o")
    plt.xlabel("training rows")
    plt.ylabel("ROC AUC")
    plt.title("E6: learning curve (logistic regression)")
    save("e6_learning_curve.png")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    false_rate, true_rate, _ = roc_curve(y_test, probability)
    left.plot(false_rate, true_rate)
    left.plot([0, 1], [0, 1], "--", color="grey")
    left.set(xlabel="share of stayers flagged", ylabel="share of leavers found", title="E7: ROC, held-out test")
    precision, recall, _ = precision_recall_curve(y_test, probability)
    right.plot(recall, precision)
    right.axhline(y_test.mean(), linestyle="--", color="grey")
    right.set(xlabel="recall", ylabel="precision", title="E7: precision and recall, held-out test")
    save("e7_test_curves.png")

    weights = pd.Series(final[-1].coef_[0], index=final[0].get_feature_names_out())
    weights.index = weights.index.str.replace("numbers__|categories__", "", regex=True)
    top = weights.reindex(weights.abs().sort_values(ascending=False).index[:15])[::-1]
    plt.figure(figsize=(9, 5))
    plt.barh(top.index, top.values, color=["#b0533c" if v > 0 else "#3b6ea8" for v in top.values])
    plt.title("Final model: strongest weights (red raises the risk of leaving)")
    save("final_weights.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--no-deep", action="store_true", help="skip the TensorFlow models")
    parser.add_argument("--repeats", type=int, default=3, help="cross-validation repeats (default 3)")
    args = parser.parse_args()
    run(deep=not args.no_deep, repeats=args.repeats)


if __name__ == "__main__":
    main()
