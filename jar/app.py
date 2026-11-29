"""
Small demo: enter a (fictional) employee profile and see the estimated risk of
leaving, with what pushed it up or down.

    python -m jar.app          # http://127.0.0.1:5057

It serves the same model as experiment E7: logistic regression that does not use
age, gender or marital status. The data is fictional. Do not use this to make
decisions about real people.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from . import evaluate as ev
from .data import PROTECTED, categorical_columns, load
from .models import logistic

# The fields shown in the form; every other column is held at its typical value.
FORM = [
    ("OverTime", "Works overtime"),
    ("BusinessTravel", "Business travel"),
    ("JobRole", "Job role"),
    ("JobLevel", "Job level (1-5)"),
    ("MonthlyIncome", "Monthly income"),
    ("StockOptionLevel", "Stock option level (0-3)"),
    ("YearsAtCompany", "Years at the company"),
    ("YearsSinceLastPromotion", "Years since last promotion"),
    ("NumCompaniesWorked", "Companies worked at before"),
    ("DistanceFromHome", "Distance from home"),
    ("JobSatisfaction", "Job satisfaction (1-4)"),
    ("EnvironmentSatisfaction", "Environment satisfaction (1-4)"),
    ("WorkLifeBalance", "Work-life balance (1-4)"),
    ("JobInvolvement", "Job involvement (1-4)"),
]


@lru_cache(maxsize=1)
def trained():
    """Train on the development rows at start-up (under a second)."""
    from sklearn.model_selection import train_test_split

    x, y, _, _ = load()
    x = x.drop(columns=PROTECTED)
    x_dev, _, y_dev, _ = train_test_split(x, y, test_size=0.2, stratify=y, random_state=ev.SEED)
    model = logistic(x_dev).fit(x_dev, y_dev)
    threshold = ev.best_f1_threshold(y_dev, ev.out_of_fold(lambda s: logistic(x_dev), x_dev, y_dev))
    categorical = categorical_columns(x_dev)
    typical = {c: (x_dev[c].mode()[0] if c in categorical else float(x_dev[c].median())) for c in x_dev}
    fields = []
    for name, label in FORM:
        field = {"name": name, "label": label, "value": typical[name]}
        if name in categorical:
            field["options"] = sorted(x_dev[name].unique())
        else:
            field["min"], field["max"] = int(x_dev[name].min()), int(x_dev[name].max())
            field["value"] = int(round(typical[name]))
        fields.append(field)
    return model, threshold, typical, fields, x_dev


def read_profile(values):
    """Check the submitted values and fill the remaining columns with typical ones."""
    _, _, typical, fields, _ = trained()
    profile = dict(typical)
    for field in fields:
        raw = values.get(field["name"], field["value"])
        if "options" in field:
            if raw not in field["options"]:
                raise ValueError(f"{field['label']}: choose one of the listed values.")
            profile[field["name"]] = raw
        else:
            try:
                number = float(raw)
            except (TypeError, ValueError):
                raise ValueError(f"{field['label']}: enter a number.") from None
            if not field["min"] <= number <= field["max"]:
                raise ValueError(f"{field['label']}: must be between {field['min']} and {field['max']}.")
            profile[field["name"]] = number
    return profile


def assess(values):
    model, threshold, typical, _, x_dev = trained()
    profile = read_profile(values)
    frame = pd.DataFrame([profile])[x_dev.columns]
    probability = float(model.predict_proba(frame)[0, 1])

    # Contribution of each answer compared with the typical employee, in log-odds.
    transform, classifier = model[0], model[-1]
    difference = transform.transform(frame)[0] - transform.transform(pd.DataFrame([typical])[x_dev.columns])[0]
    contribution = difference * classifier.coef_[0]
    names = transform.get_feature_names_out()
    totals = {}
    for column, label in FORM:
        mask = np.array([n == f"numbers__{column}" or n.startswith(f"categories__{column}_") for n in names])
        totals[label] = float(contribution[mask].sum())
    ordered = sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)
    return {
        "probability": probability,
        "threshold": threshold,
        "flagged": probability >= threshold,
        "raises": [label for label, value in ordered if value > 0.05][:4],
        "lowers": [label for label, value in ordered if value < -0.05][:4],
    }


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

    @app.after_request
    def headers(response):
        response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.route("/", methods=["GET", "POST"])
    def index():
        _, _, _, fields, _ = trained()
        result, error, status = None, None, 200
        values = {f["name"]: f["value"] for f in fields}
        if request.method == "POST":
            values.update(request.form.to_dict())
            try:
                result = assess(request.form)
            except ValueError as problem:
                error, status = str(problem), 400
        return render_template("index.html", fields=fields, values=values, result=result, error=error), status

    @app.post("/api/assess")
    def api():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="Send a JSON object of field values."), 400
        try:
            return jsonify(assess(data))
        except ValueError as problem:
            return jsonify(error=str(problem)), 400

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5057)
