from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import step1 as core


def indicator_pipeline():
    # Isolate the extended schema so the original estimator retains its 11 predictors.
    spec = importlib.util.spec_from_file_location("indicator_core", core.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.COLS = [*core.COLS[:-1], "chol_missing", "target"]
    module.BINARY = [*core.BINARY, "chol_missing"]
    return module


def regression_impute(training, validation):
    continuous = [name for name in core.NUM if name != "chol"]
    predictors = ColumnTransformer([
        ("continuous", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), continuous),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore")), core.NOMINAL + core.BINARY)
    ])
    model = make_pipeline(predictors, Ridge(alpha=1.0))
    observed = training.chol.notna()
    model.fit(training.loc[observed], training.loc[observed, "chol"])
    for frame in (training, validation):
        missing = frame.chol.isna()
        if missing.any():
            frame.loc[missing, "chol"] = model.predict(frame.loc[missing])


def main():
    data = core.load_data()
    raw, _, y, _ = core.split_data(data)
    X = core.cleaned_features(raw)
    counts = pd.crosstab(X.chol.isna().rename("chol_missing"), y)
    extended = indicator_pipeline()
    rows = []
    for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1):
        for arm in ("Median", "Median + indicator", "Multivariable ridge"):
            train, valid = X.iloc[tr].copy(), X.iloc[va].copy()
            schema = core
            if arm == "Median + indicator":
                schema = extended
                for frame in (train, valid):
                    frame["chol_missing"] = frame.chol.isna().astype(int)
            elif arm == "Multivariable ridge":
                regression_impute(train, valid)
            forest = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1)
            model = schema.ClinicalEstimator(model=forest, ratio=0.5)
            model.fit(train, y.iloc[tr])
            prob = model.predict_proba(valid)[:, 1]
            rows.append((fold, arm, roc_auc_score(y.iloc[va], prob),
                         brier_score_loss(y.iloc[va], prob)))
    scores = pd.DataFrame(rows, columns=["Fold", "Method", "ROC_AUC", "Brier"])
    baseline = scores[scores.Method == "Median"].set_index("Fold")
    for metric in ["ROC_AUC", "Brier"]:
        scores["Delta_" + metric] = scores[metric] - scores.Fold.map(baseline[metric])
    summary = scores.groupby("Method", sort=False).mean(numeric_only=True).drop(columns="Fold")
    output = Path(__file__).with_name("cholesterol_sensitivity.xlsx")
    with pd.ExcelWriter(output) as writer:
        counts.to_excel(writer, sheet_name="Development counts")
        scores.to_excel(writer, sheet_name="Fold scores", index=False)
        summary.to_excel(writer, sheet_name="Mean scores")
    print(counts, scores.to_string(index=False), summary, sep="\n")


if __name__ == "__main__":
    main()
