"""Run the project.ipynb models on two feature sets and compare them.

The base set is what project.ipynb uses: year, runtime, and genre indicators.
The full set adds the people and title features from people_features.py.
Every function takes a train/test split, so the same comparison runs on a
random split and on a split by release year.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import people_features as pf
from model_fit import fit_regressors, residual_summary
from ordinal_ratings import BANDS, fit_ordinal

TRACK_RECORDS = ("director", "writer", "cast")
HIGH_RATING = 7.0


def load_sources(movies: pd.DataFrame) -> dict:
    """Read the people and title data once for every split."""
    tconsts = movies["tconst"]
    directors = pf.read_crew(tconsts, "directors")
    writers = pf.read_crew(tconsts, "writers")
    principal_cast = pf.read_principal_cast(tconsts)
    people = pf.read_people(set(directors["nconst"]))
    return {
        "director": directors,
        "writer": writers,
        "cast": principal_cast[principal_cast["credit_order"] < pf.TOP_BILLED],
        "no_ratings": pd.concat(
            [
                pf.career_features(movies, directors, writers, people["birthYear"]),
                pf.cast_size(movies, principal_cast),
                pf.title_features(movies, pf.read_original_titles(tconsts)),
            ],
            axis=1,
        ),
    }


def split_features(movies, X, y, train_mask, sources, shrink: float = 5):
    """Base and full feature matrices for one split.

    Track records use training ratings only: out-of-fold for training films,
    and the whole training set for test films. director_age is missing for
    about 38% of films. Linear models can't take missing values, so it is
    filled with the training median and a missing-value flag is added.
    """
    train_mask = np.asarray(train_mask, dtype=bool)
    ids = movies["tconst"].reset_index(drop=True)
    train_ids, test_ids = ids[train_mask], ids[~train_mask]
    rating = movies.set_index("tconst")["averageRating"]

    train_parts, test_parts = [], []
    for prefix in TRACK_RECORDS:
        tr, te = pf.oof_track_record(sources[prefix], rating, train_ids, test_ids, prefix, shrink)
        train_parts.append(tr)
        test_parts.append(te)
    train_parts.append(sources["no_ratings"].loc[train_ids])
    test_parts.append(sources["no_ratings"].loc[test_ids])

    extra_train = pd.concat(train_parts, axis=1).loc[train_ids].reset_index(drop=True)
    extra_test = pd.concat(test_parts, axis=1).loc[test_ids].reset_index(drop=True)
    median_age = extra_train["director_age"].median()
    for frame in (extra_train, extra_test):
        frame["director_age_missing"] = frame["director_age"].isna().astype(int)
        frame["director_age"] = frame["director_age"].fillna(median_age)

    base_train = X[train_mask].reset_index(drop=True)
    base_test = X[~train_mask].reset_index(drop=True)
    return {
        "base": (base_train, base_test),
        "full": (
            pd.concat([base_train, extra_train], axis=1),
            pd.concat([base_test, extra_test], axis=1),
        ),
        "y_train": y[train_mask].reset_index(drop=True),
        "y_test": y[~train_mask].reset_index(drop=True),
    }


# Scoring ---------------------------------------------------------------------

def regression_table(X_train, X_test, y_train, y_test) -> pd.DataFrame:
    """The project.ipynb regressors, plus the share of films within 0.5 and 1 point.

    The PCA row is left out: it compresses every non-numeric column, which
    is only meaningful when those columns are all genres.
    """
    table = fit_regressors(X_train, X_test, y_train, y_test).drop(index="PCA + linear regression")
    fitted = table.attrs["fitted"]
    within = {
        name: residual_summary(y_test, model.predict(X_test))
        for name, model in fitted.items()
    }
    within["Train-mean baseline"] = residual_summary(y_test, np.full(len(y_test), y_train.mean()))
    table["within_0.5"] = [within[m]["within_0.5_points"] for m in table.index]
    table["within_1.0"] = [within[m]["within_1_point"] for m in table.index]
    return table


def high_rating_table(X_train, X_test, y_train, y_test, threshold: float = HIGH_RATING):
    """Classify films rated at or above `threshold`. Positive class: highly rated."""
    train_label = (y_train >= threshold).astype(int).to_numpy()
    test_label = (y_test >= threshold).astype(int).to_numpy()
    models = {
        "Logistic regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=42)),
        ]),
        "Gradient boosting classifier": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, max_depth=6, random_state=42,
        ),
    }
    rows = []
    prior = train_label.mean()
    rows.append(_binary_scores("Always 'not highly rated'", test_label,
                               np.zeros(len(test_label), dtype=int),
                               np.full(len(test_label), prior)))
    for name, model in models.items():
        model.fit(X_train, train_label)
        proba = model.predict_proba(X_test)[:, 1]
        rows.append(_binary_scores(name, test_label, (proba >= 0.5).astype(int), proba))
    table = pd.DataFrame(rows).set_index("model")
    table.attrs["positive_rate"] = float(test_label.mean())
    return table


def _binary_scores(name, truth, predicted, proba) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, average="binary", zero_division=0
    )
    return {
        "model": name,
        "accuracy": accuracy_score(truth, predicted),
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc_score(truth, proba) if proba.std() > 0 else 0.5,
        "PR_AUC": average_precision_score(truth, proba),
        "log_loss": log_loss(truth, np.clip(proba, 1e-12, 1 - 1e-12)),
    }


def band_tables(X_train, X_test, y_train, y_test):
    """The project.ipynb rating-band models, with macro precision, recall, and F1.

    Also returns per-band precision, recall, and F1 for the model with the
    highest quadratic kappa.
    """
    result = fit_ordinal(X_train, X_test, y_train, y_test)
    truth = result["test_bands"]
    scores = result["scores"].copy()
    for name, predicted in result["predictions"].items():
        p, r, f, _ = precision_recall_fscore_support(
            truth, predicted, labels=BANDS, average="macro", zero_division=0
        )
        scores.loc[name, ["macro_precision", "macro_recall", "macro_F1"]] = [p, r, f]
    chosen = result["chosen"]
    p, r, f, support = precision_recall_fscore_support(
        truth, result["predictions"][chosen], labels=BANDS, zero_division=0
    )
    per_band = pd.DataFrame(
        {"precision": p, "recall": r, "F1": f, "test_films": support}, index=BANDS
    )
    per_band.attrs["model"] = chosen
    return scores, per_band


def run_all(split) -> dict:
    """Every table, for both feature sets, on one split."""
    out = {}
    for name in ("base", "full"):
        X_train, X_test = split[name]
        bands, per_band = band_tables(X_train, X_test, split["y_train"], split["y_test"])
        out[name] = {
            "regression": regression_table(X_train, X_test, split["y_train"], split["y_test"]),
            "high_rating": high_rating_table(X_train, X_test, split["y_train"], split["y_test"]),
            "bands": bands,
            "per_band": per_band,
        }
    return out


def side_by_side(results, table: str, columns) -> pd.DataFrame:
    """Base vs. full for the given columns, with the change."""
    base = results["base"][table][columns]
    full = results["full"][table][columns]
    out = pd.concat({"base": base, "full": full, "change": full - base}, axis=1)
    return out.swaplevel(axis=1).reindex(columns=columns, level=0)
