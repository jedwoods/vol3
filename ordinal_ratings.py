"""Treat the rating as an ordered band and score classifiers without R².

Bands are fixed on the 1–10 scale, not on quantiles, so a band means the
same thing in the training set and the test set.

    Poor         rating < 5
    Fair         5 ≤ rating < 6
    Good         6 ≤ rating < 7
    Very good    7 ≤ rating < 8
    Excellent    rating ≥ 8

The fit measure is quadratic weighted kappa: agreement on the band, with a
miss of two bands counted more heavily than a miss of one, and corrected for
agreement that the class sizes would produce by chance.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"

# Right edge is open except the last band, which includes 10.
BIN_EDGES = [0, 5, 6, 7, 8, 11]
BANDS = ["Poor", "Fair", "Good", "Very good", "Excellent"]
BAND_RANGE = {
    "Poor": "under 5",
    "Fair": "5 to under 6",
    "Good": "6 to under 7",
    "Very good": "7 to under 8",
    "Excellent": "8 or higher",
}


def assign_bands(ratings: pd.Series) -> pd.Series:
    bands = pd.cut(
        ratings,
        bins=BIN_EDGES,
        labels=BANDS,
        right=False,
        include_lowest=True,
    )
    if bands.isna().any():
        raise ValueError("a rating fell outside the bands")
    return bands.astype(str)


def _codes(labels) -> np.ndarray:
    lookup = {name: i for i, name in enumerate(BANDS)}
    return np.array([lookup[str(label)] for label in labels], dtype=int)


def ordinal_scores(y_true, y_pred, proba=None) -> dict[str, float]:
    """Classification scores that use the order of the bands."""
    true_code = _codes(y_true)
    pred_code = _codes(y_pred)
    distance = np.abs(true_code - pred_code)
    scores = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "within_one_band": float(np.mean(distance <= 1)),
        "ordinal_MAE": float(np.mean(distance)),
        "quadratic_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
    }
    if proba is not None:
        scores["macro_ROC_AUC"] = float(
            roc_auc_score(true_code, proba, multi_class="ovr", average="macro")
        )
    return scores


class CumulativeOrdinalLogistic:
    """One logistic regression per cut, for P(band index > k).

    Class probabilities come from adjacent cuts. The fitted probabilities
    are forced to be nonincreasing in k so the class probabilities stay
    nonnegative.
    """

    def fit(self, X, y):
        codes = _codes(y)
        self.models_ = []
        for cut in range(len(BANDS) - 1):
            model = Pipeline([
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, random_state=42)),
            ])
            model.fit(X, (codes > cut).astype(int))
            self.models_.append(model)
        return self

    def predict_proba(self, X) -> np.ndarray:
        survival = np.column_stack([
            model.predict_proba(X)[:, 1] for model in self.models_
        ])
        survival = np.minimum.accumulate(survival, axis=1)
        n_bands = len(BANDS)
        proba = np.zeros((len(X), n_bands))
        proba[:, 0] = 1.0 - survival[:, 0]
        for index in range(1, n_bands - 1):
            proba[:, index] = survival[:, index - 1] - survival[:, index]
        proba[:, -1] = survival[:, -1]
        proba = np.clip(proba, 0.0, None)
        totals = proba.sum(axis=1, keepdims=True)
        return proba / totals

    def predict(self, X) -> np.ndarray:
        return np.array(BANDS)[self.predict_proba(X).argmax(axis=1)]


def _modal_predict(y_train, n_test: int) -> np.ndarray:
    mode = pd.Series(y_train).mode().iloc[0]
    return np.full(n_test, mode)


def _modal_proba(y_train, n_test: int) -> np.ndarray:
    codes = _codes(y_train)
    counts = np.bincount(codes, minlength=len(BANDS)).astype(float)
    return np.tile(counts / counts.sum(), (n_test, 1))


def fit_ordinal(X_train, X_test, y_train, y_test) -> dict[str, object]:
    """Fit band classifiers on one split and score them on the test bands."""
    train_band = assign_bands(y_train)
    test_band = assign_bands(y_test)

    multinomial = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    boosting = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_depth=6,
        random_state=42,
    )
    ordinal = CumulativeOrdinalLogistic()
    regressor = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.08,
        max_depth=6,
        random_state=42,
    )

    multinomial.fit(X_train, train_band)
    boosting.fit(X_train, train_band)
    ordinal.fit(X_train, train_band)
    regressor.fit(X_train, y_train)

    clipped = np.clip(regressor.predict(X_test), 1.0, 10.0)
    binned_regression = assign_bands(pd.Series(clipped, index=y_test.index))
    named_proba = {
        "Modal band": _modal_proba(train_band, len(y_test)),
        "Multinomial logistic": _align_proba(multinomial, X_test),
        "Cumulative ordinal logistic": ordinal.predict_proba(X_test),
        "Gradient boosting classifier": _align_proba(boosting, X_test),
    }
    predictions = {
        "Modal band": _modal_predict(train_band, len(y_test)),
        "Multinomial logistic": multinomial.predict(X_test),
        "Cumulative ordinal logistic": ordinal.predict(X_test),
        "Gradient boosting classifier": boosting.predict(X_test),
        "Boosting regressor, then binned": binned_regression.to_numpy(),
    }
    rows = []
    for name, predicted in predictions.items():
        rows.append({
            "model": name,
            **ordinal_scores(test_band, predicted, named_proba.get(name)),
        })
    scores = pd.DataFrame(rows).set_index("model")
    chosen = scores["quadratic_kappa"].idxmax()
    return {
        "train_bands": train_band,
        "test_bands": test_band,
        "scores": scores,
        "predictions": predictions,
        "probabilities": named_proba,
        "chosen": chosen,
        "band_counts": train_band.value_counts().reindex(BANDS),
    }


def _align_proba(model, X) -> np.ndarray:
    """Put predict_proba columns in BANDS order."""
    classes = list(model.classes_) if hasattr(model, "classes_") else list(model.named_steps["model"].classes_)
    proba = model.predict_proba(X)
    order = [classes.index(band) for band in BANDS]
    return proba[:, order]


def roc_frame(y_true, proba) -> pd.DataFrame:
    true_code = _codes(y_true)
    rows = []
    curves = {}
    for index, band in enumerate(BANDS):
        fpr, tpr, _ = roc_curve(true_code == index, proba[:, index])
        area = float(roc_auc_score(true_code == index, proba[:, index]))
        curves[band] = (fpr, tpr)
        rows.append({
            "band": band,
            "range": BAND_RANGE[band],
            "test_films": int(np.sum(true_code == index)),
            "ROC_AUC": area,
        })
    return pd.DataFrame(rows).set_index("band"), curves


def save_roc_plot(y_true, proba, path: Path | None = None) -> Path:
    path = FIGURES / "ordinal_roc.pdf" if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table, curves = roc_frame(y_true, proba)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for band in BANDS:
        fpr, tpr = curves[band]
        area = table.loc[band, "ROC_AUC"]
        ax.plot(fpr, tpr, linewidth=2, label=f"{band} ({BAND_RANGE[band]}), AUC {area:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.4", linewidth=1, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("One-versus-rest ROC curves by rating band")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    return path


TENTH_TOLERANCES = np.round(np.arange(0.0, 2.01, 0.1), 1)


def _tenth_index(values) -> np.ndarray:
    """Nearest tenth, as an integer number of tenths from 0 (10 means 1.0)."""
    return np.rint(np.asarray(values, dtype=float) * 10).astype(int)


def tenth_scores(y_true, y_pred) -> dict[str, float]:
    """Scores on the 0.1 scale. Errors are in rating points, not band counts."""
    true = _tenth_index(y_true) / 10
    pred = _tenth_index(y_pred) / 10
    error = np.abs(true - pred)
    return {
        "exact_tenth": float(np.mean(error <= 1e-9)),
        "within_0.1": float(np.mean(error <= 0.1 + 1e-9)),
        "within_0.5": float(np.mean(error <= 0.5 + 1e-9)),
        "within_1.0": float(np.mean(error <= 1.0 + 1e-9)),
        "MAE_points": float(np.mean(error)),
        "quadratic_kappa": float(
            cohen_kappa_score(_tenth_index(y_true), _tenth_index(y_pred), weights="quadratic")
        ),
    }


def tolerance_curve(y_true, y_pred, tolerances=TENTH_TOLERANCES) -> np.ndarray:
    error = np.abs(_tenth_index(y_true) - _tenth_index(y_pred)) / 10
    return np.array([float(np.mean(error <= tol + 1e-9)) for tol in tolerances])


def fit_tenths(X_train, X_test, y_train, y_test) -> dict[str, object]:
    """Classify the displayed tenth, then score in rating points.

    IMDb averageRating is already recorded to one decimal, so a bin width
    of 0.1 is one class per displayed rating, from 1.0 through 10.0.
    """
    train_code = _tenth_index(y_train)
    multinomial = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    # A few tenths, such as 10.0, have a single training film. Early stopping
    # would stratify those classes and refuse to fit.
    boosting = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_depth=6,
        early_stopping=False,
        random_state=42,
    )
    regressor = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.08,
        max_depth=6,
        random_state=42,
    )
    multinomial.fit(X_train, train_code)
    boosting.fit(X_train, train_code)
    regressor.fit(X_train, y_train)

    mode = int(pd.Series(train_code).mode().iloc[0])
    predictions = {
        "Modal tenth": np.full(len(y_test), mode / 10),
        "Multinomial logistic": multinomial.predict(X_test) / 10,
        "Gradient boosting classifier": boosting.predict(X_test) / 10,
        "Boosting regressor, nearest tenth": np.clip(regressor.predict(X_test), 1.0, 10.0),
    }
    rows = [{"model": name, **tenth_scores(y_test, pred)} for name, pred in predictions.items()]
    scores = pd.DataFrame(rows).set_index("model")

    # Same predictions, read back through the one-point bands.
    coarse_rows = []
    true_band = assign_bands(y_test)
    for name, pred in predictions.items():
        pred_band = assign_bands(pd.Series(np.clip(pred, 1.0, 10.0), index=y_test.index))
        coarse_rows.append({"model": name, **ordinal_scores(true_band, pred_band)})
    coarse = pd.DataFrame(coarse_rows).set_index("model")
    curves = {
        name: tolerance_curve(y_test, pred) for name, pred in predictions.items()
    }
    return {
        "scores": scores,
        "coarse_scores": coarse,
        "curves": curves,
        "tolerances": TENTH_TOLERANCES,
        "predictions": predictions,
    }


def save_tolerance_plot(curves: dict[str, np.ndarray], tolerances=TENTH_TOLERANCES, path: Path | None = None) -> Path:
    path = FIGURES / "tenth_tolerance.pdf" if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    for name, share in curves.items():
        ax.plot(tolerances, share, linewidth=2, marker="o", markersize=3.5, label=name)
    ax.set_xlabel("Allowed absolute error (rating points)")
    ax.set_ylabel("Share of test films within the allowance")
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 1)
    ax.set_title("How often a 0.1-point prediction lands close enough")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    return path


def save_tenth_confusion_plot(y_true, y_pred, path: Path | None = None) -> Path:
    """Row-normalized confusion of the 91 displayed tenths.

    A 91-by-91 grid cannot carry a number in every cell. Color is the share
    of films with that true tenth, and the dashed line is an exact match.
    """
    path = FIGURES / "tenth_confusion.pdf" if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    codes = np.arange(10, 101)
    true_code = np.clip(_tenth_index(y_true), 10, 100)
    pred_code = np.clip(_tenth_index(y_pred), 10, 100)
    counts = confusion_matrix(true_code, pred_code, labels=codes)
    # A tenth with a handful of test films paints a whole cell from one movie.
    matrix = np.divide(
        counts,
        counts.sum(axis=1, keepdims=True),
        out=np.full(counts.shape, np.nan),
        where=counts.sum(axis=1, keepdims=True) >= 30,
    )
    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    image = ax.imshow(
        np.ma.masked_invalid(matrix),
        vmin=0,
        vmax=0.15,
        cmap="Blues",
        origin="lower",
        aspect="equal",
    )
    tick_pos = list(range(0, 91, 10))
    tick_labels = [f"{(10 + pos) / 10:.0f}" for pos in tick_pos]
    ax.set_xticks(tick_pos, tick_labels)
    ax.set_yticks(tick_pos, tick_labels)
    ax.set_xlabel("Predicted rating")
    ax.set_ylabel("True rating")
    ax.set_title("Where each true tenth is predicted")
    ax.plot([-0.5, 90.5], [-0.5, 90.5], color="0.25", linewidth=0.8, linestyle="--")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Share of that true rating")
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    return path


def save_confusion_plot(y_true, y_pred, path: Path | None = None) -> Path:
    path = FIGURES / "ordinal_confusion.pdf" if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y_true, y_pred, labels=BANDS, normalize="true")
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(BANDS)), BANDS, rotation=30, ha="right")
    ax.set_yticks(range(len(BANDS)), BANDS)
    ax.set_xlabel("Predicted band")
    ax.set_ylabel("True band")
    ax.set_title("Share of each true band predicted as each band")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.55 else "black",
                fontsize=8,
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    return path
