"""Fit the rating models and the statistical checks around them.

Linear, ridge, lasso, random forest, and gradient boosting share one split.
The linear model also gets analytical and jackknife standard errors, a
leave-one-out (PRESS) error, and variance-inflation factors. PCA is fit on
the genre columns only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NUMERIC = ["startYear", "runtimeMinutes"]
ALPHAS = np.logspace(-3, 3, 25)


def regression_scores(y_true, y_pred) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def _design(frame: pd.DataFrame, year_mean: float, runtime_mean: float) -> np.ndarray:
    """Intercept, centered year, centered runtime, then genre indicators.

    Centering keeps the year column from dominating X'X. Coefficients on
    year and runtime stay in rating points per year and per minute.
    """
    year = frame["startYear"].to_numpy(dtype=float) - year_mean
    runtime = frame["runtimeMinutes"].to_numpy(dtype=float) - runtime_mean
    genres = frame.drop(columns=NUMERIC).to_numpy(dtype=float)
    return np.column_stack([np.ones(len(frame)), year, runtime, genres])


def ols_jackknife(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict[str, float]]:
    """Ordinary least squares with analytical SEs and delete-one jackknife SEs.

    Leave-one-out residuals are e_i / (1 - h_ii). Their mean square is the
    PRESS estimate of MSE, which is the jackknife prediction error for a
    linear model and does not require n refits.
    """
    year_mean = float(X["startYear"].mean())
    runtime_mean = float(X["runtimeMinutes"].mean())
    design = _design(X, year_mean, runtime_mean)
    target = y.to_numpy(dtype=float)
    n, p = design.shape
    beta, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    fitted = design @ beta
    resid = target - fitted
    q_factor, _ = np.linalg.qr(design, mode="reduced")
    leverage = np.sum(q_factor * q_factor, axis=1)
    leverage = np.clip(leverage, 0.0, 1.0 - 1e-12)
    gram_inv = np.linalg.inv(design.T @ design)
    adjusted = resid / (1.0 - leverage)
    # beta_(i) = beta - (X'X)^{-1} x_i * e_i / (1 - h_ii)
    leave_one_out = beta - (design @ gram_inv) * adjusted[:, None]
    center = leave_one_out.mean(axis=0)
    jackknife_var = (n - 1) / n * np.sum((leave_one_out - center) ** 2, axis=0)
    sigma2 = float(np.sum(resid**2) / (n - p))
    analytical_se = np.sqrt(sigma2 * np.diag(gram_inv))
    names = ["intercept", "startYear", "runtimeMinutes", *X.columns.drop(NUMERIC)]
    coefficients = pd.DataFrame(
        {
            "coefficient": beta,
            "analytical_se": analytical_se,
            "jackknife_se": np.sqrt(jackknife_var),
        },
        index=names,
    )
    coefficients["t_jackknife"] = coefficients["coefficient"] / coefficients["jackknife_se"]
    ss_tot = float(np.sum((target - target.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot
    summary = {
        "train_MSE": float(np.mean(resid**2)),
        "train_R2": r2,
        "adjusted_R2": 1.0 - (1.0 - r2) * (n - 1) / (n - p),
        "jackknife_MSE": float(np.mean(adjusted**2)),
        "jackknife_RMSE": float(np.sqrt(np.mean(adjusted**2))),
        "max_leverage": float(leverage.max()),
        "condition_number": float(np.linalg.cond(design)),
        "n": n,
        "p": p,
    }
    return coefficients.sort_values("coefficient", key=np.abs, ascending=False), summary


def variance_inflation(X: pd.DataFrame) -> pd.DataFrame:
    """VIF of each column from its R² on the other columns."""
    rows = []
    for column in X.columns:
        others = X.drop(columns=column)
        fitted = LinearRegression().fit(others, X[column])
        r2 = float(fitted.score(others, X[column]))
        vif = np.inf if r2 >= 1.0 else 1.0 / (1.0 - r2)
        rows.append({"feature": column, "R2_on_others": r2, "VIF": vif})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def fit_regressors(X_train, X_test, y_train, y_test, pca_columns=None) -> pd.DataFrame:
    """Score every rating model on the held-out 20%.

    PCA compresses `pca_columns` (default: every column except year and
    runtime, i.e. the genre indicators) and passes the rest through scaled.
    """
    rows = []
    baseline = np.full(len(y_test), float(y_train.mean()))
    rows.append({"model": "Train-mean baseline", **regression_scores(y_test, baseline)})

    linear = Pipeline([
        ("scale", StandardScaler()),
        ("model", LinearRegression()),
    ])
    ridge = Pipeline([
        ("scale", StandardScaler()),
        ("model", RidgeCV(alphas=ALPHAS)),
    ])
    lasso = Pipeline([
        ("scale", StandardScaler()),
        ("model", LassoCV(alphas=ALPHAS, cv=5, max_iter=8000, random_state=42, n_jobs=-1)),
    ])
    forest = RandomForestRegressor(
        n_estimators=150,
        min_samples_leaf=5,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )
    boosting = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.08,
        max_depth=6,
        random_state=42,
    )
    fitted = {}
    for name, model in (
        ("Linear regression", linear),
        ("Ridge", ridge),
        ("Lasso", lasso),
        ("Random forest", forest),
        ("HistGradientBoosting", boosting),
    ):
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({"model": name, **regression_scores(y_test, pred)})
        fitted[name] = model

    pca_pred, pca_info = _pca_predict(X_train, X_test, y_train, pca_columns)
    rows.append({"model": "PCA + linear regression", **regression_scores(y_test, pca_pred)})
    table = pd.DataFrame(rows).set_index("model")
    table.attrs["fitted"] = fitted
    table.attrs["pca"] = pca_info
    table.attrs["predictions"] = {
        "Linear regression": fitted["Linear regression"].predict(X_test),
        "HistGradientBoosting": fitted["HistGradientBoosting"].predict(X_test),
    }
    return table


def _pca_predict(X_train, X_test, y_train, pca_columns=None):
    if pca_columns is None:
        pca_columns = [c for c in X_train.columns if c not in NUMERIC]
    genre_cols = list(pca_columns)
    passthrough = [c for c in X_train.columns if c not in genre_cols]
    pca = PCA(n_components=0.90, random_state=42)
    genre_train = pca.fit_transform(X_train[genre_cols])
    genre_test = pca.transform(X_test[genre_cols])
    scaler = StandardScaler()
    numeric_train = scaler.fit_transform(X_train[passthrough])
    numeric_test = scaler.transform(X_test[passthrough])
    model = LinearRegression().fit(
        np.hstack([numeric_train, genre_train]),
        y_train,
    )
    pred = model.predict(np.hstack([numeric_test, genre_test]))
    info = {
        "components": int(pca.n_components_),
        "variance_explained": float(pca.explained_variance_ratio_.sum()),
        "ratio": pca.explained_variance_ratio_,
    }
    return pred, info


def pca_variance_table(X_train: pd.DataFrame) -> pd.DataFrame:
    genre_cols = [c for c in X_train.columns if c not in NUMERIC]
    pca = PCA(random_state=42).fit(X_train[genre_cols])
    ratio = pca.explained_variance_ratio_
    return pd.DataFrame(
        {
            "component": np.arange(1, len(ratio) + 1),
            "variance_share": ratio,
            "cumulative_share": np.cumsum(ratio),
        }
    )


def residual_summary(y_true, y_pred) -> dict[str, float]:
    resid = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return {
        "residual_mean": float(resid.mean()),
        "residual_std": float(resid.std(ddof=1)),
        "residual_skew": float(pd.Series(resid).skew()),
        "within_0.5_points": float(np.mean(np.abs(resid) <= 0.5)),
        "within_1_point": float(np.mean(np.abs(resid) <= 1.0)),
    }


def high_rating_logistic(X_train, X_test, y_train, y_test, threshold: float = 7.0) -> dict[str, float]:
    """Classify films at or above `threshold` rating points."""
    train_label = (y_train >= threshold).astype(int)
    test_label = (y_test >= threshold).astype(int)
    model = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, train_label)
    proba = model.predict_proba(X_test)[:, 1]
    predicted = (proba >= 0.5).astype(int)
    majority = int(train_label.mode().iloc[0])
    return {
        "threshold": threshold,
        "test_positive_rate": float(test_label.mean()),
        "majority_accuracy": float(np.mean(test_label.to_numpy() == majority)),
        "accuracy": float(accuracy_score(test_label, predicted)),
        "ROC_AUC": float(roc_auc_score(test_label, proba)),
        "log_loss": float(log_loss(test_label, proba)),
    }


def evaluate(X_train, X_test, y_train, y_test) -> dict[str, object]:
    """Fit the model list and the statistical measurements on one split."""
    scores = fit_regressors(X_train, X_test, y_train, y_test)
    coefficients, ols_summary = ols_jackknife(X_train, y_train)
    residuals = pd.DataFrame(
        {
            name: residual_summary(y_test, pred)
            for name, pred in scores.attrs["predictions"].items()
        }
    ).T
    pca = pca_variance_table(X_train)
    keep = pca.loc[pca["cumulative_share"] < 0.90, "component"]
    components_for_90 = int(keep.max()) + 1 if len(keep) else 1
    return {
        "scores": scores.round(4),
        "coefficients": coefficients,
        "ols_summary": ols_summary,
        "vif": variance_inflation(X_train),
        "pca": pca,
        "pca_components_for_90": components_for_90,
        "pca_fit": scores.attrs["pca"],
        "residuals": residuals,
        "logistic": high_rating_logistic(X_train, X_test, y_train, y_test),
        "fitted": scores.attrs["fitted"],
    }


def _check_jackknife() -> None:
    """PRESS MSE must match brute-force leave-one-out on a tiny design."""
    rng = np.random.default_rng(0)
    n = 40
    frame = pd.DataFrame(
        {
            "startYear": rng.normal(2000, 15, n),
            "runtimeMinutes": rng.normal(100, 12, n),
            "Drama": rng.integers(0, 2, n),
        }
    )
    y = pd.Series(
        0.01 * (frame["startYear"] - 2000)
        + 0.02 * (frame["runtimeMinutes"] - 100)
        + 0.4 * frame["Drama"]
        + rng.normal(0, 0.2, n)
    )
    _, summary = ols_jackknife(frame, y)
    year_mean = float(frame["startYear"].mean())
    runtime_mean = float(frame["runtimeMinutes"].mean())
    errors = []
    for i in range(n):
        hold = frame.drop(frame.index[i])
        design = _design(hold, year_mean, runtime_mean)
        beta, _, _, _ = np.linalg.lstsq(design, y.drop(y.index[i]), rcond=None)
        row = _design(frame.iloc[[i]], year_mean, runtime_mean)
        errors.append(float(y.iloc[i] - row @ beta))
    brute = float(np.mean(np.square(errors)))
    if abs(brute - summary["jackknife_MSE"]) > 1e-6:
        raise RuntimeError(f"jackknife MSE {summary['jackknife_MSE']} != brute {brute}")


if __name__ == "__main__":
    _check_jackknife()
    print("jackknife check passed")
