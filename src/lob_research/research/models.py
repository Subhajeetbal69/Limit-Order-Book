"""Interpretable baseline modeling ladder (Linear/Logistic -> Random Forest -> LightGBM)."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lob_research.research.statistics import oos_r2
from lob_research.research.targets import horizon_label, purged_time_split

DEFAULT_FEATURE_COLS: tuple[str, ...] = (
    "spread_bps",
    "microprice_diff_bps",
    "obi_l1",
    "obi_l5",
    "obi_weighted",
    "ofi_l1_1s_norm",
    "ofi_l5_1s_norm",
    "bid_ofi_l5_1s",
    "ask_ofi_l5_1s",
    "ask_depth_l5_chg_1s",
    "bid_depth_l5_chg_1s",
    "trade_imbalance_1s",
    "realized_vol_5s_bps",
)


@dataclass(frozen=True, slots=True)
class RegressionModelResult:
    """Out-of-sample evaluation of one regression model."""

    model_name: str
    horizon: str
    n_train: int
    n_test: int
    r2_train: float
    r2_oos: float
    rmse_oos: float
    rmse_zero_baseline: float
    ic_oos: float
    top_features: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class ClassificationModelResult:
    """Out-of-sample evaluation of one binary directional classifier (Up vs Non-Up)."""

    model_name: str
    horizon: str
    n_train: int
    n_test: int
    positive_rate_test: float
    auc_train: float
    auc_oos: float
    balanced_acc_oos: float
    log_loss_oos: float
    dummy_log_loss_oos: float
    top_features: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class ModelLadderOutput:
    """Combined regression and classification benchmark results at one horizon."""

    horizon_ms: int
    horizon: str
    regressors: tuple[RegressionModelResult, ...]
    classifiers: tuple[ClassificationModelResult, ...]


def _extract_feature_importance(
    estimator: object,
    feature_names: list[str],
    top_k: int = 5,
) -> tuple[tuple[str, float], ...]:
    raw: np.ndarray | None = None
    model = estimator.named_steps["model"] if isinstance(estimator, Pipeline) else estimator
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float).ravel()
        raw = np.abs(coef)
    elif hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float).ravel()

    if raw is None or raw.size != len(feature_names):
        return ()
    total = float(np.sum(raw))
    weights = raw / total if total > 0 else raw
    ranked = sorted(zip(feature_names, weights.tolist(), strict=True), key=lambda x: x[1], reverse=True)
    return tuple((name, float(val)) for name, val in ranked[:top_k])


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run_model_ladder(
    df: pl.DataFrame,
    *,
    target_horizon_ms: int = 1000,
    feature_cols: tuple[str, ...] = DEFAULT_FEATURE_COLS,
    train_frac: float = 0.7,
    random_state: int = 42,
) -> ModelLadderOutput:
    """Train and evaluate Linear/Logistic, Ridge, Random Forest, and LightGBM out-of-sample."""
    lbl = horizon_label(target_horizon_ms)
    target_col = f"fwd_ret_{lbl}_bps"
    usable_features = [c for c in feature_cols if c in df.columns]

    sub = df.filter(pl.col(target_col).is_not_null())
    train_df, test_df = purged_time_split(
        sub,
        train_frac=train_frac,
        embargo_ms=target_horizon_ms,
    )
    if train_df.height < 20 or test_df.height < 10 or not usable_features:
        return ModelLadderOutput(
            horizon_ms=target_horizon_ms,
            horizon=lbl,
            regressors=(),
            classifiers=(),
        )

    x_train = train_df.select(usable_features).to_numpy()
    y_train = train_df[target_col].to_numpy()
    x_test = test_df.select(usable_features).to_numpy()
    y_test = test_df[target_col].to_numpy()

    # Keep columns that are not completely NaN in train_df
    valid_col_mask = ~np.all(np.isnan(x_train), axis=0)
    usable_features = [c for c, ok in zip(usable_features, valid_col_mask, strict=True) if ok]
    x_train = x_train[:, valid_col_mask]
    x_test = x_test[:, valid_col_mask]

    if not usable_features:
        return ModelLadderOutput(
            horizon_ms=target_horizon_ms,
            horizon=lbl,
            regressors=(),
            classifiers=(),
        )

    regressors_spec = [
        (
            "LinearRegression",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", LinearRegression()),
                ]
            ),
        ),
        (
            "Ridge(alpha=10)",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", Ridge(alpha=10.0)),
                ]
            ),
        ),
        (
            "RandomForestRegressor",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=100,
                            max_depth=5,
                            min_samples_leaf=20,
                            n_jobs=1,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
        ),
        (
            "LGBMRegressor",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        LGBMRegressor(
                            n_estimators=100,
                            max_depth=4,
                            num_leaves=15,
                            learning_rate=0.05,
                            min_child_samples=20,
                            n_jobs=1,
                            random_state=random_state,
                            verbose=-1,
                        ),
                    ),
                ]
            ),
        ),
    ]

    reg_results: list[RegressionModelResult] = []
    rmse_zero = float(np.sqrt(np.mean(y_test**2)))
    for name, pipe in regressors_spec:
        pipe.fit(x_train, y_train)
        pred_tr = pipe.predict(x_train)
        pred_te = pipe.predict(x_test)
        reg_results.append(
            RegressionModelResult(
                model_name=name,
                horizon=lbl,
                n_train=int(y_train.size),
                n_test=int(y_test.size),
                r2_train=oos_r2(y_train, pred_tr),
                r2_oos=oos_r2(y_test, pred_te),
                rmse_oos=float(np.sqrt(np.mean((y_test - pred_te) ** 2))),
                rmse_zero_baseline=rmse_zero,
                ic_oos=_safe_corr(pred_te, y_test),
                top_features=_extract_feature_importance(pipe, usable_features),
            )
        )

    y_train_cls = (y_train > 0.0).astype(int)
    y_test_cls = (y_test > 0.0).astype(int)
    cls_results: list[ClassificationModelResult] = []

    if np.unique(y_train_cls).size >= 2 and np.unique(y_test_cls).size >= 2:
        train_pos_rate = float(np.mean(y_train_cls))
        dummy_probs = np.full_like(y_test_cls, train_pos_rate, dtype=float)
        dummy_ll = float(log_loss(y_test_cls, np.clip(dummy_probs, 1e-6, 1.0 - 1e-6)))

        classifiers_spec = [
            (
                "LogisticRegression",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("model", LogisticRegression(max_iter=500)),
                    ]
                ),
            ),
            (
                "RandomForestClassifier",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "model",
                            RandomForestClassifier(
                                n_estimators=100,
                                max_depth=5,
                                min_samples_leaf=20,
                                n_jobs=1,
                                random_state=random_state,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "LGBMClassifier",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "model",
                            LGBMClassifier(
                                n_estimators=100,
                                max_depth=4,
                                num_leaves=15,
                                learning_rate=0.05,
                                min_child_samples=20,
                                n_jobs=1,
                                random_state=random_state,
                                verbose=-1,
                            ),
                        ),
                    ]
                ),
            ),
        ]

        for name, pipe in classifiers_spec:
            pipe.fit(x_train, y_train_cls)
            prob_tr = pipe.predict_proba(x_train)[:, 1]
            prob_te = pipe.predict_proba(x_test)[:, 1]
            pred_te = (prob_te >= 0.5).astype(int)
            cls_results.append(
                ClassificationModelResult(
                    model_name=name,
                    horizon=lbl,
                    n_train=int(y_train_cls.size),
                    n_test=int(y_test_cls.size),
                    positive_rate_test=float(np.mean(y_test_cls)),
                    auc_train=_safe_auc(y_train_cls, prob_tr),
                    auc_oos=_safe_auc(y_test_cls, prob_te),
                    balanced_acc_oos=float(balanced_accuracy_score(y_test_cls, pred_te)),
                    log_loss_oos=float(log_loss(y_test_cls, np.clip(prob_te, 1e-6, 1.0 - 1e-6))),
                    dummy_log_loss_oos=dummy_ll,
                    top_features=_extract_feature_importance(pipe, usable_features),
                )
            )

    return ModelLadderOutput(
        horizon_ms=target_horizon_ms,
        horizon=lbl,
        regressors=tuple(reg_results),
        classifiers=tuple(cls_results),
    )
