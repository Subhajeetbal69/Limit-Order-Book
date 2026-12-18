"""Statistical inference helpers with HAC (Newey-West) autocorrelation adjustment."""

from dataclasses import dataclass

import numpy as np
import statsmodels.api as sm
from scipy import stats


@dataclass(frozen=True, slots=True)
class HACRegressionResult:
    """Summary of univariate OLS with Newey-West HAC standard errors."""

    n_obs: int
    slope: float
    intercept: float
    std_err_hac: float
    t_stat_hac: float
    p_value_hac: float
    r2_in_sample: float


@dataclass(frozen=True, slots=True)
class DieboldMarianoResult:
    """Comparison of two competing point forecasts via Diebold-Mariano test."""

    n_obs: int
    rmse_a: float
    rmse_b: float
    mae_a: float
    mae_b: float
    rmse_improvement_pct: float
    dm_stat: float
    p_value: float


def hac_univariate_ols(
    x: np.ndarray,
    y: np.ndarray,
    *,
    maxlags: int = 10,
) -> HACRegressionResult:
    """Fit y ~ intercept + slope * x with Newey-West HAC covariance."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    n = int(xv.size)
    if n < 10 or np.std(xv) == 0.0:
        return HACRegressionResult(
            n_obs=n,
            slope=0.0,
            intercept=float(np.mean(yv)) if n > 0 else 0.0,
            std_err_hac=float("nan"),
            t_stat_hac=0.0,
            p_value_hac=1.0,
            r2_in_sample=0.0,
        )

    lags = max(1, min(maxlags, n // 4))
    design = sm.add_constant(xv, has_constant="add")
    fit = sm.OLS(yv, design).fit(cov_type="HAC", cov_kwds={"maxlags": lags})

    return HACRegressionResult(
        n_obs=n,
        intercept=float(fit.params[0]),
        slope=float(fit.params[1]),
        std_err_hac=float(fit.bse[1]),
        t_stat_hac=float(fit.tvalues[1]),
        p_value_hac=float(fit.pvalues[1]),
        r2_in_sample=float(fit.rsquared),
    )


def diebold_mariano_test(
    actual: np.ndarray,
    forecast_a: np.ndarray,
    forecast_b: np.ndarray,
    *,
    maxlags: int = 10,
) -> DieboldMarianoResult:
    """Test H0: forecast_a and forecast_b have equal squared-error accuracy.

    Positive `dm_stat` indicates `forecast_b` has lower squared error than `forecast_a`
    (i.e. d_t = e_a^2 - e_b^2 > 0, so B outperforms A).
    """
    mask = np.isfinite(actual) & np.isfinite(forecast_a) & np.isfinite(forecast_b)
    y = actual[mask]
    fa = forecast_a[mask]
    fb = forecast_b[mask]
    n = int(y.size)

    if n < 10:
        return DieboldMarianoResult(
            n_obs=n,
            rmse_a=float("nan"),
            rmse_b=float("nan"),
            mae_a=float("nan"),
            mae_b=float("nan"),
            rmse_improvement_pct=0.0,
            dm_stat=0.0,
            p_value=1.0,
        )

    ea = fa - y
    eb = fb - y
    rmse_a = float(np.sqrt(np.mean(ea**2)))
    rmse_b = float(np.sqrt(np.mean(eb**2)))
    mae_a = float(np.mean(np.abs(ea)))
    mae_b = float(np.mean(np.abs(eb)))
    improvement = ((rmse_a - rmse_b) / rmse_a * 100.0) if rmse_a > 0 else 0.0

    diff = ea**2 - eb**2
    if np.std(diff) == 0.0:
        return DieboldMarianoResult(
            n_obs=n,
            rmse_a=rmse_a,
            rmse_b=rmse_b,
            mae_a=mae_a,
            mae_b=mae_b,
            rmse_improvement_pct=improvement,
            dm_stat=0.0,
            p_value=1.0,
        )

    lags = max(1, min(maxlags, n // 4))
    ones = np.ones((n, 1), dtype=float)
    fit = sm.OLS(diff, ones).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    dm_stat = float(fit.tvalues[0])
    p_value = float(2.0 * (1.0 - stats.t.cdf(abs(dm_stat), df=max(1, n - 1))))

    return DieboldMarianoResult(
        n_obs=n,
        rmse_a=rmse_a,
        rmse_b=rmse_b,
        mae_a=mae_a,
        mae_b=mae_b,
        rmse_improvement_pct=improvement,
        dm_stat=dm_stat,
        p_value=p_value,
    )


def oos_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute out-of-sample R^2 relative to zero-return benchmark or train mean."""
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if yt.size < 2:
        return float("nan")
    denom = float(np.sum((yt - np.mean(yt)) ** 2))
    if denom <= 0.0:
        return 0.0
    sse = float(np.sum((yt - yp) ** 2))
    return 1.0 - sse / denom
