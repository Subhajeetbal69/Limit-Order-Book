"""Empirical research, statistical testing, and baseline modeling."""

from lob_research.research.atlas import generate_atlas_report
from lob_research.research.models import (
    DEFAULT_FEATURE_COLS,
    ClassificationModelResult,
    ModelLadderOutput,
    RegressionModelResult,
    run_model_ladder,
)
from lob_research.research.runner import SymbolResearchReport, run_symbol_research
from lob_research.research.statistics import (
    DieboldMarianoResult,
    HACRegressionResult,
    diebold_mariano_test,
    hac_univariate_ols,
    oos_r2,
)
from lob_research.research.studies import (
    HorizonDecayPoint,
    HypothesisQuadrantResult,
    JumpTrajectoryPoint,
    MakerMarkoutRegime,
    MicropriceHorizonResult,
    RegimeEffectPoint,
    study_adverse_selection_markouts,
    study_buy_flow_ask_depletion,
    study_liquidity_depletion_before_jumps,
    study_market_order_informativeness,
    study_microprice_vs_midprice,
    study_obi_by_volatility_regime,
    study_ofi_signal_decay,
)
from lob_research.research.targets import (
    DEFAULT_HORIZONS_MS,
    add_forward_targets,
    horizon_label,
    purged_time_split,
)

__all__ = [
    "DEFAULT_FEATURE_COLS",
    "DEFAULT_HORIZONS_MS",
    "ClassificationModelResult",
    "DieboldMarianoResult",
    "HACRegressionResult",
    "HorizonDecayPoint",
    "HypothesisQuadrantResult",
    "JumpTrajectoryPoint",
    "MakerMarkoutRegime",
    "MicropriceHorizonResult",
    "ModelLadderOutput",
    "RegimeEffectPoint",
    "RegressionModelResult",
    "SymbolResearchReport",
    "add_forward_targets",
    "diebold_mariano_test",
    "generate_atlas_report",
    "hac_univariate_ols",
    "horizon_label",
    "oos_r2",
    "purged_time_split",
    "run_model_ladder",
    "run_symbol_research",
    "study_adverse_selection_markouts",
    "study_buy_flow_ask_depletion",
    "study_liquidity_depletion_before_jumps",
    "study_market_order_informativeness",
    "study_microprice_vs_midprice",
    "study_obi_by_volatility_regime",
    "study_ofi_signal_decay",
]
