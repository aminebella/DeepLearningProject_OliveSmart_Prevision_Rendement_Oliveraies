"""Classical regression models and hyperparameter search for phase 4."""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge

import config
from src.models.base_model import BaseModel


CLASSICAL_MODELS = {"Baseline", "Ridge", "RandomForest", "XGBoost"}
NAMED_BASELINES = (
    "Baseline_GlobalMean",
    "Baseline_CountryMean",
    "Baseline_Persistence_y1",
    "Baseline_Persistence_y2",
)


class DeterministicBaseline(BaseModel):
    """
    Leakage-free deterministic baselines for agricultural panel evaluation:
      - Baseline_GlobalMean: global mean of y_train
      - Baseline_CountryMean: per-country mean of y_train (fallback: global mean)
      - Baseline_Persistence_y1: historical previous-campaign yield (y1 or Yield_hg_ha_lag1)
      - Baseline_Persistence_y2: historical t-2 yield (y2)
    """

    def __init__(
        self,
        dataset_key: str,
        baseline_name: str,
        random_seed: Optional[int] = None,
    ):
        if baseline_name not in NAMED_BASELINES:
            raise ValueError(f"Unsupported named baseline '{baseline_name}'.")
        super().__init__(dataset_key=dataset_key, random_seed=random_seed)
        self.baseline_name = baseline_name
        self._global_mean: float = 0.0
        self._country_means: Dict[str, float] = {}
        self._lag_col: Optional[str] = None
        self.best_cv_mae: Optional[float] = None

    @property
    def name(self) -> str:
        return self.baseline_name

    def optimize(
        self,
        X_train: Any,
        y_train: Any,
        tscv: Any = None,
        n_trials: Optional[int] = None,
    ) -> Dict[str, Any]:
        self._best_params = {}
        return {}

    def fit(self, X_train: Any, y_train: Any) -> None:
        y_arr = np.asarray(y_train, dtype=float)
        self._global_mean = float(np.mean(y_arr))
        if self.baseline_name == "Baseline_CountryMean":
            if not isinstance(X_train, pd.DataFrame) or "pays" not in X_train.columns:
                raise ValueError("Baseline_CountryMean requires a 'pays' column in X_train.")
            tmp = pd.DataFrame({"pays": X_train["pays"].astype(str).values, "y": y_arr})
            self._country_means = tmp.groupby("pays")["y"].mean().to_dict()
            self._best_params = {"n_countries": len(self._country_means)}
        elif self.baseline_name == "Baseline_Persistence_y1":
            if isinstance(X_train, pd.DataFrame):
                if "y1" in X_train.columns:
                    self._lag_col = "y1"
                elif "Yield_hg_ha_lag1" in X_train.columns:
                    self._lag_col = "Yield_hg_ha_lag1"
            if not self._lag_col:
                raise ValueError("Baseline_Persistence_y1 requires 'y1' or 'Yield_hg_ha_lag1'.")
            self._best_params = {"lag_col": self._lag_col}
        elif self.baseline_name == "Baseline_Persistence_y2":
            if not isinstance(X_train, pd.DataFrame) or "y2" not in X_train.columns:
                raise ValueError("Baseline_Persistence_y2 requires 'y2'.")
            self._lag_col = "y2"
            self._best_params = {"lag_col": "y2"}

    def predict(self, X: Any) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError(f"Model {self.name} must be fitted before predict().")
        n = len(X)
        if self.baseline_name == "Baseline_GlobalMean":
            return np.full(n, self._global_mean, dtype=float)
        if self.baseline_name == "Baseline_CountryMean":
            return (
                X["pays"]
                .astype(str)
                .map(self._country_means)
                .fillna(self._global_mean)
                .to_numpy(dtype=float)
            )
        return X[self._lag_col].to_numpy(dtype=float)


class ClassicalRegressor(BaseModel):
    """Train and evaluate a scikit-learn regression pipeline."""

    def __init__(
        self,
        dataset_key: str,
        model_name: str,
        estimator: Pipeline,
        param_distributions: Optional[Dict[str, list]] = None,
        random_seed: Optional[int] = None,
    ):
        super().__init__(dataset_key=dataset_key, random_seed=random_seed)
        self.model_name = model_name
        self.estimator = estimator
        self.param_distributions = param_distributions or {}
        self.best_cv_mae: Optional[float] = None

    @property
    def name(self) -> str:
        return self.model_name

    def fit(self, X_train: Any, y_train: Any) -> None:
        self.estimator.fit(X_train, y_train)

    def predict(self, X: Any) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError(f"Model {self.name} must be fitted before predict().")
        return np.asarray(self.estimator.predict(X))

    def optimize(
        self,
        X_train: Any,
        y_train: Any,
        tscv: Any,
        n_trials: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Select hyperparameters using training-only chronological CV."""
        if not self.param_distributions:
            self._best_params = {}
            return {}
        if tscv is None:
            raise ValueError(f"{self.name} requires a cross-validation splitter.")

        candidate_count = len(ParameterGrid(self.param_distributions))
        configured_trials = (
            n_trials
            if n_trials is not None
            else config.OPTIMIZATION["randomized_n_iter"]
        )
        if configured_trials < 1:
            raise ValueError("n_trials must be at least 1.")

        search = RandomizedSearchCV(
            estimator=self.estimator,
            param_distributions=self.param_distributions,
            n_iter=min(configured_trials, candidate_count),
            scoring="neg_mean_absolute_error",
            cv=tscv,
            random_state=self.random_seed,
            n_jobs=config.OPTIMIZATION["n_jobs"],
            refit=False,
            error_score="raise",
        )
        with parallel_backend("threading"):
            search.fit(X_train, y_train)

        self._best_params = dict(search.best_params_)
        self.best_cv_mae = float(-search.best_score_)
        self.estimator.set_params(**self._best_params)
        return self._best_params.copy()


def build_classical_model(
    model_name: str,
    dataset_key: str,
    preprocessing_pipeline: Optional[Pipeline] = None,
    random_seed: Optional[int] = None,
) -> ClassicalRegressor:
    """Create one supported phase-4 model with its preprocessing pipeline."""
    seed = (
        random_seed
        if random_seed is not None
        else config.OPTIMIZATION["random_seed"]
    )

    if model_name not in CLASSICAL_MODELS:
        raise ValueError(
            f"Unsupported phase-4 model '{model_name}'. "
            f"Choose from {sorted(CLASSICAL_MODELS)}."
        )

    if model_name == "Baseline":
        estimator = Pipeline([("model", DummyRegressor(strategy="mean"))])
        return ClassicalRegressor(dataset_key, model_name, estimator, random_seed=seed)

    if preprocessing_pipeline is None:
        raise ValueError(f"{model_name} requires a preprocessing pipeline.")

    if model_name == "Ridge":
        model = Ridge()
        param_distributions = {
            "model__alpha": np.logspace(-4, 4, 30).tolist(),
            "model__fit_intercept": [True, False],
        }
    elif model_name == "RandomForest":
        model = RandomForestRegressor(random_state=seed, n_jobs=1)
        param_distributions = {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [3, 5, 7, 10],
            "model__min_samples_split": [4, 6, 10],
            "model__min_samples_leaf": [2, 4, 6, 8],
            "model__max_features": ["sqrt", 0.5, 0.8],
        }
    elif model_name == "XGBoost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError(
                "XGBoost is required for the XGBoost model. "
                "Install it with `python -m pip install xgboost`."
            ) from exc

        model = XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=seed,
            n_jobs=1,
        )
        param_distributions = {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [2, 3],
            "model__min_child_weight": [3, 5, 10],
            "model__learning_rate": [0.01, 0.03, 0.05],
            "model__subsample": [0.7, 0.85],
            "model__colsample_bytree": [0.7, 0.85],
            "model__reg_alpha": [0.1, 1.0, 5.0],
            "model__reg_lambda": [2, 5, 10, 20],
        }
    estimator = Pipeline([
        ("preprocessing", preprocessing_pipeline),
        ("model", model),
    ])
    return ClassicalRegressor(
        dataset_key=dataset_key,
        model_name=model_name,
        estimator=estimator,
        param_distributions=param_distributions,
        random_seed=seed,
    )
