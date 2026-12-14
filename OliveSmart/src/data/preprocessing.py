"""
OliveSmart — Preprocessing Module
====================================
Transforms raw feature matrices into model-ready arrays.

Key responsibilities:
  1. Feature selection — identify safe predictors (no data leakage)
  2. Missing value imputation
  3. Categorical encoding
  4. Scaling / standardization (model-dependent)
  5. Build sklearn Pipelines fitted ONLY on training data

Data leakage prevention rules (enforced):
  - All transformers (scalers, imputers) are fit ONLY on X_train
  - X_val and X_test are only transformed, never used to fit
  - Production_tonnes is flagged as a potential leakage variable for FAOSTAT
    (since Yield = Production / Area, it is not an independent predictor)
  - Lag features are computed before the split, using only past values

Usage:
    from src.data.preprocessing import Preprocessor

    prep = Preprocessor()

    # For Ridge or MLP (needs scaling):
    pipeline = prep.build_pipeline(model_type="Ridge", X_train=X_train)
    X_tr, X_v, X_te = prep.fit_transform_split(pipeline, X_train, X_val, X_test)

    # For RF or XGBoost (no scaling needed):
    pipeline = prep.build_pipeline(model_type="RandomForest", X_train=X_train)
    X_tr, X_v, X_te = prep.fit_transform_split(pipeline, X_train, X_val, X_test)
"""

import json
import logging
import warnings
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OrdinalEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin

import sys
PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.logger import get_logger

logger = get_logger("olivesmart")
warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# Custom transformer: Lag Feature Generator
# ============================================================

class LagFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Generates lag features for time-series data.

    For a time-ordered DataFrame, creates columns like:
        feature_lag1, feature_lag2, ...

    Important: lags are computed on the FULL sorted dataset BEFORE
    the train/val/test split, so they are always based on past values only.
    This transformer is used to annotate the DataFrame — it does not
    'fit' on training data since it's a deterministic operation.

    Parameters
    ----------
    columns : list of str
        Columns to lag.
    n_lags : int
        Number of lag periods to generate (default 1).
    """

    def __init__(self, columns: List[str], n_lags: int = 1):
        self.columns = columns
        self.n_lags  = n_lags

    def fit(self, X, y=None):
        return self   # Stateless

    def transform(self, X, y=None):
        X = X.copy()
        for col in self.columns:
            if col not in X.columns:
                continue
            for lag in range(1, self.n_lags + 1):
                X[f"{col}_lag{lag}"] = X[col].shift(lag)
        return X


# ============================================================
# FAOSTAT-specific leakage detector
# ============================================================

# Columns that are mathematically derived from the target in FAOSTAT
# Yield_hg_ha = Production_tonnes * 10000 / Area_harvested_ha
# Using Production_tonnes as a predictor of Yield_hg_ha is circular.
# Total_Production_kg is the same leakage in kg units.
# Farmer_ID is a row identifier with no predictive meaning.
FAOSTAT_LEAKAGE_COLS = {"Production_tonnes", "Total_Production_kg", "Farmer_ID"}

# ID / metadata columns that must never be used as features
FAOSTAT_ID_COLS = {"Farmer_ID", "Provincia", "Municipio"}

# Columns that are safe predictors for FAOSTAT (legacy whitelist — now unused;
# the code below auto-detects all numeric non-leakage columns instead)
FAOSTAT_SAFE_FEATURES = {"Area_harvested_ha", "Year"}


# ============================================================
# Preprocessor — main class
# ============================================================

class Preprocessor:
    """
    Builds model-specific preprocessing pipelines and applies them
    following the strict no-leakage protocol.

    Models that need scaling : Ridge, MLP  → StandardScaler
    Models that don't        : RandomForest, XGBoost, Baseline → passthrough

    Parameters
    ----------
    dataset_key : str, optional
        Enables dataset-specific logic (e.g., FAOSTAT leakage checks).
    """

    # Models requiring feature standardization
    SCALING_MODELS = {"Ridge", "MLP"}

    # Imputation strategy for missing numeric values
    IMPUTE_STRATEGY = "median"

    def __init__(self, dataset_key: Optional[str] = None):
        self.dataset_key = dataset_key
        self._fitted_pipelines: Dict[str, Pipeline] = {}
        self.last_prep_meta: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Feature preparation (before split)
    # ------------------------------------------------------------------

    def prepare_faostat(
        self,
        df: pd.DataFrame,
        add_lags: bool = True,
        n_lags: int = 1,
    ) -> pd.DataFrame:
        """
        Prepare the FAOSTAT DataFrame for modeling.

        Steps:
          1. Detect and warn about collinear columns (Production_tonnes)
          2. Keep only safe predictors + target
          3. Optionally add lag features (previous year's yield)
          4. Drop rows with NaN introduced by lags

        Parameters
        ----------
        df : pd.DataFrame
            Loaded FAOSTAT wide DataFrame.
        add_lags : bool
            Whether to add lagged target as a feature (Yield_lag1).
        n_lags : int
            Number of lag periods.

        Returns
        -------
        pd.DataFrame
            Prepared DataFrame, sorted by Year, with lag features if requested.

        Scientific note:
            Yield_lag1 (previous year's yield) is a valid predictor because
            it was known at the time of prediction.
            Production_tonnes is EXCLUDED because it is derived from Yield.
        """
        logger.info("Preparation des features FAOSTAT...")

        # Check for leakage columns
        leakage_found = FAOSTAT_LEAKAGE_COLS.intersection(set(df.columns))
        if leakage_found:
            logger.warning(
                f"[LEAKAGE WARNING] Colonnes a risque detectees : {leakage_found}. "
                "Ces colonnes sont mathematiquement derivees de la cible "
                "(Production = Yield * Area / 10000). Elles seront exclues."
            )

        # Sort chronologically
        df = df.sort_values("Year").reset_index(drop=True)

        # Select safe columns — use ALL numeric columns except leakage, ID and target
        target_col = "Yield_hg_ha"

        missing_target = [c for c in [target_col] if c not in df.columns]
        if missing_target:
            raise ValueError(
                f"Target column '{target_col}' not found. "
                f"Available: {list(df.columns)}"
            )

        # Build exclusion set: leakage + pure identifiers
        exclude_cols = FAOSTAT_LEAKAGE_COLS | FAOSTAT_ID_COLS | {target_col}

        # Keep all numeric columns that are not excluded
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        safe_cols = [c for c in num_cols if c not in exclude_cols]

        keep_cols = safe_cols + [target_col]
        df_prep = df[keep_cols].copy()
        logger.info(f"  Features retenues ({len(safe_cols)}) : {safe_cols}")
        logger.info(f"  Cible             : {target_col}")
        logger.info(f"  Exclues (leakage/ID) : {sorted(exclude_cols.intersection(set(df.columns)))}")

        # Add lag features BEFORE split (uses full time series)
        if add_lags:
            lagger = LagFeatureTransformer(columns=[target_col], n_lags=n_lags)
            df_prep = lagger.transform(df_prep)
            lag_cols = [f"{target_col}_lag{i}" for i in range(1, n_lags + 1)]
            logger.info(f"  Features retardees ajoutees : {lag_cols}")

            # Drop rows with NaN from lags (the first n_lags rows)
            before = len(df_prep)
            df_prep = df_prep.dropna().reset_index(drop=True)
            after  = len(df_prep)
            if before > after:
                logger.info(f"  Lignes supprimees (lags NaN) : {before - after}")

        logger.info(f"  Dataset pret : {df_prep.shape[0]} lignes x {df_prep.shape[1]} colonnes")
        return df_prep

    def prepare_generic(
        self,
        df: pd.DataFrame,
        target_col: str,
        exclude_cols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Generic feature preparation for non-FAOSTAT datasets.

        Parameters
        ----------
        df : pd.DataFrame
        target_col : str
        exclude_cols : list, optional
            Additional columns to exclude.

        Returns
        -------
        pd.DataFrame
        """
        always_exclude = {
            "Area", "Item", "Unit", "Unit_Yield", "Unit_Area", "Unit_Production",
            "Source", "Flag", "YearMonth", "Date",
        }
        if exclude_cols:
            always_exclude.update(exclude_cols)

        keep = [
            c for c in df.columns
            if c not in always_exclude or c == target_col
        ]
        return df[keep].copy()

    def prepare_faostat_corrected(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Corrected independent preparation for the Spanish farm-level dataset:
          - Lag computed strictly per Farmer_ID (sorted by Farmer_ID, Year)
          - Excludes Total_Production_kg, Farmer_ID, Provincia, Municipio,
            AND post-harvest Oil_Yield_Pct
          - Drops initial lag NaN year (2017 -> 1,105 rows for 2018-2022)
        """
        logger.info("Preparation corrigee FAOSTAT_CORRECTED...")
        target_col = "Yield_hg_ha"
        for req in ("Farmer_ID", "Year", target_col):
            if req not in df.columns:
                raise ValueError(f"Colonne requise absente : '{req}'")

        work = df.sort_values(["Farmer_ID", "Year"]).reset_index(drop=True).copy()
        work["Yield_hg_ha_lag1"] = work.groupby("Farmer_ID")[target_col].shift(1)

        exclude_cols = (
            FAOSTAT_LEAKAGE_COLS
            | FAOSTAT_ID_COLS
            | {"Oil_Yield_Pct", target_col}
        )
        num_cols = work.select_dtypes(include=np.number).columns.tolist()
        safe_cols = [c for c in num_cols if c not in exclude_cols]
        df_prep = work[safe_cols + [target_col]].dropna().reset_index(drop=True)
        df_prep = df_prep.sort_values("Year").reset_index(drop=True)
        logger.info(
            f"  FAOSTAT_CORRECTED pret : {df_prep.shape[0]} lignes x {df_prep.shape[1]} colonnes "
            f"(Oil_Yield_Pct exclu ; lag1 par Farmer_ID)"
        )
        return df_prep

    HORIZON_MONTHS: Dict[str, List[int]] = {
        "H-6": [11, 12, 1, 2, 3, 4],              # Jusqu'a fin avril
        "H-3": [11, 12, 1, 2, 3, 4, 5, 6, 7],     # Jusqu'a fin juillet (principal)
        "H-1": [11, 12, 1, 2, 3, 4, 5, 6, 7, 8],  # Jusqu'a fin aout (sept/oct exclus)
    }

    def prepare_ten_countries(
        self,
        df: pd.DataFrame,
        include_ndvi: bool = False,
        min_year: Optional[int] = None,
        horizon: Optional[str] = "H-3",
    ) -> pd.DataFrame:
        """
        Aggregate monthly panel observations (pays x recolte x mois) into
        independent country-campaign rows (pays x annee_fao) respecting a
        strict pre-harvest forecast horizon.

        Horizons:
          - H-6: months 11,12,1,2,3,4 (cutoff end of April)
          - H-3: months 11,12,1,2,3,4,5,6,7 (cutoff end of July)
          - H-1: months 11,12,1,2,3,4,5,6,7,8 (cutoff end of August)
        Excludes Sep/Oct and unverifiable annual counters (jours_froids, jours_30, jours_35)
        when a pre-harvest horizon is active.
        """
        if horizon is not None and horizon not in self.HORIZON_MONTHS:
            raise ValueError(
                f"Horizon inconnu '{horizon}'. Valides : {list(self.HORIZON_MONTHS.keys())}"
            )
        logger.info(
            f"Preparation des features {self.dataset_key or 'TEN_COUNTRIES'} "
            f"(horizon={horizon}, include_ndvi={include_ndvi}, min_year={min_year})..."
        )
        required = {
            "pays", "recolte", "annee", "mois", "T2M", "T2M_MAX", "T2M_MIN",
            "pluie_mm", "RH2M", "rayonnement", "jours_froids", "jours_30",
            "jours_35", "NDVI", "rendement", "y1", "y2", "annee_fao",
        }
        missing_cols = sorted(required - set(df.columns))
        if missing_cols:
            raise ValueError(f"Colonnes manquantes dans dataset_10pays : {missing_cols}")

        work = df.copy()
        if min_year is not None:
            work = work[work["annee_fao"] >= int(min_year)].copy()

        # Verify campaign structure BEFORE horizon filtering (12 months and constants)
        grp_check = work.groupby(["pays", "recolte"])
        counts = grp_check.size()
        if (counts != 12).any():
            bad = counts[counts != 12].to_dict()
            raise ValueError(f"Campagnes avec nombre de mois != 12 : {bad}")

        for const_col in [
            "rendement", "y1", "y2", "annee_fao",
            "jours_froids", "jours_30", "jours_35",
        ]:
            max_u = grp_check[const_col].nunique(dropna=False).max()
            if max_u > 1:
                raise ValueError(
                    f"La colonne '{const_col}' n'est pas constante dans chaque "
                    f"campagne (max unique={max_u})."
                )

        # Restrict monthly rows strictly to months <= pre-harvest cutoff
        allowed_months = self.HORIZON_MONTHS[horizon] if horizon else list(range(1, 13))
        work = work[work["mois"].isin(allowed_months)].copy()

        if include_ndvi and work["NDVI"].isna().any():
            n_na = int(work["NDVI"].isna().sum())
            min_valid = int(work.groupby(["pays", "recolte"])["NDVI"].count().min())
            if min_valid < 3:
                raise ValueError(
                    f"NDVI trop incomplet ({n_na} cellules, min_valid={min_valid}) "
                    f"sur l'horizon {horizon} (min_year={min_year}). Aucune imputation."
                )
            logger.warning(
                f"  NDVI partiel sur {n_na} mois (min {min_valid} mois valides/campagne, "
                "ex. Maroc 2001 nov-janv avant debut serie 2000-02) — agregats sur mois observes sans imputation."
            )

        rows = []
        for (pays, annee_fao), g in work.groupby(["pays", "annee_fao"], sort=True):
            g = g.sort_values(["annee", "mois"])
            nov_feb = g[g["mois"].isin([11, 12, 1, 2])]

            row = {
                "pays":             str(pays),
                "annee_fao":        int(annee_fao),
                # Campaign-so-far meteorological summaries (strictly <= horizon)
                "T2M_mean":         float(g["T2M"].mean()),
                "T2M_MAX_mean":     float(g["T2M_MAX"].mean()),
                "T2M_MAX_max":      float(g["T2M_MAX"].max()),
                "T2M_MIN_mean":     float(g["T2M_MIN"].mean()),
                "T2M_MIN_min":      float(g["T2M_MIN"].min()),
                "pluie_totale_mm":  float(g["pluie_mm"].sum()),
                "RH2M_mean":        float(g["RH2M"].mean()),
                "rayonnement_mean": float(g["rayonnement"].mean()),
                # Calendar winter sub-period (available at all 3 horizons)
                "T2M_nov_feb":      float(nov_feb["T2M"].mean()),
                "pluie_nov_feb":    float(nov_feb["pluie_mm"].sum()),
            }

            if horizon == "H-6":
                mar_apr = g[g["mois"].isin([3, 4])]
                row["T2M_mar_apr"] = float(mar_apr["T2M"].mean())
                row["pluie_mar_apr"] = float(mar_apr["pluie_mm"].sum())
            elif horizon == "H-3":
                mar_may = g[g["mois"].isin([3, 4, 5])]
                jun_jul = g[g["mois"].isin([6, 7])]
                row["T2M_mar_may"] = float(mar_may["T2M"].mean())
                row["pluie_mar_may"] = float(mar_may["pluie_mm"].sum())
                row["T2M_jun_jul"] = float(jun_jul["T2M"].mean())
                row["T2M_MAX_jun_jul"] = float(jun_jul["T2M_MAX"].max())
                row["pluie_jun_jul"] = float(jun_jul["pluie_mm"].sum())
            elif horizon == "H-1":
                mar_may = g[g["mois"].isin([3, 4, 5])]
                jun_aug = g[g["mois"].isin([6, 7, 8])]
                row["T2M_mar_may"] = float(mar_may["T2M"].mean())
                row["pluie_mar_may"] = float(mar_may["pluie_mm"].sum())
                row["T2M_jun_aug"] = float(jun_aug["T2M"].mean())
                row["T2M_MAX_jun_aug"] = float(jun_aug["T2M_MAX"].max())
                row["pluie_jun_aug"] = float(jun_aug["pluie_mm"].sum())
            else:
                # Full 12-month legacy window (non pre-harvest)
                mar_may = g[g["mois"].isin([3, 4, 5])]
                jun_aug = g[g["mois"].isin([6, 7, 8])]
                sep_oct = g[g["mois"].isin([9, 10])]
                row["jours_froids"] = float(g["jours_froids"].iloc[0])
                row["jours_30"] = float(g["jours_30"].iloc[0])
                row["jours_35"] = float(g["jours_35"].iloc[0])
                row["T2M_mar_may"] = float(mar_may["T2M"].mean())
                row["pluie_mar_may"] = float(mar_may["pluie_mm"].sum())
                row["T2M_jun_aug"] = float(jun_aug["T2M"].mean())
                row["T2M_MAX_jun_aug"] = float(jun_aug["T2M_MAX"].max())
                row["pluie_jun_aug"] = float(jun_aug["pluie_mm"].sum())
                row["T2M_sep_oct"] = float(sep_oct["T2M"].mean())
                row["pluie_sep_oct"] = float(sep_oct["pluie_mm"].sum())

            if include_ndvi:
                row["NDVI_mean"] = float(g["NDVI"].mean())
                row["NDVI_max"] = float(g["NDVI"].max())
                if horizon == "H-6":
                    row["NDVI_mar_apr"] = float(g[g["mois"].isin([3, 4])]["NDVI"].mean())
                elif horizon == "H-3":
                    row["NDVI_mar_may"] = float(g[g["mois"].isin([3, 4, 5])]["NDVI"].mean())
                    row["NDVI_jun_jul"] = float(g[g["mois"].isin([6, 7])]["NDVI"].mean())
                else:
                    row["NDVI_mar_may"] = float(g[g["mois"].isin([3, 4, 5])]["NDVI"].mean())
                    row["NDVI_jun_aug"] = float(g[g["mois"].isin([6, 7, 8])]["NDVI"].mean())

            row["y1"] = float(g["y1"].iloc[0])
            row["y2"] = float(g["y2"].iloc[0])
            row["rendement"] = float(g["rendement"].iloc[0])
            rows.append(row)

        df_prep = pd.DataFrame(rows)
        # Verify per-country chronological lag alignment (never global shift!)
        df_prep = df_prep.sort_values(["pays", "annee_fao"]).reset_index(drop=True)
        for pays_name, pg in df_prep.groupby("pays"):
            pg = pg.sort_values("annee_fao")
            lag1_calc = pg["rendement"].shift(1).iloc[1:]
            lag2_calc = pg["rendement"].shift(2).iloc[2:]
            if not np.allclose(pg["y1"].iloc[1:], lag1_calc, atol=1e-4):
                raise ValueError(f"Incoherence y1 vs rendement(t-1) pour {pays_name}")
            if not np.allclose(pg["y2"].iloc[2:], lag2_calc, atol=1e-4):
                raise ValueError(f"Incoherence y2 vs rendement(t-2) pour {pays_name}")

        df_prep = df_prep.sort_values(["annee_fao", "pays"]).reset_index(drop=True)

        excluded = ["recolte", "annee", "mois"]
        if horizon is not None:
            excluded.extend(["jours_froids", "jours_30", "jours_35", "mois_9_sep", "mois_10_oct"])
            if horizon == "H-6":
                excluded.extend(["mois_5_may", "mois_6_jun", "mois_7_jul", "mois_8_aug"])
            elif horizon == "H-3":
                excluded.append("mois_8_aug")
        if not include_ndvi:
            excluded.append("NDVI")

        self.last_prep_meta = {
            "n_raw_rows": int(len(df)),
            "n_filtered_rows": int(len(work)),
            "n_campaigns": int(len(df_prep)),
            "horizon": horizon,
            "allowed_months": allowed_months,
            "include_ndvi": bool(include_ndvi),
            "min_year": min_year,
            "year_range": [int(df_prep["annee_fao"].min()), int(df_prep["annee_fao"].max())],
            "excluded_columns": excluded,
            "y1_y2_verified_per_country": True,
        }
        logger.info(
            f"  Agregation ({horizon or 'FULL'}) : {len(work)} lignes mensuelles -> "
            f"{len(df_prep)} campagnes pays-annee | features={df_prep.shape[1] - 1} | cible=rendement"
        )
        return df_prep

    # ------------------------------------------------------------------
    # Pipeline builders
    # ------------------------------------------------------------------

    def build_pipeline(
        self,
        model_type: str,
        X_train: pd.DataFrame,
    ) -> Pipeline:
        """
        Build a scikit-learn preprocessing Pipeline appropriate for the model.

        Ridge, MLP → StandardScaler (sensitive to feature magnitude)
        RF, XGBoost, Baseline → No scaling (tree-based, scale-invariant)

        All pipelines include median imputation for safety.

        Parameters
        ----------
        model_type : str
            One of "Ridge", "MLP", "RandomForest", "XGBoost", "Baseline".
        X_train : pd.DataFrame
            Training features (used to identify numeric/categorical columns).

        Returns
        -------
        sklearn.pipeline.Pipeline
            Unfitted pipeline (call fit_transform_split() to apply).
        """
        num_cols = X_train.select_dtypes(include=np.number).columns.tolist()
        cat_cols = X_train.select_dtypes(exclude=np.number).columns.tolist()

        needs_scaling = model_type in self.SCALING_MODELS

        # Numeric transformer
        if needs_scaling:
            num_transformer = Pipeline([
                ("imputer", SimpleImputer(strategy=self.IMPUTE_STRATEGY)),
                ("scaler",  StandardScaler()),
            ])
            logger.debug(f"  Pipeline {model_type}: Imputer + StandardScaler")
        else:
            num_transformer = Pipeline([
                ("imputer", SimpleImputer(strategy=self.IMPUTE_STRATEGY)),
                # No scaler — tree-based models are scale-invariant
            ])
            logger.debug(f"  Pipeline {model_type}: Imputer only (no scaling)")

        # Categorical transformer: OneHotEncoder for multi-country panel (avoids
        # imposing alphabetical ordinal order on linear/neural models); OrdinalEncoder otherwise
        if self.dataset_key and str(self.dataset_key).startswith("TEN_COUNTRIES"):
            cat_encoder = OneHotEncoder(
                handle_unknown="ignore", sparse_output=False
            )
        else:
            cat_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            )
        cat_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", cat_encoder),
        ])

        # Combine
        transformers = []
        if num_cols:
            transformers.append(("num", num_transformer, num_cols))
        if cat_cols:
            transformers.append(("cat", cat_transformer, cat_cols))

        col_transformer = ColumnTransformer(
            transformers=transformers,
            remainder="drop",   # Drop any remaining columns
        )

        pipeline = Pipeline([("preprocessor", col_transformer)])
        return pipeline

    # ------------------------------------------------------------------
    # Fit + Transform (no-leakage protocol)
    # ------------------------------------------------------------------

    def fit_transform_split(
        self,
        pipeline: Pipeline,
        X_train: pd.DataFrame,
        X_val:   pd.DataFrame,
        X_test:  pd.DataFrame,
        model_type: str = "unknown",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit the pipeline on X_train ONLY, then transform all three splits.

        This is the core anti-leakage operation:
          - pipeline.fit_transform(X_train) — learns statistics from train only
          - pipeline.transform(X_val)       — applies learned stats to val
          - pipeline.transform(X_test)      — applies learned stats to test

        Parameters
        ----------
        pipeline : Pipeline
            Unfitted sklearn pipeline from build_pipeline().
        X_train, X_val, X_test : pd.DataFrame
            Feature matrices from DataSplitter.
        model_type : str
            For logging.

        Returns
        -------
        Tuple of np.ndarray : (X_train_t, X_val_t, X_test_t)
        """
        logger.info(f"  Fitting pipeline '{model_type}' on X_train ({X_train.shape})...")

        # FIT on training data only
        X_train_t = pipeline.fit_transform(X_train)

        # TRANSFORM val and test (never fit on them)
        X_val_t  = pipeline.transform(X_val)
        X_test_t = pipeline.transform(X_test)

        logger.info(f"  Shapes apres transformation : "
                    f"train={X_train_t.shape}, val={X_val_t.shape}, test={X_test_t.shape}")

        # Store for later use (e.g., inverse transform for predictions)
        self._fitted_pipelines[model_type] = pipeline

        return X_train_t, X_val_t, X_test_t

    def get_feature_names(self, pipeline: Pipeline, X_train: pd.DataFrame) -> List[str]:
        """
        Retrieve output feature names from a fitted pipeline.

        Parameters
        ----------
        pipeline : Pipeline
        X_train : pd.DataFrame

        Returns
        -------
        list of str
        """
        try:
            col_tf = pipeline.named_steps["preprocessor"]
            return list(col_tf.get_feature_names_out())
        except Exception:
            # Fallback: return positional names
            n_out = pipeline.transform(X_train[:1]).shape[1]
            return [f"feature_{i}" for i in range(n_out)]

    def save_pipeline_info(
        self,
        pipeline: Pipeline,
        model_type: str,
        X_train: pd.DataFrame,
        out_dir: Optional[Path] = None,
    ):
        """
        Save pipeline metadata to JSON (not the pipeline object itself —
        that is saved by joblib in the model saver).

        Parameters
        ----------
        pipeline : Pipeline
        model_type : str
        X_train : pd.DataFrame
        out_dir : Path, optional
        """
        out_dir = out_dir or config.EXPERIMENTS_DIR / "pipelines"
        out_dir.mkdir(parents=True, exist_ok=True)

        needs_scaling = model_type in self.SCALING_MODELS
        if self.dataset_key == "FAOSTAT":
            leakage_note = "Production_tonnes excluded from FAOSTAT"
        elif self.dataset_key == "FAOSTAT_CORRECTED":
            leakage_note = "Total_Production_kg, Oil_Yield_Pct excluded; lag1 by Farmer_ID"
        elif self.dataset_key and str(self.dataset_key).startswith("TEN_COUNTRIES"):
            leakage_note = (
                "Monthly rows aggregated to pays x annee_fao strictly <= horizon; "
                "y1/y2 verified per-country lags; jours_froids/30/35 and Sep/Oct excluded"
            )
        else:
            leakage_note = "N/A"
        info = {
            "model_type":     model_type,
            "needs_scaling":  needs_scaling,
            "scaler":         "StandardScaler" if needs_scaling else "None",
            "imputer":        self.IMPUTE_STRATEGY,
            "input_features": list(X_train.columns),
            "n_input_features": int(X_train.shape[1]),
            "n_output_features": int(len(self.get_feature_names(pipeline, X_train)))
            if hasattr(pipeline.named_steps.get("preprocessor"), "transformers_")
            else int(X_train.shape[1]),
            "leakage_check":  leakage_note,
        }
        path = out_dir / f"{self.dataset_key or 'dataset'}_{model_type}_pipeline.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)
        logger.debug(f"Pipeline info saved: {path}")

    # ------------------------------------------------------------------
    # Leakage audit utility
    # ------------------------------------------------------------------

    def audit_leakage(
        self,
        df: pd.DataFrame,
        target_col: str,
        threshold: float = 0.99,
    ) -> List[str]:
        """
        Identify columns with suspiciously high correlation to the target.
        A correlation > threshold suggests potential data leakage.

        Parameters
        ----------
        df : pd.DataFrame
        target_col : str
        threshold : float
            Absolute correlation threshold (default 0.99).

        Returns
        -------
        list of str
            Column names with |correlation| > threshold.
        """
        num_df = df.select_dtypes(include=np.number)
        if target_col not in num_df.columns:
            return []

        correlations = num_df.corrwith(num_df[target_col]).abs()
        suspicious   = correlations[
            (correlations > threshold) & (correlations.index != target_col)
        ].index.tolist()

        if suspicious:
            logger.warning(
                f"[LEAKAGE AUDIT] Colonnes avec correlation |r| > {threshold} "
                f"avec '{target_col}' : {suspicious}. "
                "Verifiez s'il s'agit d'une fuite de donnees."
            )
        else:
            logger.info(
                f"[LEAKAGE AUDIT] Aucune correlation suspecte trouvee "
                f"(seuil={threshold})."
            )

        return suspicious
