"""
Non-regression and scientific validation tests for TEN_COUNTRIES*, pre-harvest horizons,
4 baselines, and FAOSTAT / FAOSTAT_CORRECTED isolation.
"""

import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from main import run_pipeline
from src.data.data_explorer import DataExplorer
from src.data.data_loader import DataLoader
from src.data.data_splitter import DataSplitter, TemporalBlockSplit
from src.data.preprocessing import Preprocessor
from src.models.base_model import compute_metrics
from src.models.classical_models import DeterministicBaseline


@pytest.fixture(scope="module")
def loader():
    return DataLoader()


@pytest.fixture(scope="module")
def ten_bundle(loader):
    return loader.load("TEN_COUNTRIES")


@pytest.fixture(scope="module")
def ten_ndvi_bundle(loader):
    return loader.load("TEN_COUNTRIES_NDVI")


def test_faostat_remains_intact(loader):
    bundle = loader.load("FAOSTAT")
    assert bundle.df.shape == (1326, 25)
    prep = Preprocessor(dataset_key="FAOSTAT")
    df_prep = prep.prepare_faostat(bundle.df, add_lags=True, n_lags=1)
    assert df_prep.shape == (1325, 22)
    assert "Yield_hg_ha" in df_prep.columns
    assert "Total_Production_kg" not in df_prep.columns


def test_faostat_corrected_lags_exclusions_and_split(loader):
    bundle = loader.load("FAOSTAT_CORRECTED")
    prep = Preprocessor(dataset_key="FAOSTAT_CORRECTED")
    df_prep = prep.prepare_faostat_corrected(bundle.df)
    assert len(df_prep) == 1105  # 221 farmers x 5 years (2018-2022)
    assert "Oil_Yield_Pct" not in df_prep.columns
    assert "Total_Production_kg" not in df_prep.columns
    assert "Farmer_ID" not in df_prep.columns
    assert "Yield_hg_ha_lag1" in df_prep.columns

    # Verify lag1 equals previous year of SAME Farmer_ID on raw df
    raw_sorted = bundle.df.sort_values(["Farmer_ID", "Year"])
    expected_lag = raw_sorted.groupby("Farmer_ID")["Yield_hg_ha"].shift(1).dropna().sum()
    assert df_prep["Yield_hg_ha_lag1"].sum() == pytest.approx(expected_lag)

    splitter = DataSplitter()
    split = splitter.split(
        df=df_prep,
        target_col="Yield_hg_ha",
        date_col="Year",
        strategy="chronological_explicit_years",
        dataset_key="FAOSTAT_CORRECTED",
        explicit_split_years=config.DATASETS["FAOSTAT_CORRECTED"]["explicit_split_years"],
    )
    assert set(split.X_train["Year"].unique()) == {2018, 2019, 2020}
    assert set(split.X_val["Year"].unique()) == {2021}
    assert set(split.X_test["Year"].unique()) == {2022}
    assert (len(split.X_train), len(split.X_val), len(split.X_test)) == (663, 221, 221)


def test_ten_countries_loader_and_eda(ten_bundle, ten_ndvi_bundle):
    assert ten_bundle.df.shape == (3960, 18)
    assert ten_bundle.meta["n_countries"] == 10
    assert ten_bundle.meta["n_campaigns"] == 330

    explorer = DataExplorer()
    rep_full = explorer.explore(ten_bundle, save=False)
    pa_full = rep_full.summary["panel_audit"]
    assert pa_full["n_campaigns_after_filter"] == 330
    assert pa_full["y1_exact_country_lag1"] is True
    assert pa_full["y2_exact_country_lag2"] is True
    assert pa_full["ndvi_missing_total_raw"] == 1242

    rep_ndvi = explorer.explore(ten_ndvi_bundle, save=False)
    pa_ndvi = rep_ndvi.summary["panel_audit"]
    assert pa_ndvi["n_campaigns_after_filter"] == 220
    assert pa_ndvi["ndvi_missing_after_filter"] == 3


@pytest.mark.parametrize("horizon,expected_months", [
    ("H-6", [11, 12, 1, 2, 3, 4]),
    ("H-3", [11, 12, 1, 2, 3, 4, 5, 6, 7]),
    ("H-1", [11, 12, 1, 2, 3, 4, 5, 6, 7, 8]),
])
def test_preharvest_horizons_exclude_future_months_and_opaque_counters(
    ten_bundle, horizon, expected_months
):
    prep = Preprocessor(dataset_key="TEN_COUNTRIES")
    df_h = prep.prepare_ten_countries(
        ten_bundle.df, include_ndvi=False, min_year=None, horizon=horizon
    )
    assert len(df_h) == 330
    for forbidden in ("jours_froids", "jours_30", "jours_35", "T2M_sep_oct", "pluie_sep_oct"):
        assert forbidden not in df_h.columns

    # Verify Algeria 1990 T2M_mean and pluie_totale_mm match ONLY allowed months
    alg_raw = ten_bundle.df[
        (ten_bundle.df["pays"] == "Algeria")
        & (ten_bundle.df["annee_fao"] == 1990)
        & (ten_bundle.df["mois"].isin(expected_months))
    ]
    alg_row = df_h[(df_h["pays"] == "Algeria") & (df_h["annee_fao"] == 1990)].iloc[0]
    assert alg_row["T2M_mean"] == pytest.approx(alg_raw["T2M"].mean())
    assert alg_row["pluie_totale_mm"] == pytest.approx(alg_raw["pluie_mm"].sum())


def test_paired_2001_no_ndvi_vs_ndvi_exact_same_splits(ten_bundle):
    prep_no = Preprocessor("TEN_COUNTRIES_2001_NO_NDVI")
    prep_yes = Preprocessor("TEN_COUNTRIES_NDVI")
    df_no = prep_no.prepare_ten_countries(
        ten_bundle.df, include_ndvi=False, min_year=2001, horizon="H-3"
    )
    df_yes = prep_yes.prepare_ten_countries(
        ten_bundle.df, include_ndvi=True, min_year=2001, horizon="H-3"
    )
    assert len(df_no) == len(df_yes) == 220

    sp_no = DataSplitter().split(
        df_no, target_col="rendement", date_col="annee_fao",
        strategy="chronological_grouped", dataset_key="NO_NDVI"
    )
    sp_yes = DataSplitter().split(
        df_yes, target_col="rendement", date_col="annee_fao",
        strategy="chronological_grouped", dataset_key="WITH_NDVI"
    )
    assert list(sp_no.y_train) == list(sp_yes.y_train)
    assert list(sp_no.y_val) == list(sp_yes.y_val)
    assert list(sp_no.y_test) == list(sp_yes.y_test)
    assert set(sp_yes.X_train["annee_fao"].unique()) == set(range(2001, 2016))
    assert set(sp_yes.X_val["annee_fao"].unique()) == {2016, 2017, 2018}
    assert set(sp_yes.X_test["annee_fao"].unique()) == {2019, 2020, 2021, 2022}
    assert not any(c.startswith("NDVI") for c in sp_no.X_train.columns)
    assert {"NDVI_mean", "NDVI_max", "NDVI_mar_may", "NDVI_jun_jul"}.issubset(
        sp_yes.X_train.columns
    )


def test_four_baselines_no_leakage(ten_bundle):
    prep = Preprocessor("TEN_COUNTRIES")
    df_p = prep.prepare_ten_countries(ten_bundle.df, include_ndvi=False, horizon="H-3")
    sp = DataSplitter().split(
        df_p, target_col="rendement", date_col="annee_fao",
        strategy="chronological_grouped", dataset_key="TEN_COUNTRIES_H-3"
    )

    b_glob = DeterministicBaseline("TEN_COUNTRIES_H-3", "Baseline_GlobalMean")
    b_glob.fit_timed(sp.X_train, sp.y_train)
    assert np.allclose(b_glob.predict(sp.X_test), sp.y_train.mean())

    b_ctry = DeterministicBaseline("TEN_COUNTRIES_H-3", "Baseline_CountryMean")
    b_ctry.fit_timed(sp.X_train, sp.y_train)
    train_egypt_mean = sp.y_train[sp.X_train["pays"] == "Egypt"].mean()
    egypt_test_preds = b_ctry.predict(sp.X_test[sp.X_test["pays"] == "Egypt"])
    assert np.allclose(egypt_test_preds, train_egypt_mean)

    b_y1 = DeterministicBaseline("TEN_COUNTRIES_H-3", "Baseline_Persistence_y1")
    b_y1.fit_timed(sp.X_train, sp.y_train)
    assert np.allclose(b_y1.predict(sp.X_test), sp.X_test["y1"].to_numpy())

    b_y2 = DeterministicBaseline("TEN_COUNTRIES_H-3", "Baseline_Persistence_y2")
    b_y2.fit_timed(sp.X_train, sp.y_train)
    assert np.allclose(b_y2.predict(sp.X_test), sp.X_test["y2"].to_numpy())


def test_grouped_temporal_split_has_no_leakage(ten_bundle):
    prep = Preprocessor(dataset_key="TEN_COUNTRIES")
    df_full = prep.prepare_ten_countries(ten_bundle.df, include_ndvi=False, horizon="H-3")
    splitter = DataSplitter()
    split = splitter.split(
        df=df_full,
        target_col="rendement",
        date_col="annee_fao",
        strategy="chronological_grouped",
        dataset_key="TEN_COUNTRIES",
    )

    tr_years = set(split.X_train["annee_fao"].unique())
    va_years = set(split.X_val["annee_fao"].unique())
    te_years = set(split.X_test["annee_fao"].unique())

    assert tr_years.isdisjoint(va_years)
    assert tr_years.isdisjoint(te_years)
    assert va_years.isdisjoint(te_years)
    assert max(tr_years) < min(va_years)
    assert max(va_years) < min(te_years)
    assert isinstance(split.tscv, TemporalBlockSplit)


def test_compute_metrics_includes_smape_and_bias():
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 210.0, 310.0])
    m = compute_metrics(y_true, y_pred)
    assert m["mae"] == pytest.approx(10.0)
    assert m["bias"] == pytest.approx(10.0)
    assert 0.0 < m["smape"] < 200.0


def test_isolated_horizon_and_faostat_corrected_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(config, "EXPERIMENTS_DIR", tmp_path / "experiments")
    monkeypatch.setattr(config, "GRAPHS_DIR", tmp_path / "graphs")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setitem(config.REPORTING, "generate_graphs", True)
    monkeypatch.setitem(config.OPTIMIZATION, "randomized_n_iter", 1)

    run_pipeline(Namespace(
        dataset="TEN_COUNTRIES",
        horizon="H-3",
        model="Baseline",
        force_rerun=False,
        phase=7,
    ))
    run_pipeline(Namespace(
        dataset="TEN_COUNTRIES",
        horizon="H-6",
        model="Ridge",
        force_rerun=False,
        phase=7,
    ))
    run_pipeline(Namespace(
        dataset="FAOSTAT_CORRECTED",
        horizon=None,
        model="Baseline",
        force_rerun=False,
        phase=7,
    ))

    # Separate horizon & dataset artifacts
    assert (tmp_path / "experiments" / "model_results" / "TEN_COUNTRIES_H-3_Baseline_Persistence_y1.json").is_file()
    assert (tmp_path / "experiments" / "model_results" / "TEN_COUNTRIES_H-6_Ridge.json").is_file()
    assert (tmp_path / "experiments" / "model_results" / "FAOSTAT_CORRECTED_Baseline_Persistence_y1.json").is_file()
    assert (tmp_path / "reports" / "TEN_COUNTRIES_H-3" / "rapport_TEN_COUNTRIES_H-3_detailed.pdf").is_file()
    assert (tmp_path / "reports" / "TEN_COUNTRIES_H-6" / "rapport_TEN_COUNTRIES_H-6_detailed.pdf").is_file()
    assert (tmp_path / "reports" / "FAOSTAT_CORRECTED" / "rapport_FAOSTAT_CORRECTED_detailed.pdf").is_file()
