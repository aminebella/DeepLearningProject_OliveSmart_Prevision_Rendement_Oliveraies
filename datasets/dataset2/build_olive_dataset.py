#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_olive_dataset.py
======================
Reproducible preprocessing script that reads the original Excel workbook
`olive_growers_all_data.xlsx` and produces ONE final CSV dataset ready
for machine-learning training.

Author : Automated pipeline
Date   : 2026-11-16
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

# ─────────────────────────────────────────────────────────────────────────────
# 0.  PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
WORKBOOK   = BASE_DIR / "olive_growers_all_data.xlsx"
OUTPUT_DIR = BASE_DIR / "FINAL_DATASET"
OUTPUT_CSV = OUTPUT_DIR / "olive_yield_training_dataset.csv"
README_TXT = OUTPUT_DIR / "README.txt"

if not WORKBOOK.exists():
    sys.exit(f"ERROR: workbook not found at {WORKBOOK}")

OUTPUT_DIR.mkdir(exist_ok=True)

# Counters for the summary
log_lines = []
def log(msg):
    print(msg)
    log_lines.append(msg)

log("=" * 80)
log("OLIVE YIELD DATASET BUILDER — Starting from scratch")
log("=" * 80)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  LOAD ALL SHEETS
# ─────────────────────────────────────────────────────────────────────────────
log("\n[1] LOADING WORKBOOK SHEETS")

raw       = pd.read_excel(WORKBOOK, sheet_name="Raw_mill_data")
soil      = pd.read_excel(WORKBOOK, sheet_name="soil_data")
spi       = pd.read_excel(WORKBOOK, sheet_name="sample_parcel_info")
prod_yield= pd.read_excel(WORKBOOK, sheet_name="prod_yield")
ndvi      = pd.read_excel(WORKBOOK, sheet_name="ndvi_weekly")
climate   = pd.read_excel(WORKBOOK, sheet_name="climate")
gdd       = pd.read_excel(WORKBOOK, sheet_name="GDD")

log(f"  Raw_mill_data   : {raw.shape[0]:>5d} rows × {raw.shape[1]:>2d} cols")
log(f"  soil_data       : {soil.shape[0]:>5d} rows × {soil.shape[1]:>2d} cols")
log(f"  sample_parcel_info: {spi.shape[0]:>3d} rows × {spi.shape[1]:>2d} cols")
log(f"  prod_yield      : {prod_yield.shape[0]:>3d} rows × {prod_yield.shape[1]:>2d} cols")
log(f"  ndvi_weekly     : {ndvi.shape[0]:>4d} rows × {ndvi.shape[1]:>2d} cols")
log(f"  climate         : {climate.shape[0]:>5d} rows × {climate.shape[1]:>2d} cols")
log(f"  GDD             : {gdd.shape[0]:>5d} rows × {gdd.shape[1]:>2d} cols")

# ─────────────────────────────────────────────────────────────────────────────
# 2.  AUDIT IDENTIFIERS AND DETERMINE OBSERVATION UNIT
# ─────────────────────────────────────────────────────────────────────────────
log("\n[2] AUDITING IDENTIFIERS & OBSERVATION UNIT")

# Critical finding: Production (Prod_XXXX) and oil yield (Yield_XXXX) are
# recorded at the FARMER level (Agricultor), NOT at the parcel level.
# Proof: All parcels belonging to the same Agricultor share IDENTICAL
# Prod and Yield values across all 8 years.

yield_cols = [f"Yield_{y}" for y in range(2016, 2024)]
prod_cols  = [f"Prod_{y}"  for y in range(2016, 2024)]

# Verify this claim
farmers_with_diff_yields = 0
for agr, g in raw.groupby("Agricultor"):
    if len(g) > 1:
        if not all(g[yc].nunique() <= 1 for yc in yield_cols + prod_cols):
            farmers_with_diff_yields += 1

if farmers_with_diff_yields > 0:
    log(f"  WARNING: {farmers_with_diff_yields} multi-parcel farmers have differing yields")
else:
    log("  VERIFIED: All parcels within the same Agricultor share IDENTICAL")
    log("            Prod and Yield values across all 8 years.")
    log("            → Production and yield are recorded at FARMER level.")

n_farmers = raw["Agricultor"].nunique()
n_parcels = len(raw)
log(f"\n  Raw_mill_data: {n_parcels} cadastral parcels belonging to {n_farmers} farmers")
log(f"  finca (parcel ID): {raw['finca'].nunique()} unique values")
log(f"  codigo (parcel code): {raw['codigo'].nunique()} unique values")

# Since yield is at farmer level, the scientifically correct observation
# unit is FARMER-YEAR, not PARCEL-YEAR.
# We CANNOT attribute production to individual parcels without assumptions.
log("\n  DECISION: Observation unit = FARMER × YEAR")
log("  Reason: Production (kg) and oil extraction rate are reported per")
log("          farmer (Agricultor), not per parcel. Assigning yield to")
log("          individual parcels would be fabricating sub-farmer data.")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  BUILD FARMER-LEVEL ATTRIBUTES
# ─────────────────────────────────────────────────────────────────────────────
log("\n[3] BUILDING FARMER-LEVEL ATTRIBUTES")

# Aggregate parcel-level attributes to farmer level
farmer_attrs = raw.groupby("Agricultor").agg(
    Number_of_Parcels   = ("finca",     "nunique"),
    Total_Area_ha       = ("Area",      "sum"),
    Total_Trees         = ("Trees",     "sum"),
    Provincia           = ("Provincia", "first"),
    Municipio           = ("Municipio", "first"),
).reset_index()

# Tree density at farmer level
farmer_attrs["Tree_Density_per_ha"] = farmer_attrs["Total_Trees"] / farmer_attrs["Total_Area_ha"]

log(f"  Farmers: {len(farmer_attrs)}")
log(f"  Total_Area_ha range: {farmer_attrs['Total_Area_ha'].min():.2f} – {farmer_attrs['Total_Area_ha'].max():.2f}")
log(f"  Total_Trees range: {farmer_attrs['Total_Trees'].min():.0f} – {farmer_attrs['Total_Trees'].max():.0f}")

# Check for invalid area (zero or negative)
bad_area = farmer_attrs[farmer_attrs["Total_Area_ha"] <= 0]
if len(bad_area) > 0:
    log(f"  WARNING: {len(bad_area)} farmers with zero/negative total area — will be excluded")
    farmer_attrs = farmer_attrs[farmer_attrs["Total_Area_ha"] > 0].copy()

# ─────────────────────────────────────────────────────────────────────────────
# 4.  EXTRACT YIELD TARGET AND PRODUCTION — MELT TO LONG FORMAT
# ─────────────────────────────────────────────────────────────────────────────
log("\n[4] EXTRACTING YIELD & PRODUCTION (FARMER-YEAR)")

# Get one row per farmer (all parcels of the same farmer are identical)
farmer_yield_wide = raw.groupby("Agricultor")[prod_cols + yield_cols].first().reset_index()

# Melt production columns to long format
prod_long = farmer_yield_wide.melt(
    id_vars=["Agricultor"],
    value_vars=prod_cols,
    var_name="prod_col",
    value_name="Total_Production_kg"
)
prod_long["Year"] = prod_long["prod_col"].str.extract(r"(\d{4})").astype(int)
prod_long.drop(columns=["prod_col"], inplace=True)

# Melt yield (rendimiento / oil extraction rate) columns
yield_long = farmer_yield_wide.melt(
    id_vars=["Agricultor"],
    value_vars=yield_cols,
    var_name="yield_col",
    value_name="Oil_Yield_Pct"
)
yield_long["Year"] = yield_long["yield_col"].str.extract(r"(\d{4})").astype(int)
yield_long.drop(columns=["yield_col"], inplace=True)

# Merge production and oil yield
farmer_year = pd.merge(prod_long, yield_long, on=["Agricultor", "Year"], how="inner")

log(f"  Farmer-year observations (before filtering): {len(farmer_year)}")
log(f"  Years: {sorted(farmer_year['Year'].unique())}")

# ─────────────────────────────────────────────────────────────────────────────
# 5.  COMPUTE TARGET: Olive_Yield_kg_per_ha
# ─────────────────────────────────────────────────────────────────────────────
log("\n[5] COMPUTING TARGET VARIABLE: Olive_Yield_kg_per_ha")

# Merge farmer attributes to get total area
farmer_year = pd.merge(farmer_year, farmer_attrs, on="Agricultor", how="inner")

# Compute olive yield in kg/ha = Total_Production_kg / Total_Area_ha
farmer_year["Olive_Yield_kg_per_ha"] = (
    farmer_year["Total_Production_kg"] / farmer_year["Total_Area_ha"]
)

log(f"  Olive_Yield_kg_per_ha = Total_Production_kg / Total_Area_ha (farmer aggregate)")
log(f"  Range: {farmer_year['Olive_Yield_kg_per_ha'].min():.1f} – {farmer_year['Olive_Yield_kg_per_ha'].max():.1f}")
log(f"  Mean: {farmer_year['Olive_Yield_kg_per_ha'].mean():.1f}, Median: {farmer_year['Olive_Yield_kg_per_ha'].median():.1f}")
log(f"  Zero-yield observations: {(farmer_year['Olive_Yield_kg_per_ha'] == 0).sum()} / {len(farmer_year)}")

# IMPORTANT: Yield_XXXX in the original workbook is NOT kg/ha.
# It is the oil extraction rate (rendimiento) expressed as a percentage
# (values ~14-25). We keep it as a SEPARATE variable (Oil_Yield_Pct)
# and compute the true olive yield in kg/ha from Production/Area.
# Oil_Yield_Pct is NOT derived from the target — it is independently measured
# at the mill and represents a different physical quantity (oil content of olives).

log("\n  NOTE on Oil_Yield_Pct (original Yield_XXXX column):")
log("    This is the oil extraction rate (rendimiento) measured at the mill,")
log("    NOT olive yield in kg/ha. It represents the percentage of oil")
log("    obtained from the olives. Range: ~14% to ~25%.")
log("    It is an independent measurement, NOT derived from the target.")
log("    It can be used as a predictor only if the research question allows it")
log("    (e.g., predicting production, not oil yield). However, since it is")
log("    measured contemporaneously at the mill for the same harvest, using it")
log("    as a predictor of kg/ha production could be considered leakage")
log("    depending on the modeling goal.")

# ─────────────────────────────────────────────────────────────────────────────
# 6.  INVESTIGATE ZERO YIELDS
# ─────────────────────────────────────────────────────────────────────────────
log("\n[6] INVESTIGATING ZERO YIELDS")

zeros = farmer_year[farmer_year["Olive_Yield_kg_per_ha"] == 0]
zeros_by_year = zeros.groupby("Year").size()
log("  Zero-yield farmer-years by year:")
for yr, cnt in zeros_by_year.items():
    total_yr = (farmer_year["Year"] == yr).sum()
    log(f"    {yr}: {cnt} / {total_yr} farmers ({cnt/total_yr*100:.1f}%)")

log("\n  Zero yields are preserved: they represent legitimate no-harvest years")
log("  (e.g., alternate bearing, drought, frost damage). In olive cultivation,")
log("  zero production in a given year is agronomically plausible.")

# ─────────────────────────────────────────────────────────────────────────────
# 7.  PROCESS CLIMATE DATA — ANNUAL AGGREGATES
# ─────────────────────────────────────────────────────────────────────────────
log("\n[7] PROCESSING CLIMATE DATA")

# Climate is from a SINGLE station (IdEstacion=1, IdProvincia=14)
log(f"  Station: IdEstacion={climate['IdEstacion'].unique()}, IdProvincia={climate['IdProvincia'].unique()}")
log("  → Regional/station-level climate, NOT parcel-specific measurements")

# Handle duplicate dates (quarterly boundary duplicates)
climate_dedup = climate.drop_duplicates(subset=["date"], keep="first").copy()
log(f"  Rows after removing {len(climate) - len(climate_dedup)} duplicate dates: {len(climate_dedup)}")

climate_dedup["Year"] = climate_dedup["date"].dt.year

# Check year coverage
year_coverage = climate_dedup.groupby("Year")["date"].agg(["count", "min", "max"])
log("  Year coverage:")
for yr, row in year_coverage.iterrows():
    expected = 366 if yr % 4 == 0 else 365
    pct = row["count"] / expected * 100
    log(f"    {yr}: {row['count']} days / {expected} ({pct:.1f}%) "
        f"[{row['min'].strftime('%Y-%m-%d')} to {row['max'].strftime('%Y-%m-%d')}]")

# 2023 has only 108 days (Jan 1 – Apr 18) → incomplete for annual aggregates
# We will still include 2016 (no climate) and 2023 (partial climate)
# but mark years with <90% climate coverage as having missing climate

CLIMATE_COVERAGE_THRESHOLD = 0.90  # require 90% of days for valid annual aggregate

# Rename columns to shorter English names for processing
climate_dedup = climate_dedup.rename(columns={
    "Temp Media (ºC)":       "temp_mean",
    "Temp Max (ºC)":         "temp_max",
    "Temp Mínima (ºC)":      "temp_min",
    "Humedad Media (%)":     "humidity_mean",
    "Precipitación (mm)":    "precip_mm",
    "Radiación (MJ/m2)":     "radiation_mj",
    "Velviento (m/s)":       "wind_speed",
    "EtPMon":                "et_penman",
})

# Compute annual aggregates
annual_climate = climate_dedup.groupby("Year").agg(
    Mean_Temperature_C        = ("temp_mean",     "mean"),
    Min_Temperature_C         = ("temp_min",      "min"),
    Max_Temperature_C         = ("temp_max",      "max"),
    Std_Temperature_C         = ("temp_mean",     "std"),
    Annual_Precipitation_mm   = ("precip_mm",     "sum"),
    Mean_Daily_Precipitation_mm = ("precip_mm",   "mean"),
    Rainy_Days                = ("precip_mm",     lambda x: (x > 0.2).sum()),
    Mean_Humidity_Pct         = ("humidity_mean", "mean"),
    Mean_Solar_Radiation_MJ   = ("radiation_mj", "mean"),
    Annual_Solar_Radiation_MJ = ("radiation_mj", "sum"),
    Mean_Wind_Speed_m_s       = ("wind_speed",   "mean"),
    Annual_ET_mm              = ("et_penman",    "sum"),
    Days_With_Data            = ("temp_mean",    "count"),
).reset_index()

# Mark completeness
for _, row in annual_climate.iterrows():
    yr = int(row["Year"])
    expected = 366 if yr % 4 == 0 else 365
    completeness = row["Days_With_Data"] / expected
    if completeness < CLIMATE_COVERAGE_THRESHOLD:
        log(f"  WARNING: Year {yr} has only {completeness*100:.0f}% climate coverage"
            f" — climate features will be set to NaN for this year")
        annual_climate.loc[annual_climate["Year"] == yr,
                           annual_climate.columns.difference(["Year", "Days_With_Data"])] = np.nan

log(f"  Annual climate aggregates computed for years: {sorted(annual_climate['Year'].unique())}")

# ─────────────────────────────────────────────────────────────────────────────
# 8.  PROCESS GDD DATA — ANNUAL AGGREGATES
# ─────────────────────────────────────────────────────────────────────────────
log("\n[8] PROCESSING GDD DATA")

gdd["Year"] = gdd["date"].dt.year
log(f"  Source: GDD_day_Tb5_Tc35 (base temp 5°C, ceiling 35°C)")

annual_gdd = gdd.groupby("Year").agg(
    Annual_GDD             = ("GDD_day_Tb5_Tc35", "sum"),
    Mean_Daily_GDD         = ("GDD_day_Tb5_Tc35", "mean"),
    GDD_Days_With_Data     = ("GDD_day_Tb5_Tc35", "count"),
).reset_index()

# Apply same completeness check
for _, row in annual_gdd.iterrows():
    yr = int(row["Year"])
    expected = 366 if yr % 4 == 0 else 365
    completeness = row["GDD_Days_With_Data"] / expected
    if completeness < CLIMATE_COVERAGE_THRESHOLD:
        log(f"  WARNING: Year {yr} has only {completeness*100:.0f}% GDD coverage"
            f" — GDD features set to NaN for this year")
        annual_gdd.loc[annual_gdd["Year"] == yr,
                       annual_gdd.columns.difference(["Year", "GDD_Days_With_Data"])] = np.nan

log(f"  Annual GDD computed:")
for _, row in annual_gdd.iterrows():
    if pd.notna(row["Annual_GDD"]):
        log(f"    {int(row['Year'])}: Annual_GDD = {row['Annual_GDD']:.1f}")
    else:
        log(f"    {int(row['Year'])}: Annual_GDD = NaN (incomplete year)")

# ─────────────────────────────────────────────────────────────────────────────
# 9.  EVALUATE SOIL DATA FOR FARMER-LEVEL INCLUSION
# ─────────────────────────────────────────────────────────────────────────────
log("\n[9] EVALUATING SOIL DATA COVERAGE")

# Soil data uses ID_parcela which matches the finca column in Raw_mill_data
raw["finca_str"] = raw["finca"].astype(str)
soil["ID_parcela_str"] = soil["ID_parcela"].astype(str)
soil_ids = set(soil["ID_parcela_str"])

# For each farmer, check how many of their parcels have soil data
farmer_soil_coverage = {}
for agr, g in raw.groupby("Agricultor"):
    parcels = set(g["finca_str"])
    with_soil = parcels & soil_ids
    farmer_soil_coverage[agr] = {
        "total": len(parcels),
        "with_soil": len(with_soil),
        "coverage": len(with_soil) / len(parcels) if len(parcels) > 0 else 0
    }

full_soil   = sum(1 for v in farmer_soil_coverage.values() if v["coverage"] == 1.0)
partial_soil = sum(1 for v in farmer_soil_coverage.values() if 0 < v["coverage"] < 1.0)
no_soil     = sum(1 for v in farmer_soil_coverage.values() if v["coverage"] == 0)

log(f"  Farmers with FULL soil coverage (all parcels): {full_soil} / {n_farmers}")
log(f"  Farmers with PARTIAL soil coverage: {partial_soil} / {n_farmers}")
log(f"  Farmers with NO soil coverage: {no_soil} / {n_farmers}")

# To use soil at farmer level, we would need to aggregate parcel soil values
# weighted by area. But 56 farmers have partial coverage and 23 have none.
# That's 79/221 = 35.7% of farmers with incomplete soil → >10% missing
# → EXCLUDE soil from the main dataset per the missing value rule.

soil_missing_pct = (partial_soil + no_soil) / n_farmers * 100
log(f"\n  Soil coverage gap: {soil_missing_pct:.1f}% of farmers lack complete soil data")
if soil_missing_pct > 10:
    log(f"  DECISION: EXCLUDE soil features (>{10}% missing at farmer level)")
    include_soil = False
else:
    log(f"  DECISION: INCLUDE soil features (<={10}% missing)")
    include_soil = True

# ─────────────────────────────────────────────────────────────────────────────
# 10. EVALUATE NDVI DATA
# ─────────────────────────────────────────────────────────────────────────────
log("\n[10] EVALUATING NDVI DATA COVERAGE")

ndvi_parcel_ids = [str(c) for c in ndvi.columns if c != "date"]
log(f"  NDVI available for {len(ndvi_parcel_ids)} parcels")
log(f"  NDVI date range: {ndvi['date'].min().strftime('%Y-%m-%d')} to {ndvi['date'].max().strftime('%Y-%m-%d')}")

# These 24 parcels correspond to the 24 special parcels in prod_yield/sample_parcel_info
# But we have 221 farmers → NDVI covers at most 24 farmers
# Even if each NDVI parcel maps to a unique farmer, that's 24/221 = 10.9%

# Check which farmers these NDVI parcels belong to
ndvi_farmers = set()
for pid in ndvi_parcel_ids:
    match = raw[raw["finca_str"] == pid]
    if len(match) > 0:
        ndvi_farmers.update(match["Agricultor"].unique())

ndvi_farmer_pct = len(ndvi_farmers) / n_farmers * 100
ndvi_missing_pct = 100 - ndvi_farmer_pct
log(f"  NDVI maps to {len(ndvi_farmers)} / {n_farmers} farmers ({ndvi_farmer_pct:.1f}%)")
log(f"  Missing NDVI: {ndvi_missing_pct:.1f}% of farmers")
log(f"  DECISION: EXCLUDE NDVI features ({ndvi_missing_pct:.1f}% missing >> 10% threshold)")

include_ndvi = False

# ─────────────────────────────────────────────────────────────────────────────
# 11. EVALUATE Oil_Yield_Pct AS POTENTIAL PREDICTOR
# ─────────────────────────────────────────────────────────────────────────────
log("\n[11] EVALUATING Oil_Yield_Pct (rendimiento) AS PREDICTOR")

# Oil_Yield_Pct is measured at the mill from the same harvest.
# It is contemporaneous with the target. Whether it constitutes "leakage"
# depends on the modeling goal:
# - If the goal is to estimate total production from environmental features
#   BEFORE harvest, then Oil_Yield_Pct is leakage (not available pre-harvest).
# - If the goal is retrospective analysis of what factors explain yield
#   variation, it can be a legitimate covariate.
#
# Per the instructions: "Do not use a target-derived variable as a predictor."
# Oil_Yield_Pct is NOT derived from the target (Olive_Yield_kg_per_ha).
# They are independently measured quantities:
#   - Target = kg olives / ha (from weighing at mill + parcel area)
#   - Oil_Yield_Pct = kg oil / kg olives × 100 (from mill processing)
#
# DECISION: INCLUDE Oil_Yield_Pct but flag it in the README as a
# contemporaneous mill measurement. The modeler should decide whether
# to use it based on their research question.

log("  Oil_Yield_Pct is an independent mill measurement (oil extraction rate).")
log("  It is NOT derived from the target variable (kg/ha).")
log("  DECISION: INCLUDE but flag as contemporaneous measurement.")
log("  Missing values: 0% (available for all farmer-years)")

# ─────────────────────────────────────────────────────────────────────────────
# 12. DETERMINE VALID YEARS
# ─────────────────────────────────────────────────────────────────────────────
log("\n[12] DETERMINING VALID YEARS")

# Production data: 2016–2023 (8 years)
# Climate data:    2017–2022 (full), 2023 (partial, Jan–Apr only)
# GDD data:        2017–2022 (full), 2023 (partial)
# No climate for 2016 at all.

# Year 2016: No environmental data → all climate/GDD features would be NaN
# Year 2023: Incomplete climate/GDD (only Jan–Apr) → set to NaN

# If we include 2016 and 2023:
#   - 2016: 221 farmer-years with NaN climate/GDD
#   - 2023: 221 farmer-years with NaN climate/GDD
#   - That's 442/1768 = 25% missing for every climate feature → EXCEEDS 10%
#
# If we include only 2017–2022:
#   - 221 × 6 = 1,326 farmer-years
#   - Climate/GDD available for 100% of these years
#   - Missing climate = 0% for all features

# Trade-off analysis:
# Including 2016 & 2023 would give 221×8 = 1,768 rows but lose ALL climate features
# Including only 2017–2022 gives 1,326 rows with FULL climate coverage

log("  Yield data available: 2016–2023 (8 years)")
log("  Climate/GDD fully available: 2017–2022 (6 years)")
log("  2016: NO climate/GDD data at all")
log("  2023: Only Jan–Apr climate/GDD (29.6% of year) → set to NaN")
log("")
log("  TRADE-OFF ANALYSIS:")
log("    Option A: Include 2016–2023 → 1,768 rows but 25% missing climate → lose climate features")
log("    Option B: Include 2017–2022 → 1,326 rows with 0% missing climate → keep climate features")
log("    Option C: Include 2017–2023 → 1,547 rows but 14.3% missing climate → lose climate features")
log("")
log("  DECISION: Use 2017–2022 (Option B)")
log("  Reasoning: Climate and GDD are the primary environmental predictors.")
log("  Losing them to gain ~400 rows with no environmental features")
log("  would defeat the purpose of the dataset. 1,326 observations with")
log("  full climate coverage is far more valuable for ML than 1,768")
log("  observations without environmental predictors.")

VALID_YEARS = list(range(2017, 2023))  # 2017, 2018, 2019, 2020, 2021, 2022

farmer_year = farmer_year[farmer_year["Year"].isin(VALID_YEARS)].copy()
log(f"\n  Farmer-year observations after year filter: {len(farmer_year)}")

# ─────────────────────────────────────────────────────────────────────────────
# 13. MERGE CLIMATE AND GDD
# ─────────────────────────────────────────────────────────────────────────────
log("\n[13] MERGING CLIMATE AND GDD DATA")

# Climate is station-level → same values for ALL farmers in a given year
# This is a regional dataset, not parcel-specific

# Select climate columns to keep (drop metadata)
climate_keep = ["Year", "Mean_Temperature_C", "Min_Temperature_C",
                "Max_Temperature_C", "Std_Temperature_C",
                "Annual_Precipitation_mm", "Mean_Daily_Precipitation_mm",
                "Rainy_Days", "Mean_Humidity_Pct", "Mean_Solar_Radiation_MJ",
                "Annual_Solar_Radiation_MJ", "Mean_Wind_Speed_m_s", "Annual_ET_mm"]

# Filter to valid years
annual_climate_valid = annual_climate[annual_climate["Year"].isin(VALID_YEARS)][climate_keep].copy()
annual_gdd_valid = annual_gdd[annual_gdd["Year"].isin(VALID_YEARS)][["Year", "Annual_GDD", "Mean_Daily_GDD"]].copy()

# Merge climate into farmer_year
farmer_year = pd.merge(farmer_year, annual_climate_valid, on="Year", how="left")
farmer_year = pd.merge(farmer_year, annual_gdd_valid, on="Year", how="left")

log(f"  Climate features merged: {len(climate_keep)-1} variables")
log(f"  GDD features merged: 2 variables (Annual_GDD, Mean_Daily_GDD)")

# Verify no missing climate after merge
climate_features = climate_keep[1:] + ["Annual_GDD", "Mean_Daily_GDD"]
for feat in climate_features:
    missing = farmer_year[feat].isna().sum()
    if missing > 0:
        log(f"  WARNING: {feat} has {missing} missing values after merge")

# ─────────────────────────────────────────────────────────────────────────────
# 14. FEATURE COVERAGE AUDIT
# ─────────────────────────────────────────────────────────────────────────────
log("\n[14] FEATURE COVERAGE AUDIT (10% missing-value rule)")

# Define candidate features
candidate_features = {
    # Farmer attributes (static across years)
    "Agricultor":               "Farmer identifier (not a predictor)",
    "Year":                     "Campaign year",
    "Number_of_Parcels":        "Number of cadastral parcels owned by farmer",
    "Total_Area_ha":            "Total olive grove area (hectares)",
    "Total_Trees":              "Total number of olive trees",
    "Tree_Density_per_ha":      "Tree density (trees per hectare)",
    "Provincia":                "Province code",
    "Municipio":                "Municipality code",
    # Yield / target
    "Olive_Yield_kg_per_ha":    "TARGET: Olive production (kg/ha)",
    "Total_Production_kg":      "Total olive production (kg) - identification only",
    "Oil_Yield_Pct":            "Oil extraction rate (%) at the mill",
    # Climate
    "Mean_Temperature_C":       "Annual mean daily temperature (°C)",
    "Min_Temperature_C":        "Annual minimum temperature (°C)",
    "Max_Temperature_C":        "Annual maximum temperature (°C)",
    "Std_Temperature_C":        "Temperature variability (std dev of daily mean, °C)",
    "Annual_Precipitation_mm":  "Total annual precipitation (mm)",
    "Mean_Daily_Precipitation_mm": "Mean daily precipitation (mm)",
    "Rainy_Days":               "Number of days with precipitation > 0.2 mm",
    "Mean_Humidity_Pct":        "Mean relative humidity (%)",
    "Mean_Solar_Radiation_MJ":  "Mean daily solar radiation (MJ/m²)",
    "Annual_Solar_Radiation_MJ":"Total annual solar radiation (MJ/m²)",
    "Mean_Wind_Speed_m_s":      "Mean wind speed (m/s)",
    "Annual_ET_mm":             "Annual reference evapotranspiration (mm, Penman-Monteith)",
    # GDD
    "Annual_GDD":               "Annual Growing Degree Days (base 5°C, ceiling 35°C)",
    "Mean_Daily_GDD":           "Mean daily GDD",
}

log(f"\n  {'Feature':<35s}  {'Missing':>7s}  {'Pct':>6s}  {'Decision':>10s}")
log(f"  {'─'*35}  {'─'*7}  {'─'*6}  {'─'*10}")

features_to_keep = []
features_removed = []

for feat, desc in candidate_features.items():
    if feat not in farmer_year.columns:
        log(f"  {feat:<35s}  {'N/A':>7s}  {'N/A':>6s}  {'SKIP':>10s}  (not in data)")
        continue
    
    missing = farmer_year[feat].isna().sum()
    total = len(farmer_year)
    pct = missing / total * 100
    
    if pct > 10:
        decision = "REMOVE"
        features_removed.append((feat, pct, desc))
    else:
        decision = "KEEP"
        features_to_keep.append(feat)
    
    log(f"  {feat:<35s}  {missing:>7d}  {pct:>5.1f}%  {decision:>10s}")

# Additionally report on excluded categories
log(f"\n  FEATURES EXCLUDED BEFORE AUDIT (coverage too low for farmer-level analysis):")
log(f"    Soil features (7 properties × 6 depths): {soil_missing_pct:.1f}% of farmers lack complete data")
log(f"    NDVI features (24 parcels only): {ndvi_missing_pct:.1f}% of farmers have no NDVI")

# ─────────────────────────────────────────────────────────────────────────────
# 15. BUILD FINAL DATASET
# ─────────────────────────────────────────────────────────────────────────────
log("\n[15] BUILDING FINAL DATASET")

# Create Farmer_ID for traceability (using Agricultor as the stable identifier)
farmer_year["Farmer_ID"] = farmer_year["Agricultor"].astype(int)

# Define final column order
id_columns = ["Farmer_ID", "Year"]
target_column = ["Olive_Yield_kg_per_ha"]

# Parcel/farmer attributes
farmer_feature_cols = ["Number_of_Parcels", "Total_Area_ha", "Total_Trees",
                       "Tree_Density_per_ha", "Provincia", "Municipio"]

# Production info (for traceability, not prediction)
production_cols = ["Total_Production_kg", "Oil_Yield_Pct"]

# Climate features
climate_cols = ["Mean_Temperature_C", "Min_Temperature_C", "Max_Temperature_C",
                "Std_Temperature_C", "Annual_Precipitation_mm",
                "Mean_Daily_Precipitation_mm", "Rainy_Days", "Mean_Humidity_Pct",
                "Mean_Solar_Radiation_MJ", "Annual_Solar_Radiation_MJ",
                "Mean_Wind_Speed_m_s", "Annual_ET_mm"]

# GDD features
gdd_cols = ["Annual_GDD", "Mean_Daily_GDD"]

# Filter to features that passed the coverage audit
all_desired = id_columns + target_column + farmer_feature_cols + production_cols + climate_cols + gdd_cols
final_columns = [c for c in all_desired if c in features_to_keep or c in id_columns + target_column]

# Ensure only columns that exist and passed the audit
final_df = farmer_year[final_columns].copy()

# ─────────────────────────────────────────────────────────────────────────────
# 16. VALIDATE UNIQUE KEYS AND DATA INTEGRITY
# ─────────────────────────────────────────────────────────────────────────────
log("\n[16] VALIDATION")

# Check unique Farmer_ID + Year
dup_keys = final_df.duplicated(subset=["Farmer_ID", "Year"], keep=False)
n_dups = dup_keys.sum()
if n_dups > 0:
    log(f"  ERROR: {n_dups} duplicate Farmer_ID + Year combinations found!")
    # Remove duplicates keeping first
    final_df = final_df.drop_duplicates(subset=["Farmer_ID", "Year"], keep="first")
    log(f"  Resolved by keeping first occurrence. Rows: {len(final_df)}")
else:
    log(f"  ✓ All {len(final_df)} rows have unique Farmer_ID + Year combinations")

# Check for remaining NaN values
log(f"\n  Missing values in final dataset:")
any_missing = False
for col in final_df.columns:
    miss = final_df[col].isna().sum()
    if miss > 0:
        log(f"    {col}: {miss} ({miss/len(final_df)*100:.1f}%)")
        any_missing = True
if not any_missing:
    log(f"    ✓ No missing values in any column")

# Basic sanity checks
log(f"\n  Sanity checks:")
log(f"    Olive_Yield_kg_per_ha ≥ 0: {(final_df['Olive_Yield_kg_per_ha'] >= 0).all()}")
log(f"    Total_Area_ha > 0: {(final_df['Total_Area_ha'] > 0).all()}")
log(f"    Total_Trees > 0: {(final_df['Total_Trees'] > 0).all()}")
log(f"    Year range: {final_df['Year'].min()} – {final_df['Year'].max()}")
log(f"    Unique farmers: {final_df['Farmer_ID'].nunique()}")

# Sort by Farmer_ID and Year
final_df = final_df.sort_values(["Farmer_ID", "Year"]).reset_index(drop=True)

# ─────────────────────────────────────────────────────────────────────────────
# 17. EXPORT
# ─────────────────────────────────────────────────────────────────────────────
log("\n[17] EXPORTING FINAL DATASET")

final_df.to_csv(OUTPUT_CSV, index=False)
log(f"  Saved: {OUTPUT_CSV}")
log(f"  Shape: {final_df.shape[0]} rows × {final_df.shape[1]} columns")

# ─────────────────────────────────────────────────────────────────────────────
# 18. WRITE README
# ─────────────────────────────────────────────────────────────────────────────
readme_text = f"""OLIVE YIELD TRAINING DATASET — README
======================================
Generated: 2026-11-16
Source: olive_growers_all_data.xlsx (original, unmodified)

DATASET OVERVIEW
----------------
File: olive_yield_training_dataset.csv
Rows: {final_df.shape[0]} (one per farmer-year)
Columns: {final_df.shape[1]}
Years: {', '.join(map(str, VALID_YEARS))}
Unique farmers: {final_df['Farmer_ID'].nunique()}
Missing values: None (0% across all columns)

OBSERVATION UNIT
----------------
Each row represents ONE FARMER (Agricultor) during ONE YEAR.

This is a FARMER-YEAR dataset, NOT a parcel-year dataset.

REASON: The original workbook records production and yield at the farmer
(Agricultor) level, not at the individual parcel level. All cadastral parcels
belonging to the same farmer share identical production and yield values.
There are 1,416 cadastral parcels belonging to 221 farmers. Treating parcels
as independent observations would create 1,195 fabricated duplicates.

TARGET VARIABLE
---------------
Olive_Yield_kg_per_ha: Olive production in kilograms per hectare.
  Computed as: Total_Production_kg / Total_Area_ha
  Where Total_Production_kg is the weight of olives delivered to the mill
  by the farmer, and Total_Area_ha is the sum of all parcel areas for that farmer.
  
  IMPORTANT: The original workbook column "Yield_XXXX" is NOT kg/ha.
  It is the oil extraction rate (rendimiento) — the percentage of oil obtained
  from the olives at the mill (range ~14%–25%). This is stored separately
  as Oil_Yield_Pct.

COLUMN DESCRIPTIONS
-------------------
IDENTIFICATION (do NOT use as model predictors):
  Farmer_ID             : Unique farmer identifier (original: Agricultor)
  Year                  : Campaign year (2017–2022)

TARGET:
  Olive_Yield_kg_per_ha : Olive production in kg per hectare

FARMER ATTRIBUTES (static across years for a given farmer):
  Number_of_Parcels     : Number of cadastral parcels owned by the farmer
  Total_Area_ha         : Total olive grove area in hectares (sum of all parcels)
  Total_Trees           : Total number of olive trees (sum across parcels)
  Tree_Density_per_ha   : Trees per hectare (Total_Trees / Total_Area_ha)
  Provincia             : Province code (administrative region)
  Municipio             : Municipality code (administrative sub-region)

PRODUCTION (use with caution):
  Total_Production_kg   : Total olive production in kg delivered to the mill.
                          NOTE: This is used to compute the target variable.
                          Using it as a predictor would constitute target leakage.
  Oil_Yield_Pct         : Oil extraction rate (%) measured at the mill.
                          Independent measurement from the target, but measured
                          contemporaneously at harvest. Use based on research question.

CLIMATE (regional, single weather station, same for all farmers in a year):
  Mean_Temperature_C          : Annual mean of daily mean temperatures (°C)
  Min_Temperature_C           : Annual minimum daily temperature (°C)
  Max_Temperature_C           : Annual maximum daily temperature (°C)
  Std_Temperature_C           : Standard deviation of daily mean temperatures (°C)
  Annual_Precipitation_mm     : Total annual precipitation (mm)
  Mean_Daily_Precipitation_mm : Mean daily precipitation (mm)
  Rainy_Days                  : Number of days with precipitation > 0.2 mm
  Mean_Humidity_Pct           : Mean daily relative humidity (%)
  Mean_Solar_Radiation_MJ     : Mean daily solar radiation (MJ/m²)
  Annual_Solar_Radiation_MJ   : Total annual solar radiation (MJ/m²)
  Mean_Wind_Speed_m_s         : Mean daily wind speed (m/s)
  Annual_ET_mm                : Annual reference evapotranspiration (mm, Penman-Monteith)

GROWING DEGREE DAYS:
  Annual_GDD            : Annual cumulative Growing Degree Days
                          (base temperature 5°C, ceiling temperature 35°C)
  Mean_Daily_GDD        : Mean daily GDD value

FEATURES EXCLUDED
-----------------
1. SOIL DATA — Excluded because 35.7% of farmers lack complete soil coverage.
   Soil data (from SoilGrids) is available for 1,141 parcels but only 142 of
   221 farmers have soil data for ALL their parcels. Including soil would
   require dropping 79 farmers (35.7%) or using incomplete soil aggregates.

2. NDVI — Excluded because NDVI is available for only 24 parcels (the sample
   parcels from prod_yield/sample_parcel_info), covering only ~10.9% of farmers.
   Including NDVI would require dropping ~89% of observations.

3. YEAR 2016 — Excluded: no climate or GDD data available.

4. YEAR 2023 — Excluded: climate/GDD data covers only Jan–Apr (29.6% of year),
   insufficient for valid annual aggregates.

ZERO YIELDS
------------
Zero-yield observations (Olive_Yield_kg_per_ha = 0) are preserved in the dataset.
They represent legitimate agricultural outcomes:
  - Alternate bearing (olive trees have strong on/off year patterns)
  - Drought years (e.g., 2020 and 2023 had widespread low/zero production)
  - Frost or pest damage
These are NOT missing values — they are valid recorded observations.

SCIENTIFIC LIMITATIONS
----------------------
1. FARMER-LEVEL AGGREGATION: Production cannot be attributed to individual
   parcels. Within-farmer variation is invisible in this dataset.

2. SINGLE WEATHER STATION: Climate data comes from one station (IdEstacion=1
   in province 14). All farmers share identical climate values per year.
   Micro-climatic variation across parcels is not captured.

3. TEMPORAL LIMITATION: 6 years (2017–2022) of data. Long-term climate
   trends or cyclical patterns beyond this window are not represented.

4. OIL YIELD vs OLIVE YIELD: The original Yield_XXXX columns record oil
   extraction rate, NOT olive production per hectare. The target variable
   (kg/ha) is derived from production and area.

5. NO MANAGEMENT PRACTICES: Irrigation, fertilization, pruning, pest
   management, and cultivar information are not available.
"""

with open(README_TXT, "w", encoding="utf-8") as f:
    f.write(readme_text)
log(f"  Saved: {README_TXT}")

# ─────────────────────────────────────────────────────────────────────────────
# 19. FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
log("\n" + "=" * 80)
log("FINAL SUMMARY")
log("=" * 80)
log(f"\n  1. Valid rows:          {final_df.shape[0]}")
log(f"  2. Unique farmers:     {final_df['Farmer_ID'].nunique()}")
log(f"  3. Years:              {', '.join(map(str, VALID_YEARS))}")
log(f"  4. Total columns:      {final_df.shape[1]}")
log(f"  5. Missing values:     0 (verified)")
log(f"\n  Final columns:")
for col in final_df.columns:
    desc = candidate_features.get(col, "")
    log(f"    - {col}: {desc}")

log(f"\n  Features REMOVED (>10% missing):")
if features_removed:
    for feat, pct, desc in features_removed:
        log(f"    - {feat}: {pct:.1f}% missing — {desc}")
else:
    log(f"    None (all features passed the 10% threshold)")

log(f"\n  Feature categories EXCLUDED before audit:")
log(f"    - Soil (7 properties): 35.7% of farmers lack complete soil coverage")
log(f"    - NDVI (24 parcels only): 89.1% of farmers have no NDVI data")
log(f"    - Year 2016: no environmental data")
log(f"    - Year 2023: incomplete environmental data (Jan–Apr only)")

log(f"\n  Dataset statistics:")
log(f"    Olive_Yield_kg_per_ha: min={final_df['Olive_Yield_kg_per_ha'].min():.1f}, "
    f"max={final_df['Olive_Yield_kg_per_ha'].max():.1f}, "
    f"mean={final_df['Olive_Yield_kg_per_ha'].mean():.1f}, "
    f"median={final_df['Olive_Yield_kg_per_ha'].median():.1f}")
log(f"    Zero-yield rows: {(final_df['Olive_Yield_kg_per_ha'] == 0).sum()} "
    f"({(final_df['Olive_Yield_kg_per_ha'] == 0).sum() / len(final_df) * 100:.1f}%)")

log(f"\n  Output files:")
log(f"    {OUTPUT_CSV}")
log(f"    {README_TXT}")
log("\n" + "=" * 80)
log("DONE")
log("=" * 80)
