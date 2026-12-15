OLIVE YIELD TRAINING DATASET — README
======================================
Generated: 2026-11-16
Source: olive_growers_all_data.xlsx (original, unmodified)

DATASET OVERVIEW
----------------
File: olive_yield_training_dataset.csv
Rows: 1326 (one per farmer-year)
Columns: 25
Years: 2017, 2018, 2019, 2020, 2021, 2022
Unique farmers: 221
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
