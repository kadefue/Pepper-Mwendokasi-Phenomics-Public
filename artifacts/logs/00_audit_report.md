# Stage 00 environment and workbook audit

**Gate: PASS**

## Checks

- PASS python_version: 3.12.3 (main, Dec 15 2026, 18:28:39) [GCC 13.3.0]
- PASS required_packages: Unavailable or broken: []
- PASS workbook_files: Missing: []
- PASS workbooks_readable: Errors: []
- PASS matching_plot_sheets: {"dimensions": {"missing": [], "unexpected": [], "count": 12}, "harvest": {"missing": [], "unexpected": [], "count": 12}}
- PASS data_block_headers: Unexpected headers: []
- PASS numeric_data_blocks: Non-numeric cells (0): []
- PASS col_no_linkage_verified: 36/146 sampled Col NOs matched 1-to-1 across 12 plots (3 randomly sampled columns per plot vs all harvested columns)
- PASS tanzania_geojson_covers_site: Qualifying layers: ['/home/epal/Pepper Mwendokasi Phenomics/data/tanzania_maps/gadm41_TZA_1.json']; inventory errors: []

## Environment

- Python: `3.12.3 (main, Dec 15 2026, 18:28:39) [GCC 13.3.0]`
- Executable: `/home/epal/Pepper Mwendokasi Phenomics/.venv/bin/python`
- Seed: 42
- pandas (required): 3.1.2
- numpy (required): 2.5.5
- scipy (required): 1.18.1
- statsmodels (required): 0.15.0
- scikit-learn (required): 1.10.0
- xgboost (optional): not installed
- shap (optional): 0.54.1
- geopandas (optional): 1.2.1
- shapely (required): 2.2.0
- pyproj (required): 3.8.0
- matplotlib (required): 3.11.2
- seaborn (required): 0.13.2
- openpyxl (required): 3.1.5
- pyarrow (required): 26.0.1

## Spatial inventory

- Map directories: `["/home/epal/Pepper Mwendokasi Phenomics/data/tanzania_maps"]`
- Site: longitude 37.743257, latitude -6.779281 (EPSG:4326).
- Point-in-polygon matches use valid polygons and include boundary intersections.
- Administrative names are reported only where supplied by a matching layer; missing administrative levels cannot be determined from the available maps.
- `/home/epal/Pepper Mwendokasi Phenomics/data/tanzania_maps/gadm41_TZA_1.json`: CRS `EPSG:4326`, features 31, types `["MultiPolygon"]`, site attributes `[{"GID_1": "TZA.14_1", "GID_0": "TZA", "COUNTRY": "Tanzania", "NAME_1": "Morogoro", "VARNAME_1": "NA", "NL_NAME_1": "NA", "TYPE_1": "Mkoa", "ENGTYPE_1": "Region", "CC_1": "05", "HASC_1": "TZ.MO", "ISO_1": "TZ-16"}]`
- Full layer metadata and attribute samples: `geo_inventory.json`.

## Workbook audit

Sheet names are the plot identifiers. In both workbooks, the harvest `Col NO` column refers to the exact same physical column index as the `COL NO` labels in Row 2 of each plant-dimension tab; the only difference is that 3 columns per plot were randomly sampled for plant architectural dimensions, whereas all columns per plot were harvested.

### Col NO linkage summary (3 randomly sampled dimension columns vs all harvested columns)

| Plot ID | Sampled Dimension `COL NO` (Row 2) | Harvest `Col NO` Range | Harvested Columns | Sampling Share | Matched |
| :--- | :--- | :---: | :---: | :---: | :---: |
| PLOT_01 | 06, 10, 13 | 1–13 | 13 | 23.1% | PASS |
| PLOT_02 | 03, 07, 10 | 1–13 | 13 | 23.1% | PASS |
| PLOT_03 | 02, 05, 08 | 1–11 | 11 | 27.3% | PASS |
| PLOT_04 | 03, 04, 07 | 1–11 | 11 | 27.3% | PASS |
| PLOT_05 | 02, 03, 08 | 1–13 | 13 | 23.1% | PASS |
| PLOT_06 | 01, 05, 12 | 1–12 | 12 | 25.0% | PASS |
| PLOT_07 | 01, 05, 09 | 1–11 | 11 | 27.3% | PASS |
| PLOT_08 | 04, 07, 12 | 1–12 | 12 | 25.0% | PASS |
| PLOT_09 | 03, 10, 13 | 1–13 | 13 | 23.1% | PASS |
| PLOT_10 | 03, 07, 10 | 1–13 | 13 | 23.1% | PASS |
| PLOT_11 | 04, 07, 09 | 1–12 | 12 | 25.0% | PASS |
| PLOT_12 | 02, 04, 12 | 1–12 | 12 | 25.0% | PASS |

Headers are JSON arrays in column order; `null` denotes an empty header cell.
Missing values are blank cells in the rectangular data region, including unused plant positions; they are not classified as corruptions.
Formula cells are checked using their cached Excel values. The standalone dimension units footnote is excluded; other data rows are audited.
Non-plot sheets, if present, are inventoried but not assessed for numeric data.

### Pepper_Farm_Random_Plant_Dimension.xlsx

Sheet names: `["PLOT_01", "PLOT_02", "PLOT_03", "PLOT_04", "PLOT_05", "PLOT_06", "PLOT_07", "PLOT_08", "PLOT_09", "PLOT_10", "PLOT_11", "PLOT_12"]`

#### PLOT_01

- Dimensions: 15 rows × 13 columns.
- Data region: rows 4–15, all 13 columns (excluding listed footnotes).
- Raw header row 1: `[null, null, null, "PLOT NO:", null, 1, null, null, null, null, null, null, null]`
- Raw header row 2: `[null, "COL NO:  06", null, null, null, "COL NO: 10", null, null, null, "COL NO: 13", null, null, null]`
- Raw header row 3: `["No", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW"]`
- Sample raw data rows: `[{"row": 4, "cells": [1, 26, 46, 51, 39, 23, 25, 32, 35, 25, 26, 35, 47]}, {"row": 5, "cells": ["=1+A4", 25, 30, 40, 45, 27, 38, 52, 64, 26, 35, 51, 48]}, {"row": 6, "cells": ["=1+A5", 27, 38, 33, 40, 24, 20, 44, 53, 27, 25, 39, 40]}, {"row": 7, "cells": ["=1+A6", 24, 28, 35, 37, 23, 19, 39, 39, 29, 27, 30, 46]}, {"row": 8, "cells": ["=1+A7", 24, 36, 36, 38, 21, 35, 45, 49, 28, 21, 41, 54]}]`
- Excluded footnotes: `[{"row": 15, "text": "All readings are in cm"}]`
- Missing cells (8): `["F14", "G14", "H14", "I14", "J14", "K14", "L14", "M14"]`
- Non-numeric cells (0): `[]`

#### PLOT_02

- Dimensions: 14 rows × 13 columns.
- Data region: rows 4–14, all 13 columns (excluding listed footnotes).
- Raw header row 1: `[null, null, null, "PLOT NO:", null, 2, null, null, null, null, null, null, null]`
- Raw header row 2: `[null, "COL NO:  03", null, null, null, "COL NO: 07", null, null, null, "COL NO: 10", null, null, null]`
- Raw header row 3: `["No", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW"]`
- Sample raw data rows: `[{"row": 4, "cells": [1, 26, 44, 67, 63, 28, 44, 74, 75, 28, 47, 78, 71]}, {"row": 5, "cells": ["=1+A4", 28, 41, 47, 50, 27, 24, 38, 36, 26, 37, 77, 73]}, {"row": 6, "cells": ["=1+A5", 27, 49, 83, 75, 27, 25, 40, 47, 26, 46, 60, 52]}, {"row": 7, "cells": ["=1+A6", 25, 37, 41, 63, 27, 30, 48, 61, 25, 42, 62, 58]}, {"row": 8, "cells": ["=1+A7", 26, 40, 71, 66, 27, 50, 53, 54, 27, 48, 65, 66]}]`
- Excluded footnotes: `[{"row": 14, "text": "All readings are in cm"}]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_03

- Dimensions: 14 rows × 13 columns.
- Data region: rows 4–14, all 13 columns (excluding listed footnotes).
- Raw header row 1: `[null, null, null, "PLOT NO:", null, 3, null, null, null, null, null, null, null]`
- Raw header row 2: `[null, "COL NO:  02", null, null, null, "COL NO: 05", null, null, null, "COL NO: 08", null, null, null]`
- Raw header row 3: `["NO", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW"]`
- Sample raw data rows: `[{"row": 4, "cells": [1, 24, 50, 77, 60, 26, 33, 41, 49, 23, 48, 70, 65]}, {"row": 5, "cells": ["=1+A4", 24, 25, 43, 28, 26, 50, 52, 63, 22, 57, 66, 62]}, {"row": 6, "cells": ["=1+A5", 25, 20, 22, 32, 23, 40, 47, 47, 24, 30, 60, 61]}, {"row": 7, "cells": ["=1+A6", 26, 35, 51, 58, 27, 47, 48, 51, 26, 42, 60, 56]}, {"row": 8, "cells": ["=1+A7", 24, 36, 54, 52, 26, 51, 70, 65, 27, 32, 33, 32]}]`
- Excluded footnotes: `[{"row": 14, "text": "All readings are in cm"}]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_04

- Dimensions: 14 rows × 13 columns.
- Data region: rows 4–14, all 13 columns (excluding listed footnotes).
- Raw header row 1: `[null, null, null, "PLOT NO:", null, 4, null, null, null, null, null, null, null]`
- Raw header row 2: `[null, "COL NO:  03", null, null, null, "COL NO: 04", null, null, null, "COL NO: 07", null, null, null]`
- Raw header row 3: `["NO", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW"]`
- Sample raw data rows: `[{"row": 4, "cells": [1, 25, 44, 50, 44, 20, 34, 40, 50, 20, 30, 26, 30]}, {"row": 5, "cells": ["=1+A4", 23, 48, 30, 30, 20, 24, 40, 36, 26, 26, 40, 26]}, {"row": 6, "cells": ["=1+A5", 24, 39, 50, 40, 20, 20, 20, 20, 20, 34, 40, 40]}, {"row": 7, "cells": ["=1+A6", 21, 40, 47, 50, 20, 23, 22, 30, 20, 38, 50, 50]}, {"row": 8, "cells": ["=1+A7", 20, 38, 50, 50, 18, 15, 24, 26, 20, 40, 60, 50]}]`
- Excluded footnotes: `[{"row": 14, "text": "All readings are in cm"}]`
- Missing cells (4): `["F13", "G13", "H13", "I13"]`
- Non-numeric cells (0): `[]`

#### PLOT_05

- Dimensions: 14 rows × 13 columns.
- Data region: rows 4–14, all 13 columns (excluding listed footnotes).
- Raw header row 1: `[null, null, null, "PLOT NO:", null, 5, null, null, null, null, null, null, null]`
- Raw header row 2: `[null, "COL NO:  02", null, null, null, "COL NO: 03", null, null, null, "COL NO: 08", null, null, null]`
- Raw header row 3: `["NO", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW"]`
- Sample raw data rows: `[{"row": 4, "cells": [1, 19, 39, 43, 47, 25, 35, 60, 66, 26, 39, 48, 55]}, {"row": 5, "cells": ["=1+A4", 20, 43, 49, 52, 24, 45, 54, 56, 27, 57, 76, 75]}, {"row": 6, "cells": ["=1+A5", 24, 33, 52, 46, 27, 42, 36, 42, 26, 45, 72, 68]}, {"row": 7, "cells": ["=1+A6", 23, 38, 54, 46, 26, 53, 67, 60, 25, 60, 60, 75]}, {"row": 8, "cells": ["=1+A7", 21, 36, 61, 61, 26, 55, 54, 50, 26, 46, 75, 68]}]`
- Excluded footnotes: `[{"row": 14, "text": "All readings are in cm"}]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_06

- Dimensions: 14 rows × 13 columns.
- Data region: rows 4–14, all 13 columns (excluding listed footnotes).
- Raw header row 1: `[null, null, null, "PLOT NO:", null, 6, null, null, null, null, null, null, null]`
- Raw header row 2: `[null, "COL NO:  01", null, null, null, "COL NO: 05", null, null, null, "COL NO: 12", null, null, null]`
- Raw header row 3: `["NO", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW"]`
- Sample raw data rows: `[{"row": 4, "cells": [1, 25, 34, 52, 53, 26, 69, 59, 62, 24, 37, 57, 61]}, {"row": 5, "cells": ["=1+A4", 26, 47, 45, 51, 25, 30, 37, 28, 26, 38, 46, 50]}, {"row": 6, "cells": ["=1+A5", 27, 31, 53, 57, 29, 37, 43, 63, 26, 38, 52, 48]}, {"row": 7, "cells": ["=1+A6", 24, 34, 58, 56, 25, 42, 62, 68, 25, 28, 37, 33]}, {"row": 8, "cells": ["=1+A7", 26, 36, 66, 62, 24, 38, 40, 46, 29, 34, 55, 54]}]`
- Excluded footnotes: `[{"row": 14, "text": "All readings are in cm"}]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_07

- Dimensions: 14 rows × 13 columns.
- Data region: rows 4–14, all 13 columns (excluding listed footnotes).
- Raw header row 1: `[null, null, null, "PLOT NO:", null, 7, null, null, null, null, null, null, null]`
- Raw header row 2: `[null, "COL NO:  01", null, null, null, "COL NO: 05", null, null, null, "COL NO: 09", null, null, null]`
- Raw header row 3: `["NO", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW"]`
- Sample raw data rows: `[{"row": 4, "cells": [1, 25, 40, 59, 63, 25, 37, 55, 58, 22, 55, 64, 75]}, {"row": 5, "cells": ["=1+A4", 25, 31, 47, 48, 23, 30, 50, 57, 23, 46, 56, 59]}, {"row": 6, "cells": ["=1+A5", 24, 37, 51, 47, 25, 37, 51, 55, 22, 37, 83, 74]}, {"row": 7, "cells": ["=1+A6", 23, 37, 61, 62, 26, 43, 62, 61, 21, 56, 68, 68]}, {"row": 8, "cells": ["=1+A7", 22, 32, 32, 31, 25, 34, 42, 45, 20, 38, 72, 54]}]`
- Excluded footnotes: `[{"row": 14, "text": "All readings are in cm"}]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_08

- Dimensions: 14 rows × 13 columns.
- Data region: rows 4–14, all 13 columns (excluding listed footnotes).
- Raw header row 1: `[null, null, null, "PLOT NO:", null, 8, null, null, null, null, null, null, null]`
- Raw header row 2: `[null, "COL NO:  04", null, null, null, "COL NO: 07", null, null, null, "COL NO: 12", null, null, null]`
- Raw header row 3: `["NO", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW"]`
- Sample raw data rows: `[{"row": 4, "cells": [1, 22, 35, 47, 47, 19, 50, 48, 60, 20, 23, 30, 40]}, {"row": 5, "cells": ["=1+A4", 20, 31, 37, 40, 18, 40, 70, 70, 29, 40, 50, 43]}, {"row": 6, "cells": ["=1+A5", 17, 50, 92, 64, 19, 50, 50, 50, 26, 33, 60, 50]}, {"row": 7, "cells": ["=1+A6", 18, 33, 60, 40, 20, 40, 70, 70, 25, 50, 60, 60]}, {"row": 8, "cells": ["=1+A7", 16, 30, 50, 70, 24, 44, 50, 60, 29, 37, 70, 57]}]`
- Excluded footnotes: `[{"row": 14, "text": "All readings are in cm"}]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_09

- Dimensions: 14 rows × 13 columns.
- Data region: rows 4–14, all 13 columns (excluding listed footnotes).
- Raw header row 1: `[null, null, null, "PLOT NO:", null, 9, null, null, null, null, null, null, null]`
- Raw header row 2: `[null, "COL NO:  03", null, null, null, "COL NO: 10", null, null, null, "COL NO: 13", null, null, null]`
- Raw header row 3: `["NO", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW"]`
- Sample raw data rows: `[{"row": 4, "cells": [1, 24, 25, 31, 43, 26, 20, 44, 45, 22, 38, 56, 49]}, {"row": 5, "cells": ["=1+A4", 24, 32, 39, 39, 29, 25, 44, 37, 26, 28, 31, 39]}, {"row": 6, "cells": ["=1+A5", 25, 26, 30, 55, 24, 21, 30, 31, 22, 33, 40, 38]}, {"row": 7, "cells": ["=1+A6", 24, 37, 42, 33, 28, 18, 34, 30, 24, 33, 37, 35]}, {"row": 8, "cells": ["=1+A7", 27, 23, 39, 36, 25, 21, 33, 33, 22, 20, 22, 23]}]`
- Excluded footnotes: `[{"row": 14, "text": "All readings are in cm"}]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_10

- Dimensions: 14 rows × 13 columns.
- Data region: rows 4–14, all 13 columns (excluding listed footnotes).
- Raw header row 1: `[null, null, null, "PLOT NO:", null, 10, null, null, null, null, null, null, null]`
- Raw header row 2: `[null, "COL NO:  03", null, null, null, "COL NO: 07", null, null, null, "COL NO: 10", null, null, null]`
- Raw header row 3: `["NO", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW"]`
- Sample raw data rows: `[{"row": 4, "cells": [1, 23, 39, 61, 58, 29, 29, 55, 43, 26, 34, 55, 45]}, {"row": 5, "cells": ["=1+A4", 22, 32, 53, 54, 28, 38, 62, 47, 24, 35, 48, 61]}, {"row": 6, "cells": ["=1+A5", 22, 30, 49, 55, 27, 42, 62, 60, 25, 32, 61, 56]}, {"row": 7, "cells": ["=1+A6", 23, 30, 47, 50, 28, 40, 63, 60, 24, 35, 66, 64]}, {"row": 8, "cells": ["=1+A7", 25, 28, 40, 54, 28, 32, 75, 74, 26, 32, 54, 50]}]`
- Excluded footnotes: `[{"row": 14, "text": "All readings are in cm"}]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_11

- Dimensions: 14 rows × 13 columns.
- Data region: rows 4–14, all 13 columns (excluding listed footnotes).
- Raw header row 1: `[null, null, null, "PLOT NO:", null, 11, null, null, null, null, null, null, null]`
- Raw header row 2: `[null, "COL NO:  04", null, null, null, "COL NO: 07", null, null, null, "COL NO: 09", null, null, null]`
- Raw header row 3: `["NO", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW"]`
- Sample raw data rows: `[{"row": 4, "cells": [1, 24, 41, 58, 67, 28, 38, 54, 44, 25, 34, 40, 54]}, {"row": 5, "cells": ["=1+A4", 25, 30, 52, 42, 23, 27, 49, 42, 24, 40, 55, 46]}, {"row": 6, "cells": ["=1+A5", 26, 40, 54, 50, 26, 23, 37, 39, 25, 43, 59, 52]}, {"row": 7, "cells": ["=1+A6", 23, 43, 66, 70, 25, 30, 50, 47, 24, 33, 58, 59]}, {"row": 8, "cells": ["=1+A7", 22, 41, 62, 54, 26, 31, 44, 40, 26, 38, 60, 67]}]`
- Excluded footnotes: `[{"row": 14, "text": "All readings are in cm"}]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_12

- Dimensions: 14 rows × 13 columns.
- Data region: rows 4–14, all 13 columns (excluding listed footnotes).
- Raw header row 1: `[null, null, null, "PLOT NO:", null, 12, null, null, null, null, null, null, null]`
- Raw header row 2: `[null, "COL NO:  02", null, null, null, "COL NO: 04", null, null, null, "COL NO: 12", null, null, null]`
- Raw header row 3: `["NO", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW", "RH", "PH", "VW", "HW"]`
- Sample raw data rows: `[{"row": 4, "cells": [1, 20, 40, 50, 50, 20, 42, 77, 55, 20, 36, 50, 50]}, {"row": 5, "cells": ["=1+A4", 18, 28, 36, 40, 18, 40, 46, 49, 10, 35, 40, 40]}, {"row": 6, "cells": ["=1+A5", 19, 24, 30, 35, 18, 48, 50, 44, 10, 39, 50, 50]}, {"row": 7, "cells": ["=1+A6", 23, 26, 40, 40, 23, 38, 48, 50, 19, 37, 36, 50]}, {"row": 8, "cells": ["=1+A7", 18, 36, 40, 57, null, null, null, null, 22, 40, 47, 50]}]`
- Excluded footnotes: `[{"row": 14, "text": "All readings are in cm"}]`
- Missing cells (8): `["F8", "G8", "H8", "I8", "J13", "K13", "L13", "M13"]`
- Non-numeric cells (0): `[]`

### PEPPER_FARM_HARVEST_01.xlsx

Sheet names: `["PLOT_09", "PLOT_03", "PLOT_06", "PLOT_05", "PLOT_04", "PLOT_12", "PLOT_01", "PLOT_02", "PLOT_11", "PLOT_08", "PLOT_07", "PLOT_10"]`

#### PLOT_09

- Dimensions: 14 rows × 4 columns.
- Data region: rows 2–14, all 4 columns (excluding listed footnotes).
- Raw header row 1: `["Col NO", "PLANT COUNT", "FRUIT COUNT ", "TOTAL WEIGHT"]`
- Sample raw data rows: `[{"row": 2, "cells": [1, 46, 200, 1250]}, {"row": 3, "cells": [2, 44, 240, 1555]}, {"row": 4, "cells": [3, 44, 200, 1845]}, {"row": 5, "cells": [4, 45, 400, 2520]}, {"row": 6, "cells": [5, 41, 300, 1785]}]`
- Excluded footnotes: `[]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_03

- Dimensions: 12 rows × 4 columns.
- Data region: rows 2–12, all 4 columns (excluding listed footnotes).
- Raw header row 1: `["Col NO", "PLANT COUNT", "FRUIT COUNT ", "TOTAL WEIGHT"]`
- Sample raw data rows: `[{"row": 2, "cells": [1, 44, 416, 3990]}, {"row": 3, "cells": [2, 43, 350, 2905]}, {"row": 4, "cells": [3, 45, 420, 3429]}, {"row": 5, "cells": [4, 43, 480, 4005]}, {"row": 6, "cells": [5, 43, 440, 3230]}]`
- Excluded footnotes: `[]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_06

- Dimensions: 13 rows × 4 columns.
- Data region: rows 2–13, all 4 columns (excluding listed footnotes).
- Raw header row 1: `["Col NO", "PLANT COUNT", "FRUIT COUNT ", "TOTAL WEIGHT"]`
- Sample raw data rows: `[{"row": 2, "cells": [1, 42, 255, 1585]}, {"row": 3, "cells": [2, 43, 614, 4230]}, {"row": 4, "cells": [3, 45, 620, 4745]}, {"row": 5, "cells": [4, 43, 785, 5680]}, {"row": 6, "cells": [5, 43, 695, 4916]}]`
- Excluded footnotes: `[]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_05

- Dimensions: 14 rows × 4 columns.
- Data region: rows 2–14, all 4 columns (excluding listed footnotes).
- Raw header row 1: `["Col NO", "PLANT COUNT", "FRUIT COUNT ", "TOTAL WEIGHT"]`
- Sample raw data rows: `[{"row": 2, "cells": [1, 44, 690, 5212]}, {"row": 3, "cells": [2, 43, 875, 5870]}, {"row": 4, "cells": [3, 43, 1395, 9930]}, {"row": 5, "cells": [4, 44, 1075, 8770]}, {"row": 6, "cells": [5, 44, 330, 3020]}]`
- Excluded footnotes: `[]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_04

- Dimensions: 12 rows × 4 columns.
- Data region: rows 2–12, all 4 columns (excluding listed footnotes).
- Raw header row 1: `["Col NO", "PLANT COUNT", "FRUIT COUNT ", "TOTAL WEIGHT"]`
- Sample raw data rows: `[{"row": 2, "cells": [1, 43, 170, 1060]}, {"row": 3, "cells": [2, 41, 215, 1585]}, {"row": 4, "cells": [3, 44, 177, 1570]}, {"row": 5, "cells": [4, 42, 132, 660]}, {"row": 6, "cells": [5, 42, 200, 1435]}]`
- Excluded footnotes: `[]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_12

- Dimensions: 13 rows × 4 columns.
- Data region: rows 2–13, all 4 columns (excluding listed footnotes).
- Raw header row 1: `["Col NO", "PLANT COUNT", "FRUIT COUNT ", "TOTAL WEIGHT"]`
- Sample raw data rows: `[{"row": 2, "cells": [1, 43, 130, 960]}, {"row": 3, "cells": [2, 39, 220, 1445]}, {"row": 4, "cells": [3, 43, 153, 1215]}, {"row": 5, "cells": [4, 45, 205, 1540]}, {"row": 6, "cells": [5, 41, 143, 945]}]`
- Excluded footnotes: `[]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_01

- Dimensions: 14 rows × 4 columns.
- Data region: rows 2–14, all 4 columns (excluding listed footnotes).
- Raw header row 1: `["Col NO", "PLANT COUNT", "FRUIT COUNT ", "TOTAL WEIGHT"]`
- Sample raw data rows: `[{"row": 2, "cells": [1, 40, 134, 940]}, {"row": 3, "cells": [2, 42, 68, 695]}, {"row": 4, "cells": [3, 46, 87, 725]}, {"row": 5, "cells": [4, 42, 93, 650]}, {"row": 6, "cells": [5, 43, 61, 455]}]`
- Excluded footnotes: `[]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_02

- Dimensions: 14 rows × 4 columns.
- Data region: rows 2–14, all 4 columns (excluding listed footnotes).
- Raw header row 1: `["Col NO", "PLANT COUNT", "FRUIT COUNT ", "TOTAL WEIGHT"]`
- Sample raw data rows: `[{"row": 2, "cells": [1, 45, 436, 4340]}, {"row": 3, "cells": [2, 45, 535, 4895]}, {"row": 4, "cells": [3, 45, 400, 3265]}, {"row": 5, "cells": [4, 45, 380, 3520]}, {"row": 6, "cells": [5, 44, 350, 3275]}]`
- Excluded footnotes: `[]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_11

- Dimensions: 13 rows × 4 columns.
- Data region: rows 2–13, all 4 columns (excluding listed footnotes).
- Raw header row 1: `["Col NO", "PLANT COUNT", "FRUIT COUNT ", "TOTAL WEIGHT"]`
- Sample raw data rows: `[{"row": 2, "cells": [1, 45, 370, 2555]}, {"row": 3, "cells": [2, 43, 495, 4320]}, {"row": 4, "cells": [3, 41, 496, 4625]}, {"row": 5, "cells": [4, 44, 351, 3810]}, {"row": 6, "cells": [5, 45, 447, 3960]}]`
- Excluded footnotes: `[]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_08

- Dimensions: 13 rows × 4 columns.
- Data region: rows 2–13, all 4 columns (excluding listed footnotes).
- Raw header row 1: `["Col NO", "PLANT COUNT", "FRUIT COUNT ", "TOTAL WEIGHT"]`
- Sample raw data rows: `[{"row": 2, "cells": [1, 43, 252, 1490]}, {"row": 3, "cells": [2, 39, 229, 1830]}, {"row": 4, "cells": [3, 41, 120, 1085]}, {"row": 5, "cells": [4, 41, 213, 1745]}, {"row": 6, "cells": [5, 42, 175, 1425]}]`
- Excluded footnotes: `[]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_07

- Dimensions: 12 rows × 4 columns.
- Data region: rows 2–12, all 4 columns (excluding listed footnotes).
- Raw header row 1: `["Col NO", "PLANT COUNT", "FRUIT COUNT ", "TOTAL WEIGHT"]`
- Sample raw data rows: `[{"row": 2, "cells": [1, 44, 549, 4880]}, {"row": 3, "cells": [2, 43, 693, 6020]}, {"row": 4, "cells": [3, 42, 591, 5010]}, {"row": 5, "cells": [4, 39, 717, 5430]}, {"row": 6, "cells": [5, 43, 495, 3520]}]`
- Excluded footnotes: `[]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`

#### PLOT_10

- Dimensions: 14 rows × 4 columns.
- Data region: rows 2–14, all 4 columns (excluding listed footnotes).
- Raw header row 1: `["Col NO", "PLANT COUNT", "FRUIT COUNT ", "TOTAL WEIGHT"]`
- Sample raw data rows: `[{"row": 2, "cells": [1, 44, 330, 2910]}, {"row": 3, "cells": [2, 45, 446, 4340]}, {"row": 4, "cells": [3, 43, 366, 3245]}, {"row": 5, "cells": [4, 44, 206, 1988]}, {"row": 6, "cells": [5, 44, 388, 3540]}]`
- Excluded footnotes: `[]`
- Missing cells (0): `[]`
- Non-numeric cells (0): `[]`
