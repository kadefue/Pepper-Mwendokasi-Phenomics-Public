#!/usr/bin/env python3
"""Ingest the study workbooks and enforce the Stage 01 quality gates."""

import json
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.stats import chi2


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CLEAN = ROOT / "artifacts" / "clean"
TABLES = ROOT / "artifacts" / "tables"
LOGS = ROOT / "artifacts" / "logs"
SEED = 42
PLOTS = [f"PLOT_{i:02d}" for i in range(1, 13)]
RAW_DIMENSIONS = ["Hs_cm", "Dc_cm", "VW_cm", "HW_cm"]
DISTRIBUTION_METRICS = ["Ac_cm2", "Htot_cm", "Vc_L"]
DIMENSION_METRICS = [
    "Hs_cm", "Dc_cm", "Htot_cm", "CR", "VW_cm", "HW_cm",
    "Ac_cm2", "Ac_m2", "Vc_L", "CAR", "VHR",
]
PLANT_COLUMNS = [
    "plant_uid", "plot_id", "row_sampled", "plant_in_row",
    *DIMENSION_METRICS, "is_Hs_outlier",
]
HARVEST_COLUMNS = [
    "plot_id", "row_no", "plant_count", "fruit_count", "total_weight_g",
    "fruits_per_plant", "weight_per_plant_g", "mean_fruit_weight_g",
]


def write_gate(gate):
    (LOGS / "01_gate.json").write_text(
        json.dumps(gate, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive_integer(value, context):
    require(not isinstance(value, bool) and isinstance(value, (int, float))
            and np.isfinite(value) and value > 0 and value == int(value),
            f"{context}: expected a positive integer, got {value!r}")
    return int(value)


def read_dimensions():
    workbook = load_workbook(DATA / "Pepper_Farm_Random_Plant_Dimension.xlsx", read_only=True, data_only=True)
    records = []
    try:
        require(set(workbook.sheetnames) >= set(PLOTS), "Dimension workbook is missing plot sheets")
        for plot_id in PLOTS:
            sheet = workbook[plot_id]
            headers = [str(sheet.cell(3, col).value).strip().upper() for col in range(1, 14)]
            require(headers == ["NO"] + ["RH", "PH", "VW", "HW"] * 3,
                    f"{plot_id}: unexpected dimension headers: {headers}")
            row_ids = []
            for col in (2, 6, 10):
                header = sheet.cell(2, col).value
                match = re.fullmatch(r"COL NO:\s*(\d+)\s*", str(header))
                require(match is not None, f"{plot_id}: invalid sampled column label {header!r}")
                row_ids.append(positive_integer(int(match.group(1)), f"{plot_id} sampled column"))
            require(len(set(row_ids)) == 3, f"{plot_id}: duplicate sampled column labels")
            for cells in sheet.iter_rows(min_row=4, max_col=13, values_only=True):
                if cells[4] == "All readings are in cm" and sum(v is not None for v in cells) == 1:
                    continue
                if all(value is None for value in cells):
                    continue
                plant_no = positive_integer(cells[0], f"{plot_id} plant number")
                for group, row_id in enumerate(row_ids):
                    values = cells[1 + group * 4:5 + group * 4]
                    if all(value is None for value in values):
                        continue
                    require(all(value is not None for value in values),
                            f"{plot_id} sampled column {row_id}, plant {plant_no}: incomplete measurements")
                    require(all(not isinstance(value, bool) and isinstance(value, (float, int))
                                and np.isfinite(value) and value > 0 for value in values),
                            f"{plot_id} sampled column {row_id}, plant {plant_no}: invalid measurements {values}")
                    records.append({
                        "plant_uid": f"{plot_id}_R{row_id:02d}_P{plant_no:02d}",
                        "plot_id": plot_id,
                        "row_sampled": row_id,
                        "plant_in_row": plant_no,
                        **dict(zip(RAW_DIMENSIONS, values)),
                    })
    finally:
        workbook.close()
    plants = pd.DataFrame.from_records(records)
    require(not plants.empty, "No plant dimensions found")
    plants["Htot_cm"] = plants["Hs_cm"] + plants["Dc_cm"]
    plants["CR"] = plants["Dc_cm"] / plants["Htot_cm"]
    plants["Ac_cm2"] = np.pi / 4 * plants["VW_cm"] * plants["HW_cm"]
    plants["Ac_m2"] = plants["Ac_cm2"] / 10000
    plants["Vc_L"] = np.pi / 6 * plants["VW_cm"] * plants["HW_cm"] * plants["Dc_cm"] / 1000
    plants["CAR"] = plants["VW_cm"] / plants["HW_cm"]
    plants["VHR"] = plants["Dc_cm"] / np.sqrt(plants["VW_cm"] * plants["HW_cm"])
    plants["is_Hs_outlier"] = plants["Hs_cm"] > 45
    return plants[PLANT_COLUMNS].sort_values("plant_uid").reset_index(drop=True)


def read_harvest():
    workbook = load_workbook(DATA / "PEPPER_FARM_HARVEST_01.xlsx", read_only=True, data_only=True)
    records = []
    try:
        require(set(workbook.sheetnames) >= set(PLOTS), "Harvest workbook is missing plot sheets")
        for plot_id in PLOTS:
            sheet = workbook[plot_id]
            headers = [str(sheet.cell(1, c).value).strip().upper() for c in range(1, 5)]
            require(headers in (["COL NO", "PLANT COUNT", "FRUIT COUNT", "TOTAL WEIGHT"],
                                ["ROW NO", "PLANT COUNT", "FRUIT COUNT", "TOTAL WEIGHT"]),
                    f"{plot_id}: unexpected harvest headers: {headers}")
            for values in sheet.iter_rows(min_row=2, max_col=4, values_only=True):
                if all(value is None for value in values):
                    continue
                require(all(value is not None for value in values), f"{plot_id}: incomplete harvest record {values}")
                row_no = positive_integer(values[0], f"{plot_id} harvest row")
                plant_count = positive_integer(values[1], f"{plot_id} row {row_no} plant count")
                fruit_count = positive_integer(values[2], f"{plot_id} row {row_no} fruit count")
                weight = values[3]
                require(not isinstance(weight, bool) and isinstance(weight, (int, float))
                        and np.isfinite(weight) and weight > 0,
                        f"{plot_id} row {row_no}: invalid total weight {weight!r}")
                records.append({
                    "plot_id": plot_id, "row_no": row_no,
                    "plant_count": plant_count, "fruit_count": fruit_count, "total_weight_g": weight,
                    "fruits_per_plant": fruit_count / plant_count,
                    "weight_per_plant_g": weight / plant_count,
                    "mean_fruit_weight_g": weight / fruit_count,
                })
    finally:
        workbook.close()
    harvest = pd.DataFrame.from_records(records, columns=HARVEST_COLUMNS)
    require(not harvest.empty, "No harvest rows found")
    return harvest.sort_values(["plot_id", "row_no"]).reset_index(drop=True)


def heaping_record(values, dataset, population, plot_id, variable, multiple):
    n = len(values)
    require(n > 0, f"Empty heaping group: {population}/{plot_id}/{variable}")
    count = int((values % multiple == 0).sum())
    probability = 1 / multiple
    expected = n * probability
    statistic = (count - expected) ** 2 / expected + (
        (n - count) - (n - expected)
    ) ** 2 / (n - expected)
    return {
        "audit_type": "heaping", "dataset": dataset, "population": population,
        "plot_id": plot_id, "variable": variable, "multiple": multiple,
        "n": n, "count": count, "percent": 100 * count / n,
        "expected_percent": 100 * probability, "chi_square": statistic,
        "p_value": chi2.sf(statistic, 1),
        "expected_count_lt_5": min(expected, n - expected) < 5,
    }


def qc_audit(plants, harvest):
    records = []
    for population, frame in (
        ("primary", plants.loc[~plants["is_Hs_outlier"]]),
        ("sensitivity", plants),
    ):
        for plot_id, group in [("ALL", frame), *frame.groupby("plot_id", sort=True)]:
            for variable in RAW_DIMENSIONS:
                for multiple in (5, 10):
                    records.append(heaping_record(group[variable], "dimensions", population, plot_id, variable, multiple))
    for plot_id, group in [("ALL", harvest), *harvest.groupby("plot_id", sort=True)]:
        for multiple in (5, 10):
            records.append(heaping_record(group["fruit_count"], "harvest", "census", plot_id, "fruit_count", multiple))
    for row in harvest.itertuples(index=False):
        if row.mean_fruit_weight_g < 4.5 or row.mean_fruit_weight_g > 12.0:
            records.append({
                "audit_type": "extreme_mean_fruit_weight", "dataset": "harvest",
                "population": "census", "plot_id": row.plot_id, "variable": "mean_fruit_weight_g",
                "row_no": row.row_no, "value": row.mean_fruit_weight_g,
                "flag": "below_4.5" if row.mean_fruit_weight_g < 4.5 else "above_12.0",
            })
    for row in plants.loc[plants["is_Hs_outlier"]].itertuples(index=False):
        records.append({
            "audit_type": "Hs_outlier", "dataset": "dimensions", "population": "sensitivity",
            "plot_id": row.plot_id, "variable": "Hs_cm", "plant_uid": row.plant_uid,
            "value": row.Hs_cm, "flag": "above_45_cm",
        })
    columns = [
        "audit_type", "dataset", "population", "plot_id", "variable", "multiple", "n",
        "count", "percent", "expected_percent", "chi_square", "p_value", "expected_count_lt_5",
        "row_no", "plant_uid", "value", "flag",
    ]
    return pd.DataFrame.from_records(records, columns=columns)


def plot_summary(plants, harvest):
    dimensions = plants.groupby("plot_id", as_index=False).agg(
        n_sampled_plants=("plant_uid", "size"),
        **{f"mean_{column}": (column, "mean") for column in DIMENSION_METRICS},
    )
    grouped = plants.groupby("plot_id")
    for column in DISTRIBUTION_METRICS:
        values = grouped[column]
        statistics = pd.DataFrame({
            f"median_{column}": values.median(),
            f"sd_{column}": values.std(),
            f"iqr_{column}": values.quantile(0.75) - values.quantile(0.25),
            f"cv_pct_{column}": 100 * values.std() / values.mean(),
            f"p75_{column}": values.quantile(0.75),
            f"p90_{column}": values.quantile(0.90),
            f"skewness_{column}": values.skew(),
        }).reset_index()
        dimensions = dimensions.merge(statistics, on="plot_id", validate="one_to_one")
    totals = harvest.groupby("plot_id", as_index=False).agg(
        n_harvest_rows=("row_no", "size"),
        total_plants=("plant_count", "sum"),
        total_fruits=("fruit_count", "sum"),
        total_weight_g=("total_weight_g", "sum"),
    )
    totals["n_rows"] = totals["n_harvest_rows"]
    row_yield = harvest.groupby("plot_id")["weight_per_plant_g"]
    row_cv = (100 * row_yield.std() / row_yield.mean()).rename("row_wpp_CV_%").reset_index()
    totals = totals.merge(row_cv, on="plot_id", validate="one_to_one")
    totals["fruits_per_plant"] = totals["total_fruits"] / totals["total_plants"]
    totals["weight_per_plant_g"] = totals["total_weight_g"] / totals["total_plants"]
    totals["mean_fruit_weight_g"] = totals["total_weight_g"] / totals["total_fruits"]
    return dimensions.merge(totals, on="plot_id", how="outer", validate="one_to_one", indicator=True)


def data_dictionary():
    descriptions = {
        "plant_uid": "Unique plot, sampled column and plant identifier",
        "plot_id": "Normalized plot sheet identifier; annotations excluded",
        "row_sampled": "Dimension workbook COL NO; orientation relative to harvest ROW NO is unverified",
        "plant_in_row": "Plant number within sampled dimension column",
        "Hs_cm": "RH: clear stem height below canopy (cm)",
        "Dc_cm": "PH: vertical canopy depth (cm)",
        "Htot_cm": "Total plant height, Hs_cm + Dc_cm (cm)",
        "CR": "Crown ratio, Dc_cm / Htot_cm",
        "VW_cm": "VW: first perpendicular horizontal canopy diameter (cm)",
        "HW_cm": "HW: second perpendicular horizontal canopy diameter (cm)",
        "Ac_cm2": "Projected elliptical canopy area, pi * VW_cm * HW_cm / 4 (cm^2)",
        "Ac_m2": "Projected canopy area (m^2)",
        "Vc_L": "Ellipsoidal canopy volume, pi * VW_cm * HW_cm * Dc_cm / 6000 (L)",
        "CAR": "Horizontal canopy aspect ratio, VW_cm / HW_cm",
        "VHR": "Vertical-to-horizontal compactness, Dc_cm / sqrt(VW_cm * HW_cm)",
        "is_Hs_outlier": "True when Hs_cm > 45",
        "row_no": "Harvest workbook ROW NO; orientation relative to dimension COL NO is unverified",
        "plant_count": "Census plants in harvested row",
        "fruit_count": "Fruits harvested from row",
        "total_weight_g": "Total harvested fruit weight (g)",
        "fruits_per_plant": "Total fruit count divided by total plant count",
        "weight_per_plant_g": "Total fruit weight divided by total plant count (g/plant)",
        "mean_fruit_weight_g": "Total fruit weight divided by total fruit count (g/fruit)",
        "n_sampled_plants": "Number of sampled dimension plants in plot",
        "n_harvest_rows": "Number of harvested census rows in plot",
        "n_rows": "Number of harvested census rows in plot; same as n_harvest_rows",
        "total_plants": "Sum of census plant counts in plot",
        "total_fruits": "Sum of fruit counts in plot",
        "row_wpp_CV_%": "100 times sample SD divided by arithmetic mean of row-level weight per plant; harvest-derived outcome, not a pre-harvest predictor",
    }
    for name in DIMENSION_METRICS:
        descriptions[f"mean_{name}"] = f"Arithmetic mean across sampled plot plants: {descriptions[name]}"
    statistics = {
        "median": "Median",
        "sd": "Sample standard deviation (ddof=1)",
        "iqr": "Interquartile range (75th minus 25th percentile)",
        "cv_pct": "100 times sample standard deviation divided by arithmetic mean",
        "p75": "75th percentile, linear interpolation",
        "p90": "90th percentile, linear interpolation",
        "skewness": "Bias-corrected Fisher-Pearson sample skewness",
    }
    for name in DISTRIBUTION_METRICS:
        for statistic, description in statistics.items():
            descriptions[f"{statistic}_{name}"] = f"{description} across sampled plot plants: {descriptions[name]}"
    return pd.DataFrame([{"column": name, "description": text} for name, text in descriptions.items()])


def main():
    for path in (CLEAN, TABLES, LOGS):
        path.mkdir(parents=True, exist_ok=True)
    gate = {"stage": "01", "passed": False, "checks": {}, "seed": SEED}
    write_gate(gate)
    try:
        prior = json.loads((LOGS / "00_gate.json").read_text(encoding="utf-8"))
        require(prior.get("stage") == "00" and prior.get("passed") is True,
                "Stage 00 gate is missing or not passed")
        gate["checks"]["stage_00"] = {"passed": True, "actual": "passed"}
        plants = read_dimensions()
        harvest = read_harvest()
        primary = plants.loc[~plants["is_Hs_outlier"]].copy()
        checks = gate["checks"]

        def check(name, passed, actual, expected):
            checks[name] = {"passed": bool(passed), "actual": actual, "expected": expected}

        for name, actual, expected in (
            ("plant_count_all", len(plants), 358),
            ("plant_count_primary", len(primary), 357),
            ("Hs_outlier_count", int(plants["is_Hs_outlier"].sum()), 1),
            ("harvest_row_count", len(harvest), 146),
            ("harvest_plant_total", int(harvest["plant_count"].sum()), 6339),
            ("harvest_fruit_total", int(harvest["fruit_count"].sum()), 47040),
            ("harvest_weight_g_total", float(harvest["total_weight_g"].sum()), 374628),
        ):
            check(name, actual == expected, actual, expected)
        outliers = plants.loc[plants["is_Hs_outlier"], ["plant_uid", "Hs_cm"]].to_dict("records")
        check("expected_outlier", outliers == [{"plant_uid": "PLOT_06_R01_P06", "Hs_cm": 55}],
              outliers, [{"plant_uid": "PLOT_06_R01_P06", "Hs_cm": 55}])
        for label, frame, columns in (
            ("plant_core_finite", plants, ["row_sampled", "plant_in_row", *DIMENSION_METRICS]),
            ("harvest_core_finite", harvest, HARVEST_COLUMNS[1:]),
        ):
            invalid = int((~np.isfinite(frame[columns].to_numpy(dtype=float))).sum())
            check(label, invalid == 0, invalid, 0)
        height_invalid = int((plants["Htot_cm"] <= plants["Hs_cm"]).sum())
        cr_invalid = int((~plants["CR"].between(0, 1, inclusive="neither")).sum())
        check("height_geometry", height_invalid == 0, height_invalid, 0)
        check("crown_ratio", cr_invalid == 0, cr_invalid, 0)
        check("plant_uid_unique", plants["plant_uid"].is_unique, int(plants["plant_uid"].duplicated().sum()), 0)
        check("harvest_row_unique", not harvest.duplicated(["plot_id", "row_no"]).any(),
              int(harvest.duplicated(["plot_id", "row_no"]).sum()), 0)
        summaries = {
            "plot_primary": plot_summary(primary, harvest),
            "plot_sensitivity": plot_summary(plants, harvest),
        }
        for name, summary in summaries.items():
            good = len(summary) == 12 and set(summary["plot_id"]) == set(PLOTS) and summary["_merge"].eq("both").all()
            check(f"{name}_plots", good, len(summary), 12)
            summaries[name] = summary.drop(columns="_merge")
        for name, frame in {
            "plants_all": plants, "plants_primary": primary,
            "harvest_rows": harvest, **summaries,
        }.items():
            missing = int(frame.isna().sum().sum())
            numeric = frame.select_dtypes(include="number")
            nonfinite = int((~np.isfinite(numeric.to_numpy(dtype=float))).sum())
            check(f"{name}_complete_finite", missing == 0 and nonfinite == 0,
                  {"missing": missing, "nonfinite": nonfinite}, {"missing": 0, "nonfinite": 0})
        failed = [name for name, result in checks.items() if not result["passed"]]
        require(not failed, f"Stage 01 gate checks failed: {', '.join(failed)}")
        audit = qc_audit(plants, harvest)
        dictionary = data_dictionary()
        datasets = {
            "plants_all": plants, "plants_primary": primary, "harvest_rows": harvest, **summaries,
        }
        for name, frame in datasets.items():
            frame.to_parquet(CLEAN / f"{name}.parquet", index=False)
        with pd.ExcelWriter(CLEAN / "mwendokasi_2023_clean.xlsx", engine="openpyxl") as writer:
            for name, frame in datasets.items():
                frame.to_excel(writer, sheet_name=name, index=False)
            dictionary.to_excel(writer, sheet_name="Data_Dictionary", index=False)
        audit.to_csv(TABLES / "table_01_qc_heaping_audit.csv", index=False)
        audit.to_csv(TABLES / "table_01_qc_audit.csv", index=False)
        extreme = audit.loc[audit["audit_type"] == "extreme_mean_fruit_weight"]
        report = [
            "# Stage 01 ingestion and QC",
            "",
            "Gate: PASS",
            "",
            f"- Dimension records: {len(plants)} all; {len(primary)} primary.",
            f"- Hs outlier: {outliers[0]['plant_uid']}, {outliers[0]['Hs_cm']} cm; retained in sensitivity only.",
            f"- Harvest: {len(harvest)} rows, {int(harvest['plant_count'].sum())} plants, "
            f"{int(harvest['fruit_count'].sum())} fruits, {harvest['total_weight_g'].sum():g} g.",
            f"- Plot summaries: {len(summaries['plot_primary'])} primary and {len(summaries['plot_sensitivity'])} sensitivity plots.",
            f"- Harvest rows with mean fruit weight <4.5 or >12.0 g: {len(extreme)}; "
            "individual flags and values are in the QC table.",
            "",
            "## Audit interpretation",
            "",
            "- Heaping is assessed for measured RH/Hs, PH/Dc, VW and HW, not derived geometry, "
            "both pooled and per plot, for primary and sensitivity populations. Harvest fruit counts "
            "are assessed pooled and per plot.",
            "- Each chi-square is a 1-df Pearson goodness-of-fit test of divisible versus not divisible "
            "against 20% (5) or 10% (10). Tests with an expected cell count below 5 are marked; "
            "their chi-square p-values are unreliable. Tests are unadjusted for multiplicity, and "
            "within-plot dependence can affect inference; results are descriptive screening, not proof of rounding.",
            "- Extreme fruit-weight thresholds flag row-level means, not individual fruit measurements.",
            "- Empty whole plant groups represent absent measurements; partially populated groups fail ingestion.",
            "- Plot header annotations are excluded. Dimension COL NO is retained as row_sampled, "
            "but its orientation relative to harvest ROW NO is unverified; no row-level linkage was made. "
            "Plot means and census totals are joined only by plot_id.",
            "- Plot harvest ratios are ratios of plot totals, not unweighted means of row ratios.",
            "- Canopy SD uses ddof=1; CV is 100 times sample SD divided by the mean. "
            "Percentiles use linear interpolation and skewness is bias-corrected Fisher-Pearson.",
            "- row_wpp_CV_% is the sample CV of the row-level weight-per-plant ratios, "
            "using their unweighted arithmetic mean; it is harvest-derived and must not be used "
            "as a pre-harvest predictor.",
            f"- Seed: {SEED}.",
            "",
        ]
        (LOGS / "01_qc_summary.md").write_text("\n".join(report), encoding="utf-8")
        gate["passed"] = True
        write_gate(gate)
        print(f"Stage 01 gate: PASS; {len(primary)}/{len(plants)} plants, {len(harvest)} harvest rows, 12 plots")
    except Exception as exc:
        gate["error"] = f"{type(exc).__name__}: {exc}"
        write_gate(gate)
        print(f"Stage 01 gate: FAIL: {gate['error']}", file=sys.stderr)
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
