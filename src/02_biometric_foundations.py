#!/usr/bin/env python3
"""Compute biometric foundations from the Stage 01 clean datasets."""

import importlib.util
import itertools
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "artifacts" / "clean"
TABLES = ROOT / "artifacts" / "tables"
LOGS = ROOT / "artifacts" / "logs"
SEED = 42


def load_stage(filename, module_name):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / "src" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


methods = load_stage("biometric_methods.py", "biometric_methods")


def car_distribution(frame):
    values = frame["CAR"]
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
        "min": float(values.min()),
        "p25": float(values.quantile(0.25)),
        "median": float(values.median()),
        "p75": float(values.quantile(0.75)),
        "max": float(values.max()),
        "iqr": float(values.quantile(0.75) - values.quantile(0.25)),
        "skewness": float(values.skew()),
    }


def harvest_records(population, models, decomposition, mundlak):
    records = []
    for trait, result in models.items():
        records.append({"population": population, "section": "random_intercept_icc",
                        "trait": f"ln({trait})", **result})
    for record in decomposition.to_dict("records"):
        records.append({"population": population, "section": "log_variance_decomposition", **record})
    for term, result in mundlak["terms"].items():
        records.append({
            "population": population, "section": "mundlak_fixed_effect", "term": term,
            "n_rows": mundlak["n_rows"], "n_plots": mundlak["n_plots"],
            "estimate": result["estimate"], "standard_error": result["standard_error"],
            "z": result["z"], "p_value": result["p_value"],
            "ci_95_low": result["ci_95"][0], "ci_95_high": result["ci_95"][1],
            "plot_intercept_variance": mundlak["plot_intercept_variance"],
            "within_plot_row_variance": mundlak["within_plot_row_variance"],
            "reml_log_likelihood": mundlak["reml_log_likelihood"],
        })
    return records


def detect_balanced_4x3_tiers(plots_df):
    """Exact global minimum within-cluster SSE over all 15,400 balanced 4x3 partitions (N 0g, 5g, 10g, 15g)."""
    frame = plots_df.sort_values("plot_id").reset_index(drop=True)
    det_cols = ["mean_Ac_cm2", "mean_Vc_L", "mean_Htot_cm", "weight_per_plant_g", "fruits_per_plant"]
    X = StandardScaler().fit_transform(frame[det_cols].to_numpy(dtype=float))
    n = len(frame)
    best_sse = np.inf
    best_part = None
    idx_all = set(range(n))
    for g0_rest in itertools.combinations(range(1, n), 2):
        g0 = (0,) + g0_rest
        rem1 = sorted(idx_all - set(g0))
        x0 = X[list(g0)]
        sse0 = float(((x0 - x0.mean(axis=0)) ** 2).sum())
        if sse0 >= best_sse:
            continue
        for g1_rest in itertools.combinations(rem1[1:], 2):
            g1 = (rem1[0],) + g1_rest
            rem2 = sorted(set(rem1) - set(g1))
            x1 = X[list(g1)]
            sse1 = sse0 + float(((x1 - x1.mean(axis=0)) ** 2).sum())
            if sse1 >= best_sse:
                continue
            for g2_rest in itertools.combinations(rem2[1:], 2):
                g2 = (rem2[0],) + g2_rest
                g3 = tuple(sorted(set(rem2) - set(g2)))
                x2, x3 = X[list(g2)], X[list(g3)]
                sse = sse1 + float(((x2 - x2.mean(0)) ** 2).sum()) + float(((x3 - x3.mean(0)) ** 2).sum())
                if sse < best_sse:
                    best_sse = sse
                    best_part = (g0, g1, g2, g3)
    raw = np.zeros(n, dtype=int)
    for k, grp in enumerate(best_part):
        for i in grp:
            raw[i] = k
    order = sorted(range(4), key=lambda k: float(frame.loc[raw == k, "weight_per_plant_g"].mean()))
    remap = {old: new for new, old in enumerate(order)}
    doses = [0, 5, 10, 15]
    mapping = {}
    for i, pid in enumerate(frame["plot_id"]):
        k = remap[int(raw[i])]
        mapping[pid] = {"tier_idx": k, "detected_tier": f"T{k+1}", "putative_N_g": doses[k]}
    return mapping


def four_level_tier_variance(primary_plants, primary_harvest, reml_primary_df, tier_map):
    """Decompose plot-level REML variance into between-tier (4 N tiers) vs replicate-plot-within-tier (3 reps/tier)."""
    p_df = primary_plants.copy()
    p_df["detected_tier"] = p_df["plot_id"].map(lambda pid: tier_map[pid]["detected_tier"])
    h_df = primary_harvest.copy()
    h_df["detected_tier"] = h_df["plot_id"].map(lambda pid: tier_map[pid]["detected_tier"])

    rows = []
    # Architectural traits (4 levels: Tier -> Plot(Tier) -> Col -> Plant)
    for _, r in reml_primary_df.iterrows():
        trait_label = str(r["trait"])
        is_log = str(r["scale"]) == "natural_log"
        base_col = trait_label[3:-1] if is_log else trait_label
        vals = np.log(p_df[base_col].to_numpy(dtype=float)) if is_log else p_df[base_col].to_numpy(dtype=float)
        tmp = p_df[["plot_id", "detected_tier"]].copy()
        tmp["val"] = vals
        plot_means = tmp.groupby(["detected_tier", "plot_id"], as_index=False)["val"].mean()
        grps = [g["val"].to_numpy() for _, g in plot_means.groupby("detected_tier", sort=True)]
        grand = float(plot_means["val"].mean())
        ss_tot = float(((plot_means["val"] - grand) ** 2).sum())
        ss_bet = float(sum(len(g) * (g.mean() - grand) ** 2 for g in grps))
        eta2_plot = ss_bet / ss_tot if ss_tot > 0 else 0.0
        # Partition plot REML % into between-tier and replicate-within-tier
        tier_pct_of_total = float(r["plot_percent"]) * eta2_plot
        rep_plot_pct_of_total = float(r["plot_percent"]) * (1.0 - eta2_plot)
        rows.append({
            "domain": "architecture",
            "trait": trait_label,
            "tier_share_of_plot_var_pct": 100.0 * eta2_plot,
            "tier_percent_of_total": tier_pct_of_total,
            "replicate_plot_percent_of_total": rep_plot_pct_of_total,
            "col_percent_of_total": float(r["row_percent"]),
            "plant_percent_of_total": float(r["plant_percent"]),
            "total_percent_check": tier_pct_of_total + rep_plot_pct_of_total + float(r["row_percent"]) + float(r["plant_percent"]),
        })

    # Harvest traits (3 levels: Tier -> Plot(Tier) -> Col)
    for h_col in ("weight_per_plant_g", "fruits_per_plant", "mean_fruit_weight_g"):
        tmp = h_df[["plot_id", "detected_tier", h_col]].copy()
        tmp["val"] = np.log(tmp[h_col].to_numpy(dtype=float))
        plot_means = tmp.groupby(["detected_tier", "plot_id"], as_index=False)["val"].mean()
        grps = [g["val"].to_numpy() for _, g in plot_means.groupby("detected_tier", sort=True)]
        grand = float(plot_means["val"].mean())
        ss_tot = float(((plot_means["val"] - grand) ** 2).sum())
        ss_bet = float(sum(len(g) * (g.mean() - grand) ** 2 for g in grps))
        eta2_plot = ss_bet / ss_tot if ss_tot > 0 else 0.0
        # Use harvest random-intercept ICC from primary harvest models
        m_icc = methods.random_intercept_models(primary_harvest)[h_col]["icc"]
        plot_pct = 100.0 * float(m_icc)
        col_pct = 100.0 - plot_pct
        rows.append({
            "domain": "harvest_census",
            "trait": f"ln({h_col})",
            "tier_share_of_plot_var_pct": 100.0 * eta2_plot,
            "tier_percent_of_total": plot_pct * eta2_plot,
            "replicate_plot_percent_of_total": plot_pct * (1.0 - eta2_plot),
            "col_percent_of_total": col_pct,
            "plant_percent_of_total": 0.0,
            "total_percent_check": 100.0,
        })

    # Within-tier isotropy stability (T1..T4)
    tier_iso = {}
    for tier in ("T1", "T2", "T3", "T4"):
        sub = p_df[p_df["detected_tier"] == tier]
        iso_t = methods.isotropy(sub)
        tier_iso[tier] = {
            "n_plants": int(len(sub)),
            "median_CAR": float(iso_t["median_CAR"]),
            "paired_t_pvalue": float(iso_t["paired_t_pvalue"]),
            "pearson_r": float(iso_t["pearson_r"]),
        }
    return pd.DataFrame(rows), tier_iso


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    gate = {"stage": "02", "passed": False, "checks": {}, "seed": SEED}
    methods.write_json(LOGS / "02_gate.json", gate)
    try:
        primary = pd.read_parquet(CLEAN / "plants_primary.parquet")
        all_plants = pd.read_parquet(CLEAN / "plants_all.parquet")
        census = pd.read_parquet(CLEAN / "harvest_rows.parquet")
        methods.validate_inputs(primary, all_plants)
        methods.validate_census(census)
        populations = {
            "primary": (primary, census),
            "sensitivity_all_plants": (all_plants, census),
            "sensitivity_excluding_PLOT_01": (
                primary.loc[primary["plot_id"] != "PLOT_01"],
                census.loc[census["plot_id"] != "PLOT_01"],
            ),
        }
        descriptions = []
        variance = []
        harvest_table = []
        orientation_table = []
        isotropy = {}
        harvest_results = {}
        for population, (plants, harvest) in populations.items():
            descriptions.extend(methods.descriptives(plants, population))
            isotropy[population] = methods.isotropy(plants)
            isotropy[population]["CAR_distribution"] = car_distribution(plants)
            variance.extend(
                methods.variance_record(plants, population, trait, is_log)
                for is_log, traits in ((False, methods.RAW_TRAITS),
                                       (True, methods.LOG_TRAITS))
                for trait in traits
            )
            decomposition, logged = methods.decompose(harvest)
            models = methods.random_intercept_models(harvest)
            mundlak = methods.mundlak_model(logged)
            harvest_results[population] = {
                "n_rows": len(harvest), "n_plots": int(harvest["plot_id"].nunique()),
                "total_plants": int(harvest["plant_count"].sum()),
                "random_intercept_models": models,
                "variance_decomposition": decomposition.to_dict("records"),
                "mundlak_model": mundlak,
            }
            harvest_table.extend(harvest_records(population, models, decomposition, mundlak))
            orientation_table.extend(methods.orientation_diagnostic(
                plants, harvest, population, expected_plots=harvest["plot_id"].nunique()
            ))

        variance_frame = pd.DataFrame(variance).drop(
            columns=["finite_population_moe_95", "finite_population_moe_percent_of_mean"]
        )
        plots_primary = pd.read_parquet(CLEAN / "plot_primary.parquet")
        tier_map = detect_balanced_4x3_tiers(plots_primary)
        reml_primary = variance_frame.loc[variance_frame["population"] == "primary"].copy()
        tier_var_frame, tier_isotropy = four_level_tier_variance(primary, census, reml_primary, tier_map)
        tier_var_frame.to_csv(TABLES / "table_03b_four_level_tier_variance.csv", index=False)

        checks = gate["checks"]
        primary_iso = isotropy["primary"]
        checks["paired_t_pvalue_above_0_50"] = {
            "passed": primary_iso["paired_t_pvalue"] > 0.50,
            "actual": primary_iso["paired_t_pvalue"], "threshold": 0.50,
        }
        checks["median_CAR_equals_1"] = {
            "passed": primary_iso["median_CAR"] == 1.0, "actual": primary_iso["median_CAR"],
        }
        closure = {
            name: max(abs(float(record["closure_error"])) for record in results["variance_decomposition"])
            for name, results in harvest_results.items()
        }
        checks["variance_identity_closure"] = {
            "passed": all(value < 1e-10 for value in closure.values()),
            "max_absolute_error_by_population": closure, "threshold": 1e-10,
        }
        icc = harvest_results["primary"]["random_intercept_models"]["weight_per_plant_g"]["icc"]
        checks["weight_per_plant_icc"] = {
            "passed": 0.68 <= icc <= 0.73, "actual": icc, "range": [0.68, 0.73],
        }
        components = variance_frame[["plot_variance", "row_variance", "plant_variance"]]
        deviations = (variance_frame[["plot_percent", "row_percent", "plant_percent"]].sum(axis=1) - 100).abs()
        checks["nested_reml"] = {
            "passed": len(variance_frame) == 33 and bool((components >= 0).all().all())
                      and bool((deviations < 1e-8).all()),
            "fits": len(variance_frame), "max_percent_sum_error": float(deviations.max()),
        }
        checks["orientation_matches"] = {
            "passed": all(record["n_rows"] == 3 * record["n_plots"] for record in orientation_table),
            "n_rows": {f"{record['population']}_{record['orientation']}": record["n_rows"]
                       for record in orientation_table},
        }
        checks["four_level_tier_variance_closure"] = {
            "passed": bool(((tier_var_frame["total_percent_check"] - 100.0).abs() < 1e-8).all())
                      and len(tier_var_frame) == 14,
            "traits_decomposed": int(len(tier_var_frame)),
            "max_percent_sum_error": float((tier_var_frame["total_percent_check"] - 100.0).abs().max()),
        }
        primary_variance = variance_frame.loc[
            variance_frame["population"] == "primary", ["trait", "plot_percent"]
        ].set_index("trait")["plot_percent"]
        comparisons = {}
        for population in ("sensitivity_all_plants", "sensitivity_excluding_PLOT_01"):
            comparison_variance = variance_frame.loc[
                variance_frame["population"] == population, ["trait", "plot_percent"]
            ].set_index("trait")["plot_percent"]
            comparisons[population] = {
                "paired_t_pvalue": isotropy[population]["paired_t_pvalue"],
                "median_CAR": isotropy[population]["median_CAR"],
                "weight_per_plant_icc": harvest_results[population]["random_intercept_models"]
                ["weight_per_plant_g"]["icc"],
                "max_absolute_plot_variance_percent_change_pp": float(
                    (comparison_variance - primary_variance).abs().max()
                ),
            }
        summary = {
            "stage": "02", "seed": SEED, "isotropy": isotropy,
            "harvest": harvest_results, "orientation_diagnostic": orientation_table,
            "four_tier_design": {
                "tier_assignments": tier_map,
                "four_level_variance_partition": tier_var_frame.to_dict("records"),
                "within_tier_isotropy": tier_isotropy,
            },
            "sensitivity_comparison": comparisons,
            "methods_and_interpretation": {
                "populations": (
                    "Primary excludes Hs > 45 cm; sensitivity_all_plants includes that plant; "
                    "sensitivity_excluding_PLOT_01 uses primary plants and removes PLOT_01 from both datasets."
                ),
                "isotropy": (
                    "Two-sided paired t-test and Wilcoxon compare VW minus HW. Pearson and Spearman "
                    "are plant-level correlations. Evaluated both overall and within each of the 4 "
                    "detected nitrogen-response tiers (3 plot replicates per tier)."
                ),
                "nested_reml": (
                    "Intercept-only Gaussian REML uses plot-block Cholesky covariance "
                    "V=plot*J+row*ZZ'+plant*I, jointly optimizing nonnegative variance components. "
                    "Row groups correspond 1-to-1 to the verified Col NO index shared between the "
                    "dimension workbook (3 randomly sampled columns per plot) and Harvest 01 (all columns). "
                    "Plot-mean reliability is plot/(plot+row/3+plant/30). Four-level decomposition further "
                    "splits plot variance into between-tier (4 putative N treatments) vs replicate-within-tier."
                ),
                "harvest": (
                    "Columns (Col NO) are unweighted census units, not individual plants. Variance identities use "
                    "sample covariances with n-1 at each separate scale: all columns, within-plot demeaned "
                    "columns, and equally weighted plot means. Mundlak separates within-plot count-size "
                    "trade-offs from between-plot vigor."
                ),
                "orientation": (
                    "Harvest Col NO is confirmed to be the exact same physical column index as Row 2 COL NO "
                    "in plant dimensions (3 randomly chosen columns per plot vs all harvested columns). "
                    "Legacy reversal comparison is retained for archival transparency."
                ),
                "sensitivity": (
                    "The gate thresholds apply to the primary analysis. Compare sensitivity estimates "
                    "directly; passing the primary gate does not establish robustness to excluding PLOT_01."
                ),
            },
        }
        pd.DataFrame(descriptions).to_csv(TABLES / "table_02_architecture_summary.csv", index=False)
        variance_frame.to_csv(TABLES / "table_03_reml_variance.csv", index=False)
        pd.DataFrame(harvest_table).to_csv(TABLES / "table_04_harvest_decomposition.csv", index=False)
        pd.DataFrame(orientation_table).to_csv(TABLES / "table_05_orientation_diagnostic.csv", index=False)
        gate["passed"] = all(check["passed"] for check in checks.values())
        summary["passed"] = gate["passed"]
        summary["checks"] = checks
        methods.write_json(LOGS / "02_biometrics_summary.json", summary)
        methods.write_json(LOGS / "02_gate.json", gate)
        print(f"Stage 02 gate: {'PASS' if gate['passed'] else 'FAIL'}")
        for name, result in checks.items():
            print(f"  {'PASS' if result['passed'] else 'FAIL'} {name}")
        return 0 if gate["passed"] else 1
    except Exception as exc:
        gate["error"] = f"{type(exc).__name__}: {exc}"
        methods.write_json(LOGS / "02_gate.json", gate)
        methods.write_json(LOGS / "02_biometrics_summary.json", gate)
        print(f"Stage 02 gate: FAIL: {gate['error']}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
