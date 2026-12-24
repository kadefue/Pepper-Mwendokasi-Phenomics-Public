#!/usr/bin/env python3
"""Benchmark plot-disjoint plant geometry prediction with nested group CV."""

import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "artifacts" / "clean"
MODELS = ROOT / "artifacts" / "models"
TABLES = ROOT / "artifacts" / "tables"
LOGS = ROOT / "artifacts" / "logs"
SEED = 42
TASKS = {
    "A1": {"target": "Vc_L", "features": ["VW_cm", "HW_cm", "Ac_cm2", "CAR"], "power_x": "Ac_cm2"},
    "A2": {"target": "Dc_cm", "features": ["VW_cm", "HW_cm", "Ac_cm2", "CAR"], "power_x": "Ac_cm2"},
    "A3": {"target": "Ac_cm2", "features": ["Hs_cm", "Dc_cm", "Htot_cm", "CR"], "power_x": "Htot_cm"},
}
PLOTS = {f"PLOT_{number:02d}" for number in range(1, 13)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class DuanPowerRegressor(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        require(np.isfinite(y).all() and (y > 0).all(), "Power-law target must be positive and finite")
        log_y = np.log(y)
        self.regressor_ = LinearRegression().fit(X, log_y)
        self.smearing_ = float(np.exp(log_y - self.regressor_.predict(X)).mean())
        require(np.isfinite(self.smearing_) and self.smearing_ > 0, "Invalid Duan smearing factor")
        return self

    def predict(self, X):
        return self.smearing_ * np.exp(self.regressor_.predict(X))


def model_specs():
    from xgboost import XGBRegressor

    kernels = [
        Matern(length_scale=1.0, length_scale_bounds="fixed", nu=1.5)
        + WhiteKernel(noise_level=0.05, noise_level_bounds="fixed"),
        Matern(length_scale=2.0, length_scale_bounds="fixed", nu=1.5)
        + WhiteKernel(noise_level=0.20, noise_level_bounds="fixed"),
    ]
    return {
        "Linear/OLS": (LinearRegression(), {}),
        "Ridge": (Ridge(), {"model__alpha": [0.1, 10.0]}),
        "SVR (RBF)": (SVR(kernel="rbf"), {"model__C": [10.0, 100.0]}),
        "GaussianProcessRegressor": (
            GaussianProcessRegressor(normalize_y=True, optimizer=None, alpha=1e-8, random_state=SEED),
            {"model__kernel": kernels},
        ),
        "KNN": (KNeighborsRegressor(weights="distance"), {"model__n_neighbors": [5, 15]}),
        "RandomForestRegressor": (
            RandomForestRegressor(n_estimators=80, min_samples_leaf=2, random_state=SEED, n_jobs=1),
            {"model__max_depth": [5, None]},
        ),
        "XGBRegressor": (
            XGBRegressor(
                objective="reg:squarederror", n_estimators=100, learning_rate=0.05,
                random_state=SEED, n_jobs=1, tree_method="hist",
            ),
            {"model__max_depth": [2, 4]},
        ),
        "Log-log power law": (DuanPowerRegressor(), {}),
    }


def pipeline_for(name, estimator):
    steps = []
    if name == "Log-log power law":
        steps.append(("log_features", FunctionTransformer(np.log, validate=False)))
    steps.extend([("scale", StandardScaler()), ("model", estimator)])
    return Pipeline(steps)


def grouped_splits(frame):
    groups = frame["plot_id"].to_numpy()
    result = []
    for train, test in LeaveOneGroupOut().split(frame, groups=groups):
        train_plots = set(groups[train])
        test_plots = set(groups[test])
        require(len(test_plots) == 1 and not train_plots.intersection(test_plots),
                "Outer CV plot overlap or invalid held-out fold")
        inner_groups = groups[train]
        inner = list(GroupKFold(n_splits=5).split(frame.iloc[train], groups=inner_groups))
        inner_manifest = []
        for inner_train, inner_test in inner:
            train_inner_plots = set(inner_groups[inner_train])
            test_inner_plots = set(inner_groups[inner_test])
            require(not train_inner_plots.intersection(test_inner_plots),
                    "Inner CV plot overlap")
            require(train_inner_plots | test_inner_plots == train_plots, "Incomplete inner split")
            inner_manifest.append({
                "train_plots": sorted(train_inner_plots),
                "validation_plots": sorted(test_inner_plots),
            })
        result.append((train, test, inner, {
            "train_plots": sorted(train_plots), "test_plots": sorted(test_plots),
            "inner_folds": inner_manifest,
        }))
    require(len(result) == len(set(groups)), "Each plot must be held out exactly once")
    return result


def validate_inputs(primary, all_plants):
    prior = json.loads((LOGS / "01_gate.json").read_text(encoding="utf-8"))
    require(prior.get("stage") == "01" and prior.get("passed") is True, "Stage 01 gate is not passed")
    columns = sorted({column for task in TASKS.values()
                      for column in [task["target"], *task["features"]]})
    for name, frame, n in (("primary", primary, 357), ("all_plants", all_plants, 358)):
        require(len(frame) == n and set(frame["plot_id"]) == PLOTS, f"{name}: unexpected plants or plots")
        require(frame["plant_uid"].is_unique and not frame[["plant_uid", "plot_id"]].isna().any().any(),
                f"{name}: missing or duplicate identifiers")
        values = frame[columns].to_numpy(dtype=float)
        require(np.isfinite(values).all() and (values > 0).all(), f"{name}: invalid model inputs")
    require(not primary["is_Hs_outlier"].any(), "Primary population contains an Hs outlier")
    require(set(primary["plant_uid"]) == set(all_plants.loc[~all_plants["is_Hs_outlier"], "plant_uid"]),
            "Primary and sensitivity populations do not match")


def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    require(np.isfinite(actual).all() and np.isfinite(predicted).all() and (actual > 0).all(),
            "Metrics require finite predictions and positive observed values")
    require(len(actual) >= 3 and np.ptp(actual) > 0 and np.ptp(predicted) > 0,
            "R2 or Spearman correlation is undefined")
    rho = float(spearmanr(actual, predicted).statistic)
    require(np.isfinite(rho), "Spearman correlation is undefined")
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
        "mape_percent": float(100 * np.mean(np.abs((actual - predicted) / actual))),
        "spearman_rho": rho,
    }


def evaluate_population(population, frame):
    splits = grouped_splits(frame)
    predictions = []
    folds = []
    benchmark = []
    for task_name, task in TASKS.items():
        target = task["target"]
        for model_name, (estimator, grid) in model_specs().items():
            features = [task["power_x"]] if model_name == "Log-log power law" else task["features"]
            x = frame[features]
            y = frame[target]
            model_predictions = []
            model_folds = []
            for train, test, inner, split_info in splits:
                search = GridSearchCV(
                    pipeline_for(model_name, estimator), grid, cv=inner,
                    scoring="neg_mean_squared_error", refit=True, error_score="raise", n_jobs=1,
                )
                search.fit(x.iloc[train], y.iloc[train])
                test_x = x.iloc[test]
                lower = np.full(len(test), np.nan)
                upper = np.full(len(test), np.nan)
                if model_name == "GaussianProcessRegressor":
                    fitted = search.best_estimator_
                    transformed = fitted[:-1].transform(test_x)
                    estimate, std = fitted.named_steps["model"].predict(transformed, return_std=True)
                    require(np.isfinite(std).all() and (std >= 0).all(), "Invalid GPR predictive uncertainty")
                    lower = estimate - norm.ppf(0.975) * std
                    upper = estimate + norm.ppf(0.975) * std
                else:
                    estimate = search.predict(test_x)
                actual = y.iloc[test].to_numpy(dtype=float)
                fold_metrics = metrics(actual, estimate)
                coverage = float(np.mean((actual >= lower) & (actual <= upper))) if model_name == "GaussianProcessRegressor" else None
                plot_id = split_info["test_plots"][0]
                params = json.dumps(search.best_params_, sort_keys=True, default=str)
                fold_record = {
                    "population": population, "task": task_name, "target": target,
                    "model": model_name, "plot_id": plot_id, "n_test": len(test),
                    **fold_metrics, "gpr_95_coverage": coverage,
                    "best_params": params, "inner_cv_mean_mse": float(-search.best_score_),
                }
                model_folds.append(fold_record)
                for position, row_index in enumerate(test):
                    model_predictions.append({
                        "population": population, "task": task_name, "target": target,
                        "model": model_name, "plot_id": plot_id,
                        "plant_uid": frame.iloc[row_index]["plant_uid"],
                        "y_true": float(actual[position]), "y_pred": float(estimate[position]),
                        "gpr_lower_95": float(lower[position]) if coverage is not None else None,
                        "gpr_upper_95": float(upper[position]) if coverage is not None else None,
                        "best_params": params,
                    })
            predicted = pd.DataFrame(model_predictions)
            fold_frame = pd.DataFrame(model_folds)
            require(len(predicted) == len(frame) and predicted["plant_uid"].is_unique,
                    f"{population}/{task_name}/{model_name}: OOF coverage is incomplete or duplicated")
            pooled = metrics(predicted["y_true"], predicted["y_pred"])
            record = {
                "population": population, "task": task_name, "target": target, "model": model_name,
                "features": ", ".join(features), "n_plants": len(frame), "n_plots": len(splits),
                **{f"oof_{name}": value for name, value in pooled.items()},
            }
            for metric in pooled:
                record[f"fold_mean_{metric}"] = float(fold_frame[metric].mean())
                record[f"fold_sd_{metric}"] = float(fold_frame[metric].std(ddof=1))
            if model_name == "GaussianProcessRegressor":
                record["oof_gpr_95_coverage"] = float(
                    ((predicted["y_true"] >= predicted["gpr_lower_95"])
                     & (predicted["y_true"] <= predicted["gpr_upper_95"])).mean()
                )
                record["fold_mean_gpr_95_coverage"] = float(fold_frame["gpr_95_coverage"].mean())
                record["fold_sd_gpr_95_coverage"] = float(fold_frame["gpr_95_coverage"].std(ddof=1))
            benchmark.append(record)
            predictions.extend(model_predictions)
            folds.extend(model_folds)
            print(f"{population} {task_name} {model_name}: OOF R2={pooled['r2']:.4f}", flush=True)
    return predictions, benchmark, folds, [split[3] for split in splits]


def evaluate_loto_cross_regime(primary_frame, lopo_predictions_primary, tier_assignments):
    """True Leave-One-NPK-Treatment-Out (4-fold LOTO across official 0, 5, 10, 15 g NPK 15-15-15)
    AND Physical Leave-One-RCBD-Block-Out (3-fold LOBO across Bottom, Middle, Top blocks)."""
    frame = primary_frame.copy().reset_index(drop=True)
    frame["detected_tier"] = frame["plot_id"].map(lambda pid: tier_assignments[pid]["detected_tier"])
    frame["putative_N_g"] = frame["plot_id"].map(lambda pid: int(tier_assignments[pid]["putative_N_g"]))
    frame["rcbd_block"] = frame["plot_id"].map(lambda pid: str(tier_assignments[pid]["block"]))
    tier_groups = frame["detected_tier"].to_numpy()
    block_groups = frame["rcbd_block"].to_numpy()
    plot_groups = frame["plot_id"].to_numpy()

    loto_rows = []
    for task_name, task in TASKS.items():
        target = task["target"]
        for model_name, (estimator, grid) in model_specs().items():
            features = [task["power_x"]] if model_name == "Log-log power law" else task["features"]
            x = frame[features]
            y = frame[target]
            # 1. 4-fold Leave-One-NPK-Treatment-Out (0, 5, 10, 15 g NPK)
            oof_pred = np.full(len(frame), np.nan, dtype=float)
            tier_fold_r2 = {}
            tier_fold_rmse = {}
            for train_idx, test_idx in LeaveOneGroupOut().split(frame, groups=tier_groups):
                held_tier = str(tier_groups[test_idx][0])
                inner_plots = plot_groups[train_idx]
                inner_cv = list(GroupKFold(n_splits=3).split(frame.iloc[train_idx], groups=inner_plots))
                search = GridSearchCV(
                    pipeline_for(model_name, estimator), grid, cv=inner_cv,
                    scoring="neg_mean_squared_error", refit=True, error_score="raise", n_jobs=1,
                )
                search.fit(x.iloc[train_idx], y.iloc[train_idx])
                pred_fold = search.predict(x.iloc[test_idx])
                oof_pred[test_idx] = pred_fold
                fm = metrics(y.iloc[test_idx].to_numpy(dtype=float), pred_fold)
                tier_fold_r2[held_tier] = fm["r2"]
                tier_fold_rmse[held_tier] = fm["rmse"]
            pooled_loto = metrics(y.to_numpy(dtype=float), oof_pred)

            # 2. 3-fold Physical Leave-One-RCBD-Block-Out (Bottom, Middle, Top)
            oof_lobo = np.full(len(frame), np.nan, dtype=float)
            blk_fold_r2 = {}
            for train_idx, test_idx in LeaveOneGroupOut().split(frame, groups=block_groups):
                held_blk = str(block_groups[test_idx][0])
                inner_plots = plot_groups[train_idx]
                inner_cv = list(GroupKFold(n_splits=4).split(frame.iloc[train_idx], groups=inner_plots))
                search_b = GridSearchCV(
                    pipeline_for(model_name, estimator), grid, cv=inner_cv,
                    scoring="neg_mean_squared_error", refit=True, error_score="raise", n_jobs=1,
                )
                search_b.fit(x.iloc[train_idx], y.iloc[train_idx])
                pred_b = search_b.predict(x.iloc[test_idx])
                oof_lobo[test_idx] = pred_b
                blk_fold_r2[held_blk] = metrics(y.iloc[test_idx].to_numpy(dtype=float), pred_b)["r2"]
            pooled_lobo = metrics(y.to_numpy(dtype=float), oof_lobo)

            # Compare against LOPO pooled R2
            lopo_sub = lopo_predictions_primary[
                (lopo_predictions_primary["task"] == task_name) & (lopo_predictions_primary["model"] == model_name)
            ].copy()
            lopo_pooled = metrics(lopo_sub["y_true"], lopo_sub["y_pred"])
            loto_rows.append({
                "task": task_name,
                "target": target,
                "model": model_name,
                "lopo_12fold_r2": lopo_pooled["r2"],
                "lopo_12fold_rmse": lopo_pooled["rmse"],
                "loto_4fold_r2": pooled_loto["r2"],
                "loto_4fold_rmse": pooled_loto["rmse"],
                "loto_4fold_mae": pooled_loto["mae"],
                "loto_4fold_mape_percent": pooled_loto["mape_percent"],
                "loto_minus_lopo_r2": pooled_loto["r2"] - lopo_pooled["r2"],
                "lobo_3fold_r2": pooled_lobo["r2"],
                "lobo_3fold_rmse": pooled_lobo["rmse"],
                "lobo_minus_lopo_r2": pooled_lobo["r2"] - lopo_pooled["r2"],
                "T1_0g_loto_r2": tier_fold_r2["T1"],
                "T2_5g_loto_r2": tier_fold_r2["T2"],
                "T3_10g_loto_r2": tier_fold_r2["T3"],
                "T4_15g_loto_r2": tier_fold_r2["T4"],
                "T1_0g_loto_rmse": tier_fold_rmse["T1"],
                "T4_15g_loto_rmse": tier_fold_rmse["T4"],
                "Bottom_lobo_r2": blk_fold_r2["Bottom"],
                "Middle_lobo_r2": blk_fold_r2["Middle"],
                "Top_lobo_r2": blk_fold_r2["Top"],
            })
    return pd.DataFrame(loto_rows)


def main():
    for path in (MODELS, TABLES, LOGS):
        path.mkdir(parents=True, exist_ok=True)
    gate = {"stage": "03_ml_plant_geometry", "passed": False, "checks": {}, "seed": SEED}
    write_json(LOGS / "03_ml_plant_gate.json", gate)
    try:
        primary = pd.read_parquet(CLEAN / "plants_primary.parquet")
        all_plants = pd.read_parquet(CLEAN / "plants_all.parquet")
        validate_inputs(primary, all_plants)
        populations = {
            "primary": primary,
            "sensitivity_all_plants": all_plants,
            "sensitivity_excluding_PLOT_01": primary.loc[primary["plot_id"] != "PLOT_01"].copy(),
        }
        predictions, benchmark, folds, split_manifest = [], [], [], {}
        with threadpool_limits(limits=1):
            for name, frame in populations.items():
                frame = frame.reset_index(drop=True)
                result, scores, fold_scores, splits = evaluate_population(name, frame)
                predictions.extend(result)
                benchmark.extend(scores)
                folds.extend(fold_scores)
                split_manifest[name] = splits
        predictions_frame = pd.DataFrame(predictions)
        benchmark_frame = pd.DataFrame(benchmark)
        folds_frame = pd.DataFrame(folds)

        # Novel Leave-One-Treatment-Tier-Out (4-fold LOTO) cross-regime transfer benchmark
        bio_summary = json.loads((LOGS / "02_biometrics_summary.json").read_text(encoding="utf-8"))
        tier_assignments = bio_summary["four_tier_design"]["tier_assignments"]
        with threadpool_limits(limits=1):
            loto_frame = evaluate_loto_cross_regime(
                primary,
                predictions_frame.loc[predictions_frame["population"] == "primary"],
                tier_assignments,
            )
        loto_frame.to_csv(TABLES / "table_06b_plant_geometry_tier_transfer.csv", index=False)

        checks = gate["checks"]
        checks["plot_disjoint_outer_and_inner_folds"] = {
            "passed": all(
                not set(split["train_plots"]) & set(split["test_plots"])
                and len(split["inner_folds"]) == 5
                and all(not set(inner["train_plots"]) & set(inner["validation_plots"])
                        for inner in split["inner_folds"])
                for splits in split_manifest.values() for split in splits
            ),
            "outer_folds": {name: len(splits) for name, splits in split_manifest.items()},
            "inner_folds_per_outer": 5,
        }
        checks["complete_oof_predictions"] = {
            "passed": len(predictions_frame) == sum(len(frame) for frame in populations.values()) * len(TASKS) * 8
                      and len(benchmark_frame) == len(populations) * len(TASKS) * 8
                      and not predictions_frame.duplicated(["population", "task", "model", "plant_uid"]).any(),
            "oof_rows": len(predictions_frame), "benchmark_rows": len(benchmark_frame),
        }
        a1 = benchmark_frame.loc[(benchmark_frame["population"] == "primary") & (benchmark_frame["task"] == "A1")]
        best = a1.loc[a1["oof_r2"].idxmax()]
        checks["A1_oof_r2_above_0_70"] = {
            "passed": bool(best["oof_r2"] > 0.70), "best_model": str(best["model"]),
            "best_oof_r2": float(best["oof_r2"]), "threshold": 0.70,
            "interpretation": "At least one prespecified model exceeds the threshold; best-model selection is descriptive on these OOF results.",
        }
        loto_a1 = loto_frame.loc[loto_frame["task"] == "A1"]
        best_loto = loto_a1.loc[loto_a1["loto_4fold_r2"].idxmax()]
        checks["loto_cross_regime_transfer"] = {
            "passed": len(loto_frame) == len(TASKS) * 8 and bool(best_loto["loto_4fold_r2"] > 0.70),
            "best_A1_loto_model": str(best_loto["model"]),
            "best_A1_loto_r2": float(best_loto["loto_4fold_r2"]),
            "best_A1_loto_rmse": float(best_loto["loto_4fold_rmse"]),
            "best_A1_loto_minus_lopo_r2": float(best_loto["loto_minus_lopo_r2"]),
        }
        gate["passed"] = all(check["passed"] for check in checks.values())
        gate["splits"] = split_manifest
        gate["methods"] = {
            "cv": "LeaveOneGroupOut by plot, with five-fold GroupKFold hyperparameter search inside each outer training set; negative MSE scoring.",
            "metrics": "Pooled OOF metrics and equally weighted held-out plot metrics; fold SD uses ddof=1. MAPE is 100*mean(abs(error)/observed).",
            "power_law": "Univariate ln(y) on ln(Ac_cm2) for A1/A2 or ln(Htot_cm) for A3; Duan smearing is estimated independently in each training fit.",
            "gpr_intervals": "Mean +/- 1.95996 predictive standard deviations including fitted WhiteKernel observation noise; empirical coverage, not guaranteed calibration.",
            "sensitivity": "All 358 plants; and primary plants excluding PLOT_01. Each scenario is independently nested and plot-disjoint.",
            "interpretation": "Vc_L is derived from canopy area and measured depth, so A1 shares mathematical inputs with its target; it is not independent sensor-measured volume. A3 uses measured canopy depth and derived Htot and CR, not total height alone.",
            "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": __import__("sklearn").__version__,
                         "xgboost": __import__("xgboost").__version__},
        }
        predictions_frame.to_parquet(MODELS / "taskA_oof_predictions.parquet", index=False)
        benchmark_frame.to_csv(TABLES / "table_06_ml_plant_geometry.csv", index=False)
        folds_frame.to_csv(TABLES / "table_06_ml_plant_geometry_folds.csv", index=False)
        write_json(LOGS / "03_ml_plant_gate.json", gate)
        print(f"Stage 03 plant geometry gate: {'PASS' if gate['passed'] else 'FAIL'}")
        return 0 if gate["passed"] else 1
    except Exception as exc:
        gate["error"] = f"{type(exc).__name__}: {exc}"
        write_json(LOGS / "03_ml_plant_gate.json", gate)
        print(f"Stage 03 plant geometry gate: FAIL: {gate['error']}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
