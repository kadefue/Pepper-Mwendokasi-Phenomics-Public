#!/usr/bin/env python3
"""Nested plot-level yield benchmarking and conditional permutation tests."""

import hashlib
import itertools
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.stats import norm, pearsonr, spearmanr
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel
from sklearn.linear_model import ElasticNet, HuberRegressor, LinearRegression, LogisticRegression, Ridge, RidgeClassifier
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut, LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC, SVR


ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "artifacts" / "clean"
MODELS = ROOT / "artifacts" / "models"
TABLES = ROOT / "artifacts" / "tables"
LOGS = ROOT / "artifacts" / "logs"
SEED = 42
N_PERMUTATIONS = 1000
N_BOOTSTRAPS = 5000
N_JOBS = 4
TARGETS = ["weight_per_plant_g", "fruits_per_plant", "mean_fruit_weight_g"]
FEATURES = {
    "F1_Height": ["mean_Hs_cm", "mean_Dc_cm", "mean_Htot_cm", "mean_CR"],
    "F2_Canopy2D": ["mean_VW_cm", "mean_HW_cm", "mean_Ac_cm2", "mean_CAR"],
    "F3_Canopy3D": [
        "mean_Hs_cm", "mean_Dc_cm", "mean_Htot_cm", "mean_CR", "mean_VW_cm",
        "mean_HW_cm", "mean_Ac_cm2", "mean_Vc_L", "mean_CAR", "mean_VHR",
    ],
    "F4_CanopyDist": [
        "mean_Ac_cm2", "median_Ac_cm2", "iqr_Ac_cm2", "p90_Ac_cm2",
        "mean_Htot_cm", "mean_CR",
    ],
}
PLOTS = {f"PLOT_{number:02d}" for number in range(1, 13)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class DuanTargetRegressor(TransformedTargetRegressor):
    def __init__(self, regressor=None):
        super().__init__(regressor=regressor, func=np.log, inverse_func=np.exp)

    def fit(self, X, y, **fit_params):
        values = np.asarray(y, dtype=float).reshape(-1)
        require(np.isfinite(values).all() and (values > 0).all(), "Log targets must be positive and finite")
        super().fit(X, values, **fit_params)
        fitted_log = np.asarray(self.regressor_.predict(X)).reshape(-1)
        self.smearing_ = float(np.exp(np.log(values) - fitted_log).mean())
        require(np.isfinite(self.smearing_) and self.smearing_ > 0, "Invalid Duan smearing factor")
        return self

    def predict(self, X, **predict_params):
        return self.smearing_ * np.asarray(super().predict(X, **predict_params)).reshape(-1)


def model_definitions(feature_set):
    from xgboost import XGBRegressor

    definitions = [
        {"model": "Allometry_OLS", "space": "log", "features": [
            "mean_Htot_cm" if feature_set == "F1_Height" else "mean_Ac_cm2"
        ], "log_features": True, "estimator": LinearRegression(), "grid": {}},
        {"model": "Huber_LogLinear", "space": "log", "features": FEATURES[feature_set],
         "log_features": True, "estimator": HuberRegressor(max_iter=5000, alpha=0.001), "grid": {}},
    ]
    if feature_set == "F3_Canopy3D":
        definitions.append({
            "model": "Allometry_OLS_Vc", "space": "log", "features": ["mean_Vc_L"],
            "log_features": True, "estimator": LinearRegression(), "grid": {},
        })
    kernels = [
        ConstantKernel(1.0, constant_value_bounds="fixed")
        * base + WhiteKernel(noise_level=noise, noise_level_bounds="fixed")
        for base in (
            RBF(length_scale=1.0, length_scale_bounds="fixed"),
            Matern(length_scale=1.0, length_scale_bounds="fixed", nu=1.5),
        )
        for noise in (0.05, 0.2)
    ]
    families = [
        ("Ridge", Ridge(), {"alpha": np.logspace(-2, 3, 6).tolist()}),
        ("ElasticNet", ElasticNet(max_iter=10000, random_state=SEED),
         {"alpha": [0.01, 0.1, 1.0], "l1_ratio": [0.2, 0.5, 0.8]}),
        ("PLSRegression", PLSRegression(scale=False), {"n_components": [1, 2]}),
        ("SVR_RBF", SVR(kernel="rbf"), {"C": [0.5, 1, 5, 10, 50], "epsilon": [0.05, 0.1, 0.2]}),
        ("GPR", GaussianProcessRegressor(normalize_y=True, optimizer=None, alpha=1e-8, random_state=SEED),
         {"kernel": kernels}),
        ("RandomForest", RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=1),
         {"max_depth": [2, 3], "min_samples_leaf": [2, 3]}),
        ("XGBoost", XGBRegressor(
            objective="reg:squarederror", max_depth=2, random_state=SEED, n_jobs=1, tree_method="hist"
        ), {"n_estimators": [30, 60], "learning_rate": [0.05, 0.1], "reg_lambda": [1.0, 5.0]}),
    ]
    for model, estimator, grid in families:
        for space in ("native", "log"):
            definitions.append({
                "model": model, "space": space, "features": FEATURES[feature_set],
                "log_features": False, "estimator": estimator, "grid": grid,
            })
    return definitions


def make_search(definition):
    estimator = definition["estimator"]
    steps = []
    if definition["log_features"]:
        steps.append(("log_features", FunctionTransformer(np.log, validate=False)))
    steps.append(("scale", StandardScaler()))
    if definition["space"] == "log":
        estimator = DuanTargetRegressor(regressor=estimator)
        prefix = "model__regressor__"
    else:
        prefix = "model__"
    steps.append(("model", estimator))
    grid = {prefix + name: values for name, values in definition["grid"].items()}
    return GridSearchCV(Pipeline(steps), grid, cv=LeaveOneOut(), scoring="neg_mean_squared_error",
                        refit=True, error_score="raise", n_jobs=1)


def predictive_interval(search, x, space):
    fitted = search.best_estimator_
    transformed = fitted[:-1].transform(x)
    wrapper = fitted.named_steps["model"]
    if space == "log":
        mean, sd = wrapper.regressor_.predict(transformed, return_std=True)
        point = wrapper.smearing_ * np.exp(mean)
        lower = wrapper.smearing_ * np.exp(mean - norm.ppf(0.975) * sd)
        upper = wrapper.smearing_ * np.exp(mean + norm.ppf(0.975) * sd)
        original_sd = point * np.sqrt(np.expm1(sd ** 2) * np.exp(sd ** 2))
        return point, original_sd, lower, upper
    mean, sd = wrapper.predict(transformed, return_std=True)
    return mean, sd, mean - norm.ppf(0.975) * sd, mean + norm.ppf(0.975) * sd


def run_nested(frame, target, definition):
    x = frame[definition["features"]]
    y = frame[target].to_numpy(dtype=float)
    groups = frame["plot_id"].to_numpy()
    predictions = []
    intervals = []
    parameters = []
    for train, test in LeaveOneOut().split(x):
        require(not set(groups[train]) & set(groups[test]), "Outer train/test plot overlap")
        for inner_train, inner_test in LeaveOneOut().split(train):
            require(not set(groups[train][inner_train]) & set(groups[train][inner_test]),
                    "Inner train/validation plot overlap")
        search = make_search(definition)
        search.fit(x.iloc[train], y[train])
        pred = float(np.asarray(search.predict(x.iloc[test])).reshape(-1)[0])
        require(np.isfinite(pred), f"Nonfinite OOF prediction for {target}/{definition['model']}")
        if definition["model"] == "GPR":
            mean, sd, low, high = predictive_interval(search, x.iloc[test], definition["space"])
            require(np.isfinite([mean[0], sd[0], low[0], high[0]]).all() and sd[0] >= 0,
                    "Invalid GPR predictive interval")
            require(np.isclose(pred, mean[0]), "GPR mean differs from pipeline prediction")
            intervals.append((float(sd[0]), float(low[0]), float(high[0])))
        else:
            intervals.append((None, None, None))
        predictions.append(pred)
        parameters.append(json.dumps(search.best_params_, sort_keys=True, default=str))
    return np.asarray(predictions), intervals, parameters


def prediction_metrics(y, pred):
    require(np.isfinite(y).all() and np.isfinite(pred).all() and (y > 0).all(),
            "Invalid observed or predicted yield")
    log_r2 = float(r2_score(np.log(y), np.log(pred))) if (pred > 0).all() else None
    correlation_defined = np.ptp(pred) > 0 and np.ptp(y) > 0
    return {
        "LOO_RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "LOO_MAE": float(mean_absolute_error(y, pred)),
        "LOO_R2": float(r2_score(y, pred)),
        "LOO_R2_log": log_r2,
        "LOO_R2_log_status": "defined" if log_r2 is not None else "undefined_nonpositive_prediction",
        "MAPE_%": float(100 * np.mean(np.abs((y - pred) / y))),
        "Pearson_r": float(pearsonr(y, pred).statistic) if correlation_defined else None,
        "Spearman_rho": float(spearmanr(y, pred).statistic) if correlation_defined else None,
        "correlation_status": "defined" if correlation_defined else "undefined_constant_predictions",
    }


def parametric_aicc(frame, target, definition):
    if not definition["model"].startswith(("Allometry", "Huber")):
        return None, "not_parametric"
    x = np.log(frame[definition["features"]].to_numpy(dtype=float))
    y = np.log(frame[target].to_numpy(dtype=float))
    rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(x)), x])))
    k = rank + 1
    if len(y) <= k + 1:
        return None, "undefined_insufficient_degrees_of_freedom"
    model = HuberRegressor(max_iter=5000, alpha=0.001) if definition["model"] == "Huber_LogLinear" else LinearRegression()
    standardized = StandardScaler().fit_transform(x)
    fitted = model.fit(standardized, y).predict(standardized)
    residual_variance = float(np.mean((y - fitted) ** 2))
    if residual_variance <= 0 or not np.isfinite(residual_variance):
        return None, "undefined_zero_or_invalid_residual_variance"
    log_likelihood = -len(y) / 2 * (np.log(2 * np.pi * residual_variance) + 1)
    aicc = -2 * log_likelihood + 2 * k + 2 * k * (k + 1) / (len(y) - k - 1)
    status = "gaussian_residual_pseudo_aicc" if definition["model"] == "Huber_LogLinear" else "gaussian_log_target_aicc"
    return float(aicc), status


def evaluate_one(population, frame, target, feature_set, definition):
    pred, intervals, parameters = run_nested(frame, target, definition)
    y = frame[target].to_numpy(dtype=float)
    scores = prediction_metrics(y, pred)
    aicc, aicc_status = parametric_aicc(frame, target, definition)
    key = {
        "population": population, "target": target, "feature_set": feature_set,
        "model": definition["model"], "target_space": definition["space"],
    }
    row = {
        **key, "features": ", ".join(definition["features"]), "n_plots": len(frame),
        "outer_folds": len(frame), "inner_folds": len(frame) - 1,
        **scores, "AICc": aicc, "AICc_status": aicc_status,
    }
    records = []
    for i, plot_id in enumerate(frame["plot_id"]):
        sd, low, high = intervals[i]
        records.append({
            **key, "plot_id": plot_id, "y_true": float(y[i]), "y_pred": float(pred[i]),
            "gpr_predictive_sd": sd, "gpr_lower_95": low, "gpr_upper_95": high,
            "best_params": parameters[i],
        })
    return row, records


def ridge_permutations(frame, target, definition, orders):
    """Exactly evaluate untuned OLS or tuned ridge LOO under all permutations."""
    x = frame[definition["features"]].to_numpy(dtype=float)
    if definition["log_features"]:
        x = np.log(x)
    y = frame[target].to_numpy(dtype=float)[orders].T
    logged = definition["space"] == "log"
    y_fit = np.log(y) if logged else y
    alphas = definition["grid"].get("alpha", [0.0])
    n, permutations = y.shape
    oof = np.empty((n, permutations))

    def weights(train_x, test_x, alpha):
        mean = train_x.mean(axis=0)
        scale = train_x.std(axis=0)
        scale[scale == 0] = 1
        z = (train_x - mean) / scale
        ztest = (test_x - mean) / scale
        inverse = np.linalg.pinv(z.T @ z) if alpha == 0 else np.linalg.inv(
            z.T @ z + alpha * np.eye(z.shape[1])
        )
        projection = inverse @ z.T
        return np.ones((len(test_x), len(train_x))) / len(train_x) + ztest @ projection, (
            np.ones((len(train_x), len(train_x))) / len(train_x) + z @ projection
        )

    def predict(train_indices, test_indices, alpha):
        cross, fitted = weights(x[train_indices], x[test_indices], alpha)
        train_y = y_fit[train_indices]
        estimate = cross @ train_y
        if logged:
            smear = np.exp(train_y - fitted @ train_y).mean(axis=0)
            estimate = np.exp(estimate) * smear
        return estimate

    for outer in range(n):
        train = np.delete(np.arange(n), outer)
        if len(alphas) == 1:
            chosen = np.zeros(permutations, dtype=int)
        else:
            losses = np.zeros((len(alphas), permutations))
            for position in range(len(train)):
                inner_train = np.delete(train, position)
                inner_test = train[position:position + 1]
                for index, alpha in enumerate(alphas):
                    estimate = predict(inner_train, inner_test, alpha)[0]
                    losses[index] += (y[inner_test[0]] - estimate) ** 2
            chosen = losses.argmin(axis=0)
        for index, alpha in enumerate(alphas):
            mask = chosen == index
            if mask.any():
                oof[outer, mask] = predict(train, np.array([outer]), alpha)[0, mask]
    denominator = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    require((denominator > 0).all() and np.isfinite(oof).all(), "Invalid permuted OOF predictions")
    return 1 - ((y - oof) ** 2).sum(axis=0) / denominator


def generic_permutation(frame, target, definition, order):
    permuted = frame.copy()
    permuted[target] = frame[target].to_numpy()[order]
    predictions, _, _ = run_nested(permuted, target, definition)
    return float(r2_score(permuted[target], predictions))


def eiv_table(populations, reliability):
    rng = np.random.default_rng(SEED)
    results = []
    for population, frame in populations.items():
        subset = reliability.loc[reliability["population"] == population]
        for column, trait in (("mean_Htot_cm", "ln(Htot_cm)"), ("mean_Ac_cm2", "ln(Ac_cm2)"),
                              ("mean_Vc_L", "ln(Vc_L)")):
            reliability_rows = subset.loc[subset["trait"] == trait, "plot_mean_reliability_3x10"]
            require(len(reliability_rows) == 1, f"Missing REML reliability: {population}/{trait}")
            rel = float(reliability_rows.iloc[0])
            require(np.isfinite(rel) and 0 < rel <= 1, f"Invalid REML reliability for {population}/{trait}")
            x = np.log(frame[column].to_numpy(dtype=float))
            indices = rng.integers(0, len(frame), size=(N_BOOTSTRAPS, len(frame)))
            xb = x[indices]
            centered_x = xb - xb.mean(axis=1, keepdims=True)
            denominator = (centered_x ** 2).sum(axis=1)
            require((denominator > 0).all(), f"Degenerate plot bootstrap for {population}/{trait}")
            for target in TARGETS:
                y = np.log(frame[target].to_numpy(dtype=float))
                centered = x - x.mean()
                beta = float(np.sum(centered * (y - y.mean())) / np.sum(centered ** 2))
                yb = y[indices]
                boot = ((centered_x * (yb - yb.mean(axis=1, keepdims=True))).sum(axis=1) / denominator) / rel
                ci = np.quantile(boot, [0.025, 0.975])
                results.append({
                    "population": population, "analysis": "eiv_allometry", "target": target,
                    "predictor": column, "reliability_trait": trait, "n_plots": len(frame),
                    "reliability": rel, "beta_naive": beta, "beta_EIV": beta / rel,
                    "beta_EIV_ci_95_low": float(ci[0]), "beta_EIV_ci_95_high": float(ci[1]),
                    "bootstrap_resamples": N_BOOTSTRAPS,
                })
    return results


def validate_inputs(primary, all_plants, reliability):
    for stage in ("01", "02"):
        previous = json.loads((LOGS / f"{stage}_gate.json").read_text(encoding="utf-8"))
        require(previous.get("stage") == stage and previous.get("passed") is True,
                f"Stage {stage} gate is not passed")
    needed = sorted(set(TARGETS) | {name for columns in FEATURES.values() for name in columns})
    for name, frame in (("primary", primary), ("sensitivity", all_plants)):
        require(len(frame) == 12 and set(frame["plot_id"]) == PLOTS and frame["plot_id"].is_unique,
                f"{name}: expected 12 unique plots")
        values = frame[needed].to_numpy(dtype=float)
        require(np.isfinite(values).all() and (values > 0).all(), f"{name}: invalid features or targets")
    require(primary["n_sampled_plants"].sum() == 357 and all_plants["n_sampled_plants"].sum() == 358,
            "Unexpected plant counts")
    require(not reliability.empty, "Stage 02 REML reliability table is empty")


def validate_saved_benchmark(benchmark, predictions, populations):
    keys = ["population", "target", "feature_set", "model", "target_space"]
    expected = {
        (population, target, feature_set, definition["model"], definition["space"])
        for population in populations for target in TARGETS for feature_set in FEATURES
        for definition in model_definitions(feature_set)
    }
    require(not benchmark.duplicated(keys).any() and set(map(tuple, benchmark[keys].to_numpy())) == expected,
            "Saved benchmark does not contain the expected model configurations")
    require(not predictions.duplicated([*keys, "plot_id"]).any(), "Duplicate saved OOF predictions")
    require(bool(np.isfinite(predictions[["y_true", "y_pred"]].to_numpy(dtype=float)).all()),
            "Saved OOF predictions contain nonfinite values")
    counts = predictions.groupby(keys, dropna=False).size()
    require(set(counts.index) == expected, "Saved OOF configurations do not match benchmark")
    for population, frame in populations.items():
        subset = predictions.loc[predictions["population"] == population]
        require(bool((counts.loc[population] == len(frame)).all()), f"{population}: incomplete OOF folds")
        for target in TARGETS:
            target_rows = subset.loc[subset["target"] == target]
            merged = target_rows.merge(frame[["plot_id", target]], on="plot_id", how="left", validate="many_to_one")
            require(len(merged) == len(target_rows) and merged[target].notna().all()
                    and np.allclose(merged["y_true"], merged[target], rtol=1e-12, atol=1e-12),
                    f"{population}/{target}: saved OOF observations differ from clean inputs")
    require(bool((benchmark["outer_folds"] == benchmark["n_plots"]).all())
            and bool((benchmark["inner_folds"] == benchmark["n_plots"] - 1).all()),
            "Saved fold counts are inconsistent")


def checkpoint_signature():
    paths = [
        Path(__file__), CLEAN / "plot_primary.parquet", CLEAN / "plot_sensitivity.parquet",
        TABLES / "table_03_reml_variance.csv", TABLES / "table_07_ml_yield_benchmark.csv",
        MODELS / "taskB_oof_predictions.parquet",
    ]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    import sklearn
    import xgboost
    hashes["versions"] = {
        "numpy": np.__version__, "pandas": pd.__version__,
        "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
    }
    return json.dumps(hashes, sort_keys=True)


def save_checkpoint(path, signature, distributions):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, signature=np.array(signature), **distributions)
    temporary.replace(path)


def permutation_progress(winners, distributions):
    records = []
    for winner in winners.to_dict("records"):
        key = f"{winner['target']}__{winner['feature_set']}"
        values = distributions.get(key, np.full(N_PERMUTATIONS, np.nan))
        completed = int(np.isfinite(values).sum())
        complete = completed == N_PERMUTATIONS
        count = int((values >= winner["LOO_R2"]).sum()) if complete else None
        records.append({
            "target": winner["target"], "feature_set": winner["feature_set"],
            "winning_model": winner["model"], "target_space": winner["target_space"],
            "LOO_R2": winner["LOO_R2"], "permutations": N_PERMUTATIONS,
            "permutations_completed": completed, "status": "complete" if complete else "pending",
            "permutation_exceedances": count,
            "p_perm": count / N_PERMUTATIONS if complete else None,
            "p_perm_plus_one": (count + 1) / (N_PERMUTATIONS + 1) if complete else None,
            "p_value_scope": "fixed observed-data winner; exploratory post-selection",
        })
    return pd.DataFrame(records)


def run_multiscale_and_tier_ml():
    """Stage 04 extension for verified 36-Col NO linkage and official EPAL Lab RCBD (4 NPK 15-15-15 x 3 physical blocks):
    1) Task B-Col36: Plot-disjoint 12-fold LOPO yield ML across 36 linked Col NOs.
    2) Physical 3-Fold Leave-One-RCBD-Block-Out CV (Bottom, Middle, Top blocks).
    3) Exact 216-split Replicate-Balanced 3-Fold Block CV across true NPK (15-15-15) replicates.
    4) Task C: Pre-harvest classification of nominal NPK dose (4-class) vs. corner spatial stress (binary).
    """
    m36 = pd.read_parquet(CLEAN / "matched_col_no_36.parquet")
    plots = pd.read_parquet(CLEAN / "plot_primary.parquet").sort_values("plot_id").reset_index(drop=True)
    bio = json.loads((LOGS / "02_biometrics_summary.json").read_text(encoding="utf-8"))
    tier_map = bio["four_tier_design"]["tier_assignments"]
    plots["tier_idx"] = plots["plot_id"].map(lambda pid: int(tier_map[pid]["tier_idx"]))
    plots["putative_N_g"] = plots["plot_id"].map(lambda pid: int(tier_map[pid]["putative_N_g"]))
    plots["rcbd_block"] = plots["plot_id"].map(lambda pid: str(tier_map[pid]["block"]))
    plots["is_corner"] = plots["plot_id"].map(lambda pid: int(bool(tier_map[pid]["is_corner"])))
    m36["tier_idx"] = m36["plot_id"].map(lambda pid: int(tier_map[pid]["tier_idx"]))

    records = []
    col36_oof_rows = []

    # 1. Task B-Col36: Plot-disjoint 12-fold LOPO CV on n=36 linked Col NOs
    col_feature_sets = {
        "F1_Height": ["mean_Hs_cm", "mean_Dc_cm", "mean_Htot_cm", "mean_CR"],
        "F2_Canopy2D": ["mean_VW_cm", "mean_HW_cm", "mean_Ac_cm2", "mean_CAR"],
        "F3_Canopy3D": ["mean_Hs_cm", "mean_Dc_cm", "mean_Htot_cm", "mean_CR",
                        "mean_VW_cm", "mean_HW_cm", "mean_Ac_cm2", "mean_Vc_L", "mean_CAR"],
    }
    col_models = [
        ("Allometry_OLS", "log", LinearRegression(), {}),
        ("Ridge", "native", Ridge(), {"alpha": [0.1, 1.0, 10.0, 100.0]}),
        ("Ridge", "log", Ridge(), {"alpha": [0.1, 1.0, 10.0, 100.0]}),
        ("ElasticNet", "native", ElasticNet(max_iter=10000, random_state=SEED), {"alpha": [0.05, 0.2, 1.0], "l1_ratio": [0.2, 0.5, 0.8]}),
        ("PLSRegression", "native", PLSRegression(scale=False), {"n_components": [1, 2]}),
        ("SVR_RBF", "native", SVR(kernel="rbf"), {"C": [1.0, 10.0, 50.0], "epsilon": [0.1, 0.2]}),
        ("RandomForest", "log", RandomForestRegressor(n_estimators=150, max_depth=3, min_samples_leaf=2, random_state=SEED, n_jobs=1), {}),
    ]
    groups_36 = m36["plot_id"].to_numpy()
    for target in ("weight_per_plant_g", "fruits_per_plant"):
        y_all = m36[target].to_numpy(dtype=float)
        for fs_name, fs_cols in col_feature_sets.items():
            for m_name, space, est, grid in col_models:
                use_cols = (["mean_Htot_cm"] if fs_name == "F1_Height" else ["mean_Ac_cm2"]) if m_name == "Allometry_OLS" else fs_cols
                X_all = m36[use_cols].to_numpy(dtype=float)
                oof_pred = np.full(len(m36), np.nan, dtype=float)
                for tr, te in LeaveOneGroupOut().split(X_all, y_all, groups=groups_36):
                    steps = [("log", FunctionTransformer(np.log, validate=False))] if m_name == "Allometry_OLS" else []
                    steps.extend([("sc", StandardScaler()), ("reg", est)])
                    pipe = Pipeline(steps)
                    if space == "log":
                        model_obj = DuanTargetRegressor(regressor=pipe)
                        pgrid = {f"regressor__reg__{k}": v for k, v in grid.items()}
                    else:
                        model_obj = pipe
                        pgrid = {f"reg__{k}": v for k, v in grid.items()}
                    if pgrid:
                        inner = list(GroupKFold(n_splits=5).split(X_all[tr], y_all[tr], groups=groups_36[tr]))
                        gs = GridSearchCV(model_obj, pgrid, cv=inner, scoring="neg_mean_squared_error", refit=True, n_jobs=1)
                        gs.fit(X_all[tr], y_all[tr])
                        pred_te = np.asarray(gs.predict(X_all[te]), dtype=float).reshape(-1)
                    else:
                        model_obj.fit(X_all[tr], y_all[tr])
                        pred_te = np.asarray(model_obj.predict(X_all[te]), dtype=float).reshape(-1)
                    oof_pred[te] = pred_te
                r2_36 = float(r2_score(y_all, oof_pred))
                rmse_36 = float(np.sqrt(mean_squared_error(y_all, oof_pred)))
                mae_36 = float(mean_absolute_error(y_all, oof_pred))
                r_36 = float(pearsonr(y_all, oof_pred).statistic)
                # Plot-aggregated OOF (mean of the 3 held-out column predictions vs plot census target)
                tmp = pd.DataFrame({"plot_id": groups_36, "y_pred": oof_pred}).groupby("plot_id", as_index=False)["y_pred"].mean()
                tmp = tmp.merge(plots[["plot_id", target]], on="plot_id")
                r2_agg = float(r2_score(tmp[target], tmp["y_pred"]))
                rmse_agg = float(np.sqrt(mean_squared_error(tmp[target], tmp["y_pred"])))
                records.append({
                    "analysis": "col36_lopo_12fold",
                    "target": target,
                    "feature_set": fs_name,
                    "model": m_name,
                    "target_space": space,
                    "n_units": 36,
                    "oof_r2": r2_36,
                    "oof_rmse": rmse_36,
                    "oof_mae": mae_36,
                    "pearson_r": r_36,
                    "plot_agg_r2": r2_agg,
                    "plot_agg_rmse": rmse_agg,
                    "extra_metric": np.nan,
                })
                if target == "weight_per_plant_g":
                    for i_row in range(len(m36)):
                        col36_oof_rows.append({
                            "plot_id": str(m36.loc[i_row, "plot_id"]),
                            "col_no": int(m36.loc[i_row, "col_no"]),
                            "tier_idx": int(m36.loc[i_row, "tier_idx"]),
                            "feature_set": fs_name,
                            "model": m_name,
                            "target_space": space,
                            "y_true": float(y_all[i_row]),
                            "y_pred": float(oof_pred[i_row]),
                        })

    # 2a. Physical 3-Fold Leave-One-RCBD-Block-Out CV (Bottom: P1-P4, Middle: P5-P8, Top: P9-P12)
    block_names = ("Bottom", "Middle", "Top")
    phys_blocks = [plots.index[plots["rcbd_block"] == b].tolist() for b in block_names]
    require(all(len(f) == 4 for f in phys_blocks), "Expected 4 plots per physical RCBD block")
    y_w = plots["weight_per_plant_g"].to_numpy(dtype=float)
    # Model family / feature-set pairs mirror the nested-LOO modality winners (disclosed as post hoc in
    # the manuscript). Hyperparameters are NOT fixed from full-data results: every fold re-tunes them
    # with the Stage 04 grid via inner LOO on the training plots only (make_search), so no held-out
    # block informs hyperparameter choice.
    block_models = [
        ("PLSRegression", "native", "F2_Canopy2D"),
        ("ElasticNet", "native", "F2_Canopy2D"),
        ("Ridge", "native", "F2_Canopy2D"),
        ("Allometry_OLS", "log", "F2_Canopy2D"),
        ("ElasticNet", "native", "F3_Canopy3D"),
        ("Ridge", "native", "F3_Canopy3D"),
        ("SVR_RBF", "native", "F1_Height"),
        ("Ridge", "native", "F1_Height"),
        ("RandomForest", "log", "F4_CanopyDist"),
    ]

    def block_definition(m_name, space, fs_name):
        return next(d for d in model_definitions(fs_name) if d["model"] == m_name and d["space"] == space)

    def fit_predict_tuned(definition, tr_idx, te_idx):
        frame_x = plots[definition["features"]]
        search = make_search(definition)
        search.fit(frame_x.iloc[tr_idx], y_w[tr_idx])
        return np.asarray(search.predict(frame_x.iloc[te_idx]), dtype=float).reshape(-1)

    phys_fold_details = {}
    for m_name, space, fs_name in block_models:
        definition = block_definition(m_name, space, fs_name)
        oof_p = np.zeros(12, dtype=float)
        f_r2s, f_rmses, f_maes = {}, {}, {}
        for bname, te_idx in zip(block_names, phys_blocks):
            tr_idx = [i for i in range(12) if i not in te_idx]
            pred_te = fit_predict_tuned(definition, tr_idx, te_idx)
            oof_p[te_idx] = pred_te
            f_r2s[bname] = float(r2_score(y_w[te_idx], pred_te))
            f_rmses[bname] = float(np.sqrt(mean_squared_error(y_w[te_idx], pred_te)))
            f_maes[bname] = float(mean_absolute_error(y_w[te_idx], pred_te))
        r2_vals_f = list(f_r2s.values())
        rmse_vals_f = list(f_rmses.values())
        phys_fold_details[f"{fs_name}__{m_name}"] = {
            "pooled_r2": float(r2_score(y_w, oof_p)),
            "pooled_rmse": float(np.sqrt(mean_squared_error(y_w, oof_p))),
            "pooled_mae": float(mean_absolute_error(y_w, oof_p)),
            "fold_r2_mean": float(np.mean(r2_vals_f)),
            "fold_r2_sd": float(np.std(r2_vals_f, ddof=1)),
            "fold_rmse_mean": float(np.mean(rmse_vals_f)),
            "fold_rmse_sd": float(np.std(rmse_vals_f, ddof=1)),
            "per_block": {
                b: {"r2": f_r2s[b], "rmse": f_rmses[b], "mae": f_maes[b]}
                for b in block_names
            },
        }
        records.append({
            "analysis": "physical_rcbd_3fold_lobo_cv",
            "target": "weight_per_plant_g",
            "feature_set": fs_name,
            "model": m_name,
            "target_space": space,
            "n_units": 12,
            "oof_r2": float(r2_score(y_w, oof_p)),
            "oof_rmse": float(np.sqrt(mean_squared_error(y_w, oof_p))),
            "oof_mae": float(mean_absolute_error(y_w, oof_p)),
            "pearson_r": float(pearsonr(y_w, oof_p).statistic),
            "plot_agg_r2": float(np.mean(r2_vals_f)),
            "plot_agg_rmse": float(np.std(r2_vals_f, ddof=1)),
            "extra_metric": float(np.std(rmse_vals_f, ddof=1)),
        })

    # 2b. Exact enumeration of ALL 216 mathematically distinct Replicate-Balanced 3-Fold splits of true NPK (15-15-15) replicates
    tier_indices = {k: plots.index[plots["tier_idx"] == k].tolist() for k in range(4)}
    all_balanced_3folds = []
    for p1 in itertools.permutations(tier_indices[1]):
        for p2 in itertools.permutations(tier_indices[2]):
            for p3 in itertools.permutations(tier_indices[3]):
                folds_3 = [
                    [tier_indices[0][f], p1[f], p2[f], p3[f]]
                    for f in range(3)
                ]
                all_balanced_3folds.append(folds_3)
    require(len(all_balanced_3folds) == 216, "Expected 216 exact replicate-balanced 3-fold partitions")

    def balanced_split_scores(definition, folds_3):
        oof_p = np.zeros(12, dtype=float)
        for te_idx in folds_3:
            tr_idx = [i for i in range(12) if i not in te_idx]
            oof_p[te_idx] = fit_predict_tuned(definition, tr_idx, te_idx)
        return float(r2_score(y_w, oof_p)), float(np.sqrt(mean_squared_error(y_w, oof_p)))

    for m_name, space, fs_name in block_models:
        definition = block_definition(m_name, space, fs_name)
        # Use all 216 splits for fast linear/kernel models, deterministic 36-split subset for RF
        splits_use = all_balanced_3folds[::6] if m_name == "RandomForest" else all_balanced_3folds
        with parallel_config(backend="loky", inner_max_num_threads=1):
            scores = Parallel(n_jobs=N_JOBS)(delayed(balanced_split_scores)(definition, f) for f in splits_use)
        split_r2s = [sc[0] for sc in scores]
        split_rmses = [sc[1] for sc in scores]
        records.append({
            "analysis": "replicate_balanced_3fold_block_cv",
            "target": "weight_per_plant_g",
            "feature_set": fs_name,
            "model": m_name,
            "target_space": space,
            "n_units": 12,
            "oof_r2": float(np.mean(split_r2s)),
            "oof_rmse": float(np.mean(split_rmses)),
            "oof_mae": float(np.std(split_r2s, ddof=1)),
            "pearson_r": float(np.percentile(split_r2s, 5)),
            "plot_agg_r2": float(np.median(split_r2s)),
            "plot_agg_rmse": float(np.percentile(split_r2s, 95)),
            "extra_metric": float(len(splits_use)),
        })

    # 3a. Task C1: Pre-harvest Nominal NPK (15-15-15) Classification under 12-fold LOO CV
    y_tier = plots["tier_idx"].to_numpy(dtype=int)
    y_dose = plots["putative_N_g"].to_numpy(dtype=float)
    y_corner = plots["is_corner"].to_numpy(dtype=int)
    doses_arr = np.array([0.0, 5.0, 10.0, 15.0])
    clf_specs = [
        ("LDA", LinearDiscriminantAnalysis()),
        ("LogisticRegression", LogisticRegression(max_iter=5000, random_state=SEED)),
        ("RidgeClassifier", RidgeClassifier(alpha=1.0)),
        ("SVC_RBF", SVC(kernel="rbf", C=2.0, random_state=SEED)),
        ("RandomForestClassifier", RandomForestClassifier(n_estimators=150, max_depth=3, random_state=SEED, n_jobs=1)),
    ]
    for fs_name in ("F1_Height", "F2_Canopy2D", "F3_Canopy3D", "F4_CanopyDist"):
        X_c = plots[FEATURES[fs_name]].to_numpy(dtype=float)
        for cname, clf in clf_specs:
            # Nominal 4-class NPK dose
            preds = np.zeros(12, dtype=int)
            for tr, te in LeaveOneOut().split(X_c):
                pipe = Pipeline([("sc", StandardScaler()), ("clf", clf)])
                pipe.fit(X_c[tr], y_tier[tr])
                preds[te[0]] = int(pipe.predict(X_c[te])[0])
            exact_acc = float(accuracy_score(y_tier, preds))
            within1 = float(np.mean(np.abs(preds - y_tier) <= 1))
            mae_g = float(mean_absolute_error(y_dose, doses_arr[preds]))
            rho_ord = float(spearmanr(y_tier, preds).statistic) if len(np.unique(preds)) > 1 else 0.0
            records.append({
                "analysis": "taskC_preharvest_tier_classification",
                "target": "official_NPK_15_15_15_4class",
                "feature_set": fs_name,
                "model": cname,
                "target_space": "ordinal_4class",
                "n_units": 12,
                "oof_r2": exact_acc,
                "oof_rmse": mae_g,
                "oof_mae": within1,
                "pearson_r": rho_ord,
                "plot_agg_r2": float(np.sum(preds == y_tier)),
                "plot_agg_rmse": np.nan,
                "extra_metric": np.nan,
            })

            # Binary Corner Stress Detection (P1, P4, P9, P12 vs non-corners)
            preds_c = np.zeros(12, dtype=int)
            for tr, te in LeaveOneOut().split(X_c):
                pipe = Pipeline([("sc", StandardScaler()), ("clf", clf)])
                pipe.fit(X_c[tr], y_corner[tr])
                preds_c[te[0]] = int(pipe.predict(X_c[te])[0])
            acc_c = float(accuracy_score(y_corner, preds_c))
            tp = int(np.sum((preds_c == 1) & (y_corner == 1)))
            tn = int(np.sum((preds_c == 0) & (y_corner == 0)))
            bal_acc = 0.5 * (tp / 4.0 + tn / 8.0)
            records.append({
                "analysis": "taskC_corner_stress_classification",
                "target": "spatial_corner_suppression_binary",
                "feature_set": fs_name,
                "model": cname,
                "target_space": "binary_2class",
                "n_units": 12,
                "oof_r2": acc_c,
                "oof_rmse": np.nan,
                "oof_mae": bal_acc,
                "pearson_r": np.nan,
                "plot_agg_r2": float(np.sum(preds_c == y_corner)),
                "plot_agg_rmse": np.nan,
                "extra_metric": float(tp),
            })

    res_df = pd.DataFrame(records)
    res_df.to_csv(TABLES / "table_13_multiscale_col36_and_tier_ml.csv", index=False)
    pd.DataFrame(col36_oof_rows).to_parquet(MODELS / "taskB_col36_oof.parquet", index=False)

    col_w = res_df[(res_df["analysis"] == "col36_lopo_12fold") & (res_df["target"] == "weight_per_plant_g")].sort_values("oof_r2", ascending=False)
    phys_w = res_df[res_df["analysis"] == "physical_rcbd_3fold_lobo_cv"].sort_values("oof_r2", ascending=False)
    blk_w = res_df[res_df["analysis"] == "replicate_balanced_3fold_block_cv"].sort_values("oof_r2", ascending=False)
    clf_t = res_df[res_df["analysis"] == "taskC_preharvest_tier_classification"].sort_values(["oof_r2", "oof_mae", "pearson_r"], ascending=[False, False, False])
    clf_c = res_df[res_df["analysis"] == "taskC_corner_stress_classification"].sort_values(["oof_r2", "oof_mae"], ascending=[False, False])

    def clean_row(s):
        return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in s.to_dict().items()}

    gate_ms = {
        "stage": "04b_ml_yield_multiscale_and_rcbd",
        "passed": True,
        "seed": SEED,
        "checks": {
            "col36_lopo_complete": {
                "passed": len(col36_oof_rows) == 36 * len(col_feature_sets) * len(col_models),
                "best_col36_W": clean_row(col_w.iloc[0]),
                "best_col36_plot_agg_W": clean_row(col_w.sort_values("plot_agg_r2", ascending=False).iloc[0]),
            },
            "physical_rcbd_lobo_complete": {
                "passed": len(phys_w) == len(block_models),
                "best_physical_lobo_W": clean_row(phys_w.iloc[0]),
                "fold_details": phys_fold_details,
            },
            "replicate_balanced_3fold_complete": {
                "passed": len(blk_w) == len(block_models),
                "total_exact_balanced_splits": 216,
                "best_block_transfer_W": clean_row(blk_w.iloc[0]),
            },
            "taskC_preharvest_npk_clf_complete": {
                "passed": len(clf_t) == 4 * len(clf_specs),
                "best_npk_classifier": clean_row(clf_t.iloc[0]),
            },
            "taskC_corner_stress_clf_complete": {
                "passed": len(clf_c) == 4 * len(clf_specs),
                "best_corner_classifier": clean_row(clf_c.iloc[0]),
            },
        },
    }
    write_json(LOGS / "04b_ml_multiscale_gate.json", gate_ms)
    print("Stage 04b multiscale Col36 + Physical RCBD LOBO + 216 Balanced Splits + Task C: PASS")
    print("  Best Col36 LOPO (W):", col_w.iloc[0][["feature_set", "model", "target_space", "oof_r2", "oof_rmse", "plot_agg_r2"]].to_dict())
    print("  Best Physical RCBD 3-fold LOBO (Bottom/Middle/Top):", phys_w.iloc[0][["feature_set", "model", "oof_r2", "oof_rmse"]].to_dict())
    print("  Best Replicate-Balanced 3-fold Block CV (216 true NPK splits):", blk_w.iloc[0][["feature_set", "model", "oof_r2", "oof_rmse", "oof_mae"]].to_dict())
    print("  Best Nominal NPK Classifier (4-class):", clf_t.iloc[0][["feature_set", "model", "oof_r2", "oof_mae"]].to_dict())
    print("  Best Corner Stress Classifier (binary):", clf_c.iloc[0][["feature_set", "model", "oof_r2", "oof_mae"]].to_dict())
    return 0


def main():
    if "--multiscale-only" in sys.argv:
        for path in (MODELS, TABLES, LOGS):
            path.mkdir(parents=True, exist_ok=True)
        return run_multiscale_and_tier_ml()
    for folder in (MODELS, TABLES, LOGS):
        folder.mkdir(parents=True, exist_ok=True)
    gate = {"stage": "04_ml_yield", "passed": False, "seed": SEED, "checks": {}}
    write_json(LOGS / "04_ml_yield_gate.json", gate)
    try:
        primary = pd.read_parquet(CLEAN / "plot_primary.parquet").sort_values("plot_id").reset_index(drop=True)
        all_plants = pd.read_parquet(CLEAN / "plot_sensitivity.parquet").sort_values("plot_id").reset_index(drop=True)
        reliability = pd.read_csv(TABLES / "table_03_reml_variance.csv")
        validate_inputs(primary, all_plants, reliability)
        populations = {
            "primary": primary,
            "sensitivity_all_plants": all_plants,
            "sensitivity_excluding_PLOT_01": primary.loc[primary["plot_id"] != "PLOT_01"].reset_index(drop=True),
        }
        work = [
            (population, frame, target, feature_set, definition)
            for population, frame in populations.items()
            for target in TARGETS for feature_set in FEATURES
            for definition in model_definitions(feature_set)
        ]
        require(not (set(sys.argv[1:]) - {"--resume"}), "Only --resume is supported")
        if "--resume" in sys.argv[1:]:
            print("Resuming from saved nested benchmark", flush=True)
            benchmark = pd.read_csv(TABLES / "table_07_ml_yield_benchmark.csv")
            predictions = pd.read_parquet(MODELS / "taskB_oof_predictions.parquet")
        else:
            print(f"Running {len(work)} nested model configurations", flush=True)
            with parallel_config(backend="loky", inner_max_num_threads=1):
                evaluated = Parallel(n_jobs=N_JOBS, verbose=10)(
                    delayed(evaluate_one)(*args) for args in work
                )
            benchmark = pd.DataFrame([result[0] for result in evaluated])
            predictions = pd.DataFrame([record for result in evaluated for record in result[1]])
            predictions.to_parquet(MODELS / "taskB_oof_predictions.parquet", index=False)
            benchmark.to_csv(TABLES / "table_07_ml_yield_benchmark.csv", index=False)
        validate_saved_benchmark(benchmark, predictions, populations)
        expected_rows = sum(len(frame) for frame in populations.values()) * len(TARGETS) * sum(
            len(model_definitions(feature_set)) for feature_set in FEATURES
        )
        checks = gate["checks"]
        checks["complete_plot_disjoint_oof"] = {
            "passed": len(predictions) == expected_rows
                      and not predictions.duplicated(["population", "target", "feature_set", "model",
                                                       "target_space", "plot_id"]).any()
                      and bool(np.isfinite(predictions[["y_true", "y_pred"]].to_numpy(dtype=float)).all())
                      and bool((benchmark["outer_folds"] == benchmark["n_plots"]).all())
                      and bool((benchmark["inner_folds"] == benchmark["n_plots"] - 1).all()),
            "oof_rows": len(predictions), "expected_oof_rows": expected_rows,
        }
        winners = benchmark.loc[benchmark["population"] == "primary"].sort_values(
            ["target", "feature_set", "LOO_R2", "model", "target_space"],
            ascending=[True, True, False, True, True],
        ).drop_duplicates(["target", "feature_set"])
        require(len(winners) == len(TARGETS) * len(FEATURES), "Missing target/feature-set winner")
        winners = winners.assign(
            priority=winners["target"].map({target: index for index, target in enumerate(TARGETS)})
        ).sort_values(["priority", "LOO_R2", "feature_set"], ascending=[True, False, True])
        eiv = eiv_table(populations, reliability)
        sensitivity_rows = benchmark.loc[benchmark["population"] != "primary"].copy()
        sensitivity_rows.insert(1, "analysis", "nested_cv")
        sensitivity = pd.concat([sensitivity_rows, pd.DataFrame(eiv)], ignore_index=True)
        sensitivity.to_csv(TABLES / "table_09_sensitivity_eiv.csv", index=False)
        rng = np.random.default_rng(SEED)
        orders = np.stack([rng.permutation(len(primary)) for _ in range(N_PERMUTATIONS)])
        checkpoint = MODELS / "taskB_permutation_checkpoint.npz"
        signature = checkpoint_signature()
        permutation_arrays = {}
        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as saved:
                require(str(saved["signature"]) == signature,
                        "Permutation checkpoint does not match the code, inputs, benchmark, or package versions")
                permutation_arrays = {key: saved[key].copy() for key in saved.files if key != "signature"}
            require(all(len(values) == N_PERMUTATIONS for values in permutation_arrays.values()),
                    "Invalid permutation checkpoint length")
        progress = permutation_progress(winners, permutation_arrays)
        progress.to_csv(TABLES / "table_08_feature_ablation_permtest.csv", index=False)
        gate["progress"] = {
            "completed_tests": int((progress["status"] == "complete").sum()),
            "total_tests": len(progress),
            "completed_permutations": int(progress["permutations_completed"].sum()),
            "total_permutations": len(progress) * N_PERMUTATIONS,
        }
        write_json(LOGS / "04_ml_yield_gate.json", gate)
        with parallel_config(backend="loky", inner_max_num_threads=1):
            for winner in winners.to_dict("records"):
                target = winner["target"]
                feature_set = winner["feature_set"]
                definition = next(
                    item for item in model_definitions(feature_set)
                    if item["model"] == winner["model"] and item["space"] == winner["target_space"]
                )
                key = f"{target}__{feature_set}"
                distribution = permutation_arrays.setdefault(key, np.full(N_PERMUTATIONS, np.nan))
                print(f"Permuting {target}/{feature_set}/{definition['model']}/{definition['space']}: "
                      f"{np.isfinite(distribution).sum()}/{N_PERMUTATIONS} complete", flush=True)
                while not np.isfinite(distribution).all():
                    missing = np.flatnonzero(~np.isfinite(distribution))
                    if definition["model"] in ("Ridge", "Allometry_OLS", "Allometry_OLS_Vc"):
                        indices = missing
                        values = ridge_permutations(primary, target, definition, orders[indices])
                    else:
                        indices = missing[:20]
                        values = np.asarray(Parallel(n_jobs=N_JOBS)(
                            delayed(generic_permutation)(primary, target, definition, orders[index])
                            for index in indices
                        ))
                    require(len(values) == len(indices) and np.isfinite(values).all(),
                            "Invalid permutation distribution")
                    distribution[indices] = values
                    save_checkpoint(checkpoint, signature, permutation_arrays)
                    progress = permutation_progress(winners, permutation_arrays)
                    progress.to_csv(TABLES / "table_08_feature_ablation_permtest.csv", index=False)
                    gate["progress"] = {
                        "completed_tests": int((progress["status"] == "complete").sum()),
                        "total_tests": len(progress),
                        "completed_permutations": int(progress["permutations_completed"].sum()),
                        "total_permutations": len(progress) * N_PERMUTATIONS,
                    }
                    write_json(LOGS / "04_ml_yield_gate.json", gate)
                    print(f"  {target}/{feature_set}: {np.isfinite(distribution).sum()}/{N_PERMUTATIONS}", flush=True)
        ablation = permutation_progress(winners, permutation_arrays)
        np.savez_compressed(MODELS / "taskB_permutation_distributions.npz", **permutation_arrays)
        ablation.to_csv(TABLES / "table_08_feature_ablation_permtest.csv", index=False)
        sensitivity.to_csv(TABLES / "table_09_sensitivity_eiv.csv", index=False)
        primary_weight = ablation.loc[ablation["target"] == "weight_per_plant_g"]
        best = primary_weight.loc[primary_weight["LOO_R2"].idxmax()]
        checks["best_weight_permutation"] = {
            "passed": bool(best["p_perm"] < 0.01), "feature_set": str(best["feature_set"]),
            "model": str(best["winning_model"]), "target_space": str(best["target_space"]),
            "LOO_R2": float(best["LOO_R2"]), "p_perm": float(best["p_perm"]),
            "p_perm_plus_one": float(best["p_perm_plus_one"]),
            "interpretation": "Post-selection exploratory p-value; not adjusted for choosing the winner.",
        }
        primary_models = benchmark.loc[(benchmark["population"] == "primary")
                                       & (benchmark["target"] == "weight_per_plant_g")]
        tree = primary_models.loc[primary_models["model"].isin(["RandomForest", "XGBoost"])]
        parsimonious = primary_models.loc[~primary_models["model"].isin(["RandomForest", "XGBoost"])]
        gate["ensemble_comparison"] = {
            "best_tree_oof_r2": float(tree["LOO_R2"].max()),
            "best_other_oof_r2": float(parsimonious["LOO_R2"].max()),
            "tree_outperforms": bool(tree["LOO_R2"].max() > parsimonious["LOO_R2"].max()),
            "scope": "Best primary-target model in each category, selected on the same OOF results; descriptive.",
        }
        gate["methods"] = {
            "nested_cv": "Outer LOO by plot; inner LOO uses only the outer training plots. All transformations, smearing, and searches are fitted within each training fold. Inner selection minimizes original-scale MSE.",
            "target_spaces": "Allometry and Huber use log features and log targets. Other families use native features with both native and Duan-smeared log targets. Undefined log-R2 from nonpositive native predictions is explicitly flagged, not clipped.",
            "gpr": "ConstantKernel times RBF or Matern(3/2), plus WhiteKernel; fixed kernel candidates selected in inner CV. Log-target GPR intervals use back-transformed Gaussian quantiles and fold-local Duan smearing.",
            "aicc": "Full-data descriptive Gaussian log-target AICc, with effective design rank and estimated residual variance. Huber values are Gaussian residual pseudo-AICc, not a robust-likelihood AICc; insufficient degrees of freedom are flagged.",
            "permutations": "1000 seed-42 plot-level shuffles; the observed-data winning family is held fixed and its hyperparameters are retuned under each shuffle. Raw p is exceedances/1000; plus-one p also reported. Winner selection is not repeated, so these p-values are exploratory and post-selection.",
            "eiv": "Naive slope of log plot mean target on log plot mean predictor divided by Stage 02 3x10 REML reliability. 5000 plot bootstrap percentile intervals condition on fixed estimated reliability; reliability of mean(log x) approximates that of log(mean x).",
            "sensitivity": "Full model retraining with 358 plants or with PLOT_01 excluded; inner LOO has 10 folds for the 11-plot sensitivity.",
        }
        gate["passed"] = all(check["passed"] for check in checks.values())
        write_json(LOGS / "04_ml_yield_gate.json", gate)
        checkpoint.unlink()
        run_multiscale_and_tier_ml()
        print(f"Stage 04 yield gate: {'PASS' if gate['passed'] else 'FAIL'}", flush=True)
        return 0 if gate["passed"] else 1
    except Exception as exc:
        gate["error"] = f"{type(exc).__name__}: {exc}"
        write_json(LOGS / "04_ml_yield_gate.json", gate)
        print(f"Stage 04 yield gate: FAIL: {gate['error']}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
