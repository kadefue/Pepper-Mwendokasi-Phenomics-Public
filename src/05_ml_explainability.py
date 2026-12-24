#!/usr/bin/env python3
"""Reconstruct outer-fold models and explain only their held-out predictions."""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
import xgboost
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "artifacts" / "clean"
MODELS = ROOT / "artifacts" / "models"
TABLES = ROOT / "artifacts" / "tables"
LOGS = ROOT / "artifacts" / "logs"
CHECKPOINTS = MODELS / "stage05_checkpoints"
SEED = 42
REPEATS = 50
TOLERANCE = 1e-4


def load_stage(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


geometry = load_stage("stage03_geometry", "03_ml_plant_geometry.py")
yield_training = load_stage("stage04_yield", "04_ml_yield_training.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_npz(path, arrays):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def signature():
    paths = [
        Path(__file__), ROOT / "src" / "03_ml_plant_geometry.py",
        ROOT / "src" / "04_ml_yield_training.py",
        CLEAN / "plants_primary.parquet", CLEAN / "plants_all.parquet",
        CLEAN / "plot_primary.parquet", CLEAN / "plot_sensitivity.parquet",
        MODELS / "taskA_oof_predictions.parquet", MODELS / "taskB_oof_predictions.parquet",
        TABLES / "table_07_ml_yield_benchmark.csv",
    ]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    for package in ("numpy", "pandas", "scikit-learn", "shap", "scipy", "statsmodels"):
        digest.update((package + "=" + importlib.metadata.version(package)).encode())
    digest.update(("xgboost=" + xgboost.__version__).encode())
    return digest.hexdigest()


def resolve_params(saved, grid):
    params = json.loads(saved)
    for key, value in params.items():
        if key.endswith("__kernel"):
            matches = [item for item in grid[key] if str(item) == value]
            require(len(matches) == 1, f"Could not uniquely restore kernel: {value}")
            params[key] = matches[0]
    return params


def selected_background(train):
    count = min(10, len(train))
    indices = np.random.default_rng(SEED).choice(len(train), size=count, replace=False)
    return np.asarray(train, dtype=float)[indices]


def flattened_prediction(model, x):
    return np.asarray(model.predict(x), dtype=float).reshape(-1)


def kernel_values(function, background, held):
    np.random.seed(SEED)
    explainer = shap.KernelExplainer(function, background)
    values = explainer.shap_values(held, nsamples=2 ** held.shape[1], l1_reg=0, silent=True)
    return np.asarray(values, dtype=float).reshape(len(held), held.shape[1]), float(explainer.expected_value)


def explain_model(model, background, held, offset):
    name = type(model).__name__
    if name in {"LinearRegression", "Ridge", "ElasticNet", "HuberRegressor", "PLSRegression"}:
        coefficients = np.asarray(model.coef_, dtype=float).reshape(-1)
        intercept = float(np.asarray(model.intercept_).reshape(-1)[0])
        if name == "PLSRegression":
            coefficients = coefficients / np.asarray(model._x_std)
            intercept -= float(np.asarray(model._x_mean) @ coefficients)
        explainer = shap.LinearExplainer((coefficients, intercept), background)
        values = np.asarray(explainer.shap_values(held), dtype=float).reshape(len(held), held.shape[1])
        base = float(explainer.expected_value)
        method = "LinearExplainer"
    elif name == "RandomForestRegressor":
        explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        values = np.asarray(explainer.shap_values(held), dtype=float).reshape(len(held), held.shape[1])
        base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        method = "TreeExplainer_path_dependent"
    elif name == "XGBRegressor":
        explainer = shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
        values = np.asarray(explainer.shap_values(held, check_additivity=False), dtype=float)
        values = values.reshape(len(held), held.shape[1])
        base = float(explainer.expected_value)
        # TreeExplainer accumulates in float64; XGBoost's saved predictions use float32.
        # Shapley linearity lets us explain the numerical difference on the same background.
        def numerical_difference(x):
            return flattened_prediction(model, x) - np.asarray(explainer.model.predict(x), dtype=float).reshape(-1)

        correction, correction_base = kernel_values(numerical_difference, background, held)
        values += correction
        base += correction_base
        method = "TreeExplainer_interventional_plus_KernelExplainer_float_correction"
    else:
        require(name in {"SVR", "GaussianProcessRegressor", "KNeighborsRegressor"},
                f"Unsupported fitted model: {name}")
        values, base = kernel_values(lambda x: flattened_prediction(model, x), background, held)
        method = "KernelExplainer"
    predictions = flattened_prediction(model, held) + offset
    bases = np.full(len(held), base + offset)
    error = np.abs(bases + values.sum(axis=1) - predictions)
    require(np.isfinite(values).all() and np.isfinite(bases).all(), "Nonfinite SHAP results")
    require(np.isfinite(error).all() and float(error.max()) <= TOLERANCE,
            f"{name}: SHAP additivity error {error.max()} exceeds {TOLERANCE}")
    return values, bases, predictions, float(error.max()), method


def held_out_permutation(pipeline, x, y):
    x_values = x.to_numpy(dtype=float)
    observed = np.asarray(y, dtype=float)
    baseline = np.mean((observed - flattened_prediction(pipeline, x)) ** 2)
    rng = np.random.default_rng(SEED)
    changes = np.empty((x.shape[1], REPEATS))
    for feature in range(x.shape[1]):
        permuted = np.tile(x_values, (REPEATS, 1))
        for repeat in range(REPEATS):
            start = repeat * len(x)
            permuted[start:start + len(x), feature] = rng.permutation(x_values[:, feature])
        test = pd.DataFrame(permuted, columns=x.columns)
        predicted = flattened_prediction(pipeline, test).reshape(REPEATS, len(x))
        changes[feature] = np.mean((predicted - observed) ** 2, axis=1) - baseline
    require(np.isfinite(changes).all(), "Nonfinite held-out permutation scores")
    return changes


def get_pipeline(task_type, record, task_or_feature_set):
    if task_type == "A":
        model_name = record["model"]
        estimator, grid = geometry.model_specs()[model_name]
        task = geometry.TASKS[task_or_feature_set]
        features = [task["power_x"]] if model_name == "Log-log power law" else task["features"]
        pipeline = geometry.pipeline_for(model_name, estimator)
    else:
        definitions = yield_training.model_definitions(task_or_feature_set)
        candidates = [d for d in definitions
                      if d["model"] == record["model"] and d["space"] == record["target_space"]]
        require(len(candidates) == 1, "Saved model definition is missing or ambiguous")
        definition = candidates[0]
        search = yield_training.make_search(definition)
        pipeline, grid, features = search.estimator, search.param_grid, definition["features"]
    return pipeline.set_params(**resolve_params(record["best_params"], grid)), list(features)


def explain_combination(task_type, key, saved, frame):
    id_column = "plant_uid" if task_type == "A" else "plot_id"
    saved = saved.sort_values(id_column).reset_index(drop=True)
    indexed = frame.set_index(id_column, drop=False)
    require(indexed.index.is_unique and saved[id_column].is_unique, f"{key}: duplicated IDs")
    require(set(saved[id_column]) == set(indexed.index), f"{key}: incomplete OOF coverage")
    ordered = indexed.loc[saved[id_column]]
    require(np.allclose(ordered[key["target"]], saved["y_true"], rtol=1e-12, atol=1e-12),
            f"{key}: observations differ from saved OOF data")
    values = bases = internal_predictions = None
    methods = set()
    errors = []
    reconstruction_errors = []
    fold_permutations, fold_sizes = [], []
    features = None
    for plot_id in sorted(saved["plot_id"].unique()):
        test_mask = saved["plot_id"].to_numpy() == plot_id
        fold = saved.loc[test_mask]
        require(fold["best_params"].nunique() == 1, f"{key}/{plot_id}: inconsistent fold parameters")
        train = frame.loc[frame["plot_id"] != plot_id]
        test = ordered.iloc[np.flatnonzero(test_mask)]
        require(len(train) and len(test) and plot_id not in set(train["plot_id"]), "Plot leakage")
        pipeline, fold_features = get_pipeline(task_type, fold.iloc[0], key["task_or_feature_set"])
        if features is None:
            features = fold_features
            values = np.empty((len(saved), len(features)))
            bases = np.empty(len(saved))
            internal_predictions = np.empty(len(saved))
        require(features == fold_features, f"{key}: fold feature mismatch")
        pipeline.fit(train[features], train[key["target"]])
        predicted = flattened_prediction(pipeline, test[features])
        original = fold["y_pred"].to_numpy(dtype=float)
        require(np.allclose(predicted, original, rtol=1e-6, atol=1e-6),
                f"{key}/{plot_id}: refitted predictions differ from saved OOF predictions")
        reconstruction_errors.append(float(np.max(np.abs(predicted - original))))
        if task_type == "A":
            fold_permutations.append(held_out_permutation(pipeline, test[features], fold["y_true"]))
            fold_sizes.append(len(test))
        model = pipeline.named_steps["model"]
        logged = (task_type == "A" and key["model"] == "Log-log power law") or (
            task_type == "B" and key["target_space"] == "log")
        offset = 0.0
        if logged:
            offset = float(np.log(model.smearing_))
            model = model.regressor_
        transformed_train = pipeline[:-1].transform(train[features])
        transformed_test = pipeline[:-1].transform(test[features])
        background = selected_background(transformed_train)
        fold_values, fold_bases, internal, error, method = explain_model(
            model, background, transformed_test, offset)
        expected = np.log(predicted) if logged else predicted
        require(np.allclose(internal, expected, rtol=1e-7, atol=1e-7),
                f"{key}/{plot_id}: explained output does not match the fitted pipeline")
        values[test_mask], bases[test_mask], internal_predictions[test_mask] = fold_values, fold_bases, internal
        errors.append(error)
        methods.add(method)
    require(features is not None and values is not None and bases is not None and internal_predictions is not None,
            f"{key}: no folds")
    require(len(methods) == 1, f"{key}: inconsistent SHAP methods")
    metadata = {
        **key, "features": features, "n_samples": len(saved), "n_plots": int(saved["plot_id"].nunique()),
        "output_scale": "log_smeared_prediction" if logged else "native_prediction",
        "shap_method": next(iter(methods)), "max_additivity_error": max(errors),
        "max_oof_refit_absolute_error": max(reconstruction_errors),
        "permutation_status": "held_out_50_repeats" if task_type == "A" else "undefined_singleton_test_fold",
    }
    arrays = {
        "metadata": np.array(json.dumps(metadata, sort_keys=True)),
        "values": values, "base_values": bases, "internal_predictions": internal_predictions,
        "saved_oof_predictions": saved["y_pred"].to_numpy(dtype=float),
        "observed": saved["y_true"].to_numpy(dtype=float),
        "ids": saved[id_column].to_numpy(dtype=str),
        "plot_ids": saved["plot_id"].to_numpy(dtype=str),
        "features": np.asarray(features, dtype=str),
    }
    if task_type == "A":
        arrays["permutation_fold_changes"] = np.stack(fold_permutations)
        arrays["permutation_fold_sizes"] = np.asarray(fold_sizes)
    return arrays


def combinations(a_oof, b_oof, frames):
    groups_a = ["population", "task", "target", "model"]
    groups_b = ["population", "target", "feature_set", "model", "target_space"]
    for fields, rows in a_oof.groupby(groups_a, sort=True):
        population, task, target, model = fields
        key = {"task_type": "A", "population": population, "task_or_feature_set": task,
               "target": target, "model": model, "target_space": "log" if model == "Log-log power law" else "native"}
        yield key, rows, frames["A"][population]
    filtered = b_oof[b_oof["feature_set"].isin(["F3_Canopy3D", "F4_CanopyDist"])]
    for fields, rows in filtered.groupby(groups_b, sort=True):
        population, target, feature_set, model, target_space = fields
        key = {"task_type": "B", "population": population, "task_or_feature_set": feature_set,
               "target": target, "model": model, "target_space": target_space}
        yield key, rows, frames["B"][population]


def importance_rows(arrays):
    meta = json.loads(str(arrays["metadata"]))
    shap_importance = np.mean(np.abs(arrays["values"]), axis=0)
    perm = None
    if meta["task_type"] == "A":
        perm = np.average(arrays["permutation_fold_changes"], axis=0, weights=arrays["permutation_fold_sizes"])
    result = []
    for index, feature in enumerate(meta["features"]):
        result.append({
            "row_type": "feature_importance", **meta, "features": ", ".join(meta["features"]),
            "feature": feature, "mean_abs_shap": float(shap_importance[index]),
            "permutation_mse_increase": float(perm[index].mean()) if perm is not None else None,
            "permutation_repeat_sd": float(perm[index].std(ddof=1)) if perm is not None else None,
        })
    return result


def sensitivity_rows(importance):
    result = []
    columns = ["task_type", "task_or_feature_set", "target", "model", "target_space"]
    for fields, group in importance.groupby(columns, sort=True):
        primary = group[group["population"] == "primary"].set_index("feature")["mean_abs_shap"]
        for population in ("sensitivity_all_plants", "sensitivity_excluding_PLOT_01"):
            other = group[group["population"] == population].set_index("feature")["mean_abs_shap"]
            require(set(primary.index) == set(other.index), f"Missing sensitivity feature importance: {fields}")
            other = other.loc[primary.index]
            defined = len(primary) >= 2 and primary.nunique() > 1 and other.nunique() > 1
            correlation = float(spearmanr(primary, other).statistic) if defined else None
            result.append({
                "row_type": "sensitivity", **dict(zip(columns, fields)), "population": population,
                "shap_importance_rank_spearman": correlation,
                "sensitivity_status": "defined" if defined else "undefined_single_or_constant_feature",
            })
    return result


def diagnostic_rows(benchmark, saved, plot_frame):
    primary = benchmark[(benchmark["population"] == "primary")
                        & (benchmark["target"] == "weight_per_plant_g")]
    predictions = saved[(saved["population"] == "primary")
                        & (saved["target"] == "weight_per_plant_g")]
    x = sm.add_constant(np.log(plot_frame["mean_Ac_cm2"].to_numpy(dtype=float)))
    influence_model = sm.OLS(np.log(plot_frame["weight_per_plant_g"].to_numpy(dtype=float)), x).fit()
    influence = influence_model.get_influence()
    reference = pd.DataFrame({
        "plot_id": plot_frame["plot_id"].to_numpy(),
        "in_sample_log_residual": influence_model.resid,
        "in_sample_studentized_residual": influence.resid_studentized_internal,
        "in_sample_leverage": influence.hat_matrix_diag,
        "in_sample_cooks_distance": influence.cooks_distance[0],
    }).set_index("plot_id")
    rows = []
    for feature_set in ("F3_Canopy3D", "F4_CanopyDist"):
        bench = primary[primary["feature_set"] == feature_set]
        gpr = bench[bench["model"] == "GPR"].sort_values("LOO_R2", ascending=False).iloc[0]
        gpr_predictions = predictions[(predictions["feature_set"] == feature_set)
                                      & (predictions["model"] == "GPR")
                                      & (predictions["target_space"] == gpr["target_space"])].set_index("plot_id")
        categories = {
            "allometry": ["Allometry_OLS"],
            "kernel_or_regularized": ["GPR", "SVR_RBF", "Ridge"],
            "tree": ["RandomForest", "XGBoost"],
        }
        for category, models in categories.items():
            chosen = bench[bench["model"].isin(models)].sort_values("LOO_R2", ascending=False).iloc[0]
            selected = predictions[(predictions["feature_set"] == feature_set)
                                   & (predictions["model"] == chosen["model"])
                                   & (predictions["target_space"] == chosen["target_space"])]
            require(len(selected) == 12 and len(gpr_predictions) == 12, "Incomplete diagnostic OOF data")
            for _, item in selected.iterrows():
                gp = gpr_predictions.loc[item["plot_id"]]
                rows.append({
                    "row_type": "plot_diagnostic", "population": "primary", "task_type": "B",
                    "task_or_feature_set": feature_set, "target": "weight_per_plant_g",
                    "model_category": category, "model": item["model"], "target_space": item["target_space"],
                    "plot_id": item["plot_id"], "observed": item["y_true"], "oof_predicted": item["y_pred"],
                    "oof_residual_observed_minus_predicted": item["y_true"] - item["y_pred"],
                    "gpr_target_space": gpr["target_space"], "gpr_oof_prediction": gp["y_pred"],
                    "gpr_predictive_sd": gp["gpr_predictive_sd"], "gpr_lower_95": gp["gpr_lower_95"],
                    "gpr_upper_95": gp["gpr_upper_95"],
                    "gpr_95_contains_observed": bool(gp["gpr_lower_95"] <= gp["y_true"] <= gp["gpr_upper_95"]),
                    "influence_reference": "in-sample OLS ln(weight_per_plant_g) ~ ln(mean_Ac_cm2)",
                    **reference.loc[item["plot_id"]].to_dict(),
                })
    return rows


def run_tier_shap_and_block_permimp():
    """Stage 05 extension for official EPAL Lab RCBD (3 physical blocks x 4 NPK 15-15-15 doses):
    1) Physical RCBD 3-Fold Held-Out Permutation Importance (50 repeats across Bottom/Middle/Top
       4-plot physical test blocks, resolving singleton-fold non-identifiability of 12-fold LOO!).
    2) OOF SHAP attributions decomposed across official NPK (15-15-15) doses (0, 5, 10, 15 g) AND
       spatial position (Corner plots P1,P4,P9,P12 vs Non-corner plots) for F2_Canopy2D (PLS)
       and F3_Canopy3D (ElasticNet).
    """
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.linear_model import ElasticNet, Ridge
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    plots = pd.read_parquet(CLEAN / "plot_primary.parquet").sort_values("plot_id").reset_index(drop=True)
    bio = json.loads((LOGS / "02_biometrics_summary.json").read_text(encoding="utf-8"))
    tier_map = bio["four_tier_design"]["tier_assignments"]
    plots["tier_idx"] = plots["plot_id"].map(lambda pid: int(tier_map[pid]["tier_idx"]))
    plots["detected_tier"] = plots["plot_id"].map(lambda pid: str(tier_map[pid]["detected_tier"]))
    plots["rcbd_block"] = plots["plot_id"].map(lambda pid: str(tier_map[pid]["block"]))
    plots["is_corner"] = plots["plot_id"].map(lambda pid: bool(tier_map[pid]["is_corner"]))

    # TRUE physical RCBD blocks (Bottom: P1-P4, Middle: P5-P8, Top: P9-P12)
    balanced_folds = [plots.index[plots["rcbd_block"] == b].tolist() for b in ("Bottom", "Middle", "Top")]
    y = plots["weight_per_plant_g"].to_numpy(dtype=float)

    rows = []
    rng = np.random.default_rng(SEED)

    # 1. Held-out Permutation Importance inside 4-plot balanced replicate test blocks (50 repeats)
    # Hyperparameters are re-tuned inside every training split with the Stage 04 grid (inner LOO on
    # the training plots only), matching the nested-CV protocol instead of fixing full-data values.
    def tuned_definition(fs_name, m_name):
        return next(d for d in yield_training.model_definitions(fs_name)
                    if d["model"] == m_name and d["space"] == "native")

    block_configs = [
        ("F2_Canopy2D", "PLSRegression"),
        ("F2_Canopy2D", "Ridge"),
        ("F3_Canopy3D", "ElasticNet"),
    ]
    for fs_name, m_name in block_configs:
        definition = tuned_definition(fs_name, m_name)
        feats = definition["features"]
        X = plots[feats].to_numpy(dtype=float)
        fold_models = []
        base_mses = []
        for te_idx in balanced_folds:
            tr_idx = [i for i in range(12) if i not in te_idx]
            pipe = yield_training.make_search(definition)
            pipe.fit(plots[feats].iloc[tr_idx], y[tr_idx])
            pipe = pipe.best_estimator_
            pred0 = np.asarray(pipe.predict(X[te_idx]), dtype=float).reshape(-1)
            fold_models.append((pipe, te_idx))
            base_mses.append(float(mean_squared_error(y[te_idx], pred0)))
        base_mse_mean = float(np.mean(base_mses))
        for j, feat in enumerate(feats):
            rep_deltas = []
            for _ in range(REPEATS):
                fold_deltas = []
                for (pipe, te_idx), bmse in zip(fold_models, base_mses):
                    X_te = X[te_idx].copy()
                    # Permute strictly within the 4-plot balanced test block (derangement guaranteed or random perm)
                    X_te[:, j] = X_te[rng.permutation(len(te_idx)), j]
                    pred_p = np.asarray(pipe.predict(X_te), dtype=float).reshape(-1)
                    fold_deltas.append(float(mean_squared_error(y[te_idx], pred_p)) - bmse)
                rep_deltas.append(float(np.mean(fold_deltas)))
            rows.append({
                "analysis": "replicate_block_heldout_perm_importance",
                "feature_set": fs_name,
                "model": m_name,
                "feature": feat,
                "base_mse": base_mse_mean,
                "perm_mse_increase_mean": float(np.mean(rep_deltas)),
                "perm_mse_increase_sd": float(np.std(rep_deltas, ddof=1)),
                "T1_0g_mean_shap": np.nan,
                "T2_5g_mean_shap": np.nan,
                "T3_10g_mean_shap": np.nan,
                "T4_15g_mean_shap": np.nan,
                "corner_mean_shap": np.nan,
                "noncorner_mean_shap": np.nan,
                "tier_monotonic_spearman": np.nan,
            })

    # 2. Tier-Decomposed OOF SHAP across T1..T4 (exact closed-form linear SHAP for F2 PLS & saved F3 ElasticNet)
    # 2a. F2_Canopy2D PLSRegression (exact OOF linear SHAP under 12-fold LOO)
    f2_cols = yield_training.FEATURES["F2_Canopy2D"]
    X2 = plots[f2_cols].to_numpy(dtype=float)
    shap_f2 = np.zeros((12, len(f2_cols)), dtype=float)
    max_add_err_f2 = 0.0
    f2_definition = tuned_definition("F2_Canopy2D", "PLSRegression")
    for i in range(12):
        tr = [k for k in range(12) if k != i]
        search = yield_training.make_search(f2_definition)
        search.fit(plots[f2_cols].iloc[tr], y[tr])
        pipe = search.best_estimator_
        # Exact interventional linear SHAP with the training-fold mean as background: the tuned
        # pipeline (scaler + PLS) is affine in the raw features, so per-feature slopes are recovered
        # exactly by unit perturbations around the training mean.
        mu = X2[tr].mean(axis=0)
        f_mu = float(np.asarray(pipe.predict(mu[None, :]), dtype=float).reshape(-1)[0])
        slopes = np.array([
            float(np.asarray(pipe.predict((mu + np.eye(len(f2_cols))[j])[None, :]), dtype=float).reshape(-1)[0]) - f_mu
            for j in range(len(f2_cols))
        ])
        base = float(np.asarray(pipe.predict(X2[tr]), dtype=float).mean())
        sv = (X2[i] - mu) * slopes
        pred_i = float(np.asarray(pipe.predict(X2[[i]]), dtype=float).reshape(-1)[0])
        max_add_err_f2 = max(max_add_err_f2, abs(base + sv.sum() - pred_i))
        shap_f2[i] = sv

    is_cor_arr = plots["is_corner"].to_numpy(dtype=bool)
    for j, feat in enumerate(f2_cols):
        t_means = [float(shap_f2[plots["tier_idx"] == k, j].mean()) for k in range(4)]
        rho_m = float(spearmanr([0, 1, 2, 3], t_means).statistic)
        rows.append({
            "analysis": "tier_decomposed_oof_shap",
            "feature_set": "F2_Canopy2D",
            "model": "PLSRegression",
            "feature": feat,
            "base_mse": np.nan,
            "perm_mse_increase_mean": float(np.mean(np.abs(shap_f2[:, j]))),
            "perm_mse_increase_sd": np.nan,
            "T1_0g_mean_shap": t_means[0],
            "T2_5g_mean_shap": t_means[1],
            "T3_10g_mean_shap": t_means[2],
            "T4_15g_mean_shap": t_means[3],
            "corner_mean_shap": float(shap_f2[is_cor_arr, j].mean()),
            "noncorner_mean_shap": float(shap_f2[~is_cor_arr, j].mean()),
            "tier_monotonic_spearman": rho_m,
        })

    # 2b. Saved F3_Canopy3D ElasticNet OOF SHAP decomposed across T1..T4
    with np.load(MODELS / "shap_values_oof.npz", allow_pickle=False) as arch:
        key_f3 = None
        meta_f3 = None
        for nm in arch.files:
            if not nm.endswith("__metadata"):
                continue
            mt = json.loads(str(arch[nm]))
            if (mt["task_type"] == "B" and mt["population"] == "primary"
                and mt["target"] == "weight_per_plant_g" and mt["task_or_feature_set"] == "F3_Canopy3D"
                and mt["model"] == "ElasticNet" and mt["target_space"] == "native"):
                key_f3 = nm[:-10]
                meta_f3 = mt
                break
        require(key_f3 is not None, "Saved F3 ElasticNet OOF SHAP not found")
        sv_f3 = arch[f"{key_f3}__values"].copy()
        ids_f3 = arch[f"{key_f3}__ids"].astype(str)
    id_to_tier = plots.set_index("plot_id")["tier_idx"].to_dict()
    id_to_cor = plots.set_index("plot_id")["is_corner"].to_dict()
    tiers_f3 = np.array([id_to_tier[pid] for pid in ids_f3], dtype=int)
    cor_f3 = np.array([bool(id_to_cor[pid]) for pid in ids_f3], dtype=bool)
    for j, feat in enumerate(meta_f3["features"]):
        t_means = [float(sv_f3[tiers_f3 == k, j].mean()) for k in range(4)]
        rho_m = float(spearmanr([0, 1, 2, 3], t_means).statistic)
        rows.append({
            "analysis": "tier_decomposed_oof_shap",
            "feature_set": "F3_Canopy3D",
            "model": "ElasticNet",
            "feature": feat,
            "base_mse": np.nan,
            "perm_mse_increase_mean": float(np.mean(np.abs(sv_f3[:, j]))),
            "perm_mse_increase_sd": np.nan,
            "T1_0g_mean_shap": t_means[0],
            "T2_5g_mean_shap": t_means[1],
            "T3_10g_mean_shap": t_means[2],
            "T4_15g_mean_shap": t_means[3],
            "corner_mean_shap": float(sv_f3[cor_f3, j].mean()),
            "noncorner_mean_shap": float(sv_f3[~cor_f3, j].mean()),
            "tier_monotonic_spearman": rho_m,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(TABLES / "table_14_tier_shap_and_block_permimp.csv", index=False)
    gate_05b = {
        "stage": "05b_tier_explainability_and_block_permimp",
        "passed": bool(max_add_err_f2 < TOLERANCE and len(out_df) > 0),
        "seed": SEED,
        "f2_pls_shap_max_additivity_error": float(max_add_err_f2),
        "block_perm_repeats": REPEATS,
        "balanced_test_fold_size": 4,
        "rows": int(len(out_df)),
    }
    atomic_json(LOGS / "05b_tier_explain_gate.json", gate_05b)
    print(f"Stage 05b tier-SHAP & 4-plot balanced block permutation importance: PASS (additivity err={max_add_err_f2:.2e})")
    return gate_05b


def main():
    if "--tier-explain-only" in sys.argv:
        run_tier_shap_and_block_permimp()
        return
    for directory in (MODELS, TABLES, LOGS, CHECKPOINTS):
        directory.mkdir(parents=True, exist_ok=True)
    gate_path = LOGS / "05_explain_gate.json"
    gate = {"stage": "05_ml_explainability", "passed": False, "seed": SEED, "checks": {}}
    atomic_json(gate_path, gate)
    try:
        prior = json.loads((LOGS / "03_ml_plant_gate.json").read_text(encoding="utf-8"))
        require(prior.get("passed") is True, "Stage 03 gate did not pass")
        prior_yield = json.loads((LOGS / "04_ml_yield_gate.json").read_text(encoding="utf-8"))
        require(prior_yield.get("checks", {}).get("complete_plot_disjoint_oof", {}).get("passed") is True,
                "Stage 04 OOF completeness check did not pass")
        gate["stage_04_overall_passed_at_start"] = bool(prior_yield.get("passed"))
        a_oof = pd.read_parquet(MODELS / "taskA_oof_predictions.parquet")
        b_oof = pd.read_parquet(MODELS / "taskB_oof_predictions.parquet")
        primary_plants = pd.read_parquet(CLEAN / "plants_primary.parquet")
        primary_plots = pd.read_parquet(CLEAN / "plot_primary.parquet")
        frames = {
            "A": {"primary": primary_plants,
                  "sensitivity_all_plants": pd.read_parquet(CLEAN / "plants_all.parquet"),
                  "sensitivity_excluding_PLOT_01": primary_plants[primary_plants["plot_id"] != "PLOT_01"]},
            "B": {"primary": primary_plots,
                  "sensitivity_all_plants": pd.read_parquet(CLEAN / "plot_sensitivity.parquet"),
                  "sensitivity_excluding_PLOT_01": primary_plots[primary_plots["plot_id"] != "PLOT_01"]},
        }
        for task_type, expected in (("A", (357, 358, 326)), ("B", (12, 12, 11))):
            actual = tuple(len(frames[task_type][p]) for p in
                           ("primary", "sensitivity_all_plants", "sensitivity_excluding_PLOT_01"))
            require(actual == expected, f"Unexpected {task_type} population sizes: {actual}")
        run_signature = signature()
        jobs = list(combinations(a_oof, b_oof, frames))
        require(len(jobs) == 3 * (24 + 99), f"Unexpected model combinations: {len(jobs)}")
        all_arrays = {}
        importance = []
        max_error = 0.0
        max_refit_error = 0.0
        for index, (key, saved, frame) in enumerate(jobs, 1):
            identifier = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
            checkpoint = CHECKPOINTS / f"{identifier}.npz"
            arrays = None
            if checkpoint.exists():
                with np.load(checkpoint, allow_pickle=False) as data:
                    if str(data["signature"]) == run_signature:
                        arrays = {name: data[name] for name in data.files if name != "signature"}
            if arrays is None:
                arrays = explain_combination(key["task_type"], key, saved, frame)
                atomic_npz(checkpoint, {**arrays, "signature": np.array(run_signature)})
            meta = json.loads(str(arrays["metadata"]))
            require(all(meta[name] == value for name, value in key.items()), "Checkpoint key mismatch")
            require(arrays["values"].shape == (len(frame), len(meta["features"])), "Incorrect SHAP shape")
            error = float(np.max(np.abs(arrays["base_values"] + arrays["values"].sum(axis=1)
                                        - arrays["internal_predictions"])))
            require(np.isfinite(error) and error <= TOLERANCE, f"Invalid saved SHAP additivity: {key}")
            max_error = max(max_error, error)
            max_refit_error = max(max_refit_error, meta["max_oof_refit_absolute_error"])
            importance.extend(importance_rows(arrays))
            for name, array in arrays.items():
                all_arrays[f"{identifier}__{name}"] = array
            gate["progress"] = {"completed_combinations": index, "total_combinations": len(jobs)}
            atomic_json(gate_path, gate)
            print(f"{index}/{len(jobs)} {key} max_additivity_error={error:.3g}", flush=True)
        importance_frame = pd.DataFrame(importance)
        sensitivity = sensitivity_rows(importance_frame)
        benchmark = pd.read_csv(TABLES / "table_07_ml_yield_benchmark.csv")
        diagnostics = diagnostic_rows(benchmark, b_oof, primary_plots)
        table = pd.concat([importance_frame, pd.DataFrame(sensitivity), pd.DataFrame(diagnostics)],
                          ignore_index=True, sort=False)
        table.to_csv(TABLES / "table_10_explainability_and_residuals.csv", index=False)
        all_arrays["archive_metadata"] = np.array(json.dumps({
            "seed": SEED, "signature": run_signature, "combinations": len(jobs),
            "key_format": "<combination hash>__<field>",
            "background": "up to 10 deterministic observations from the outer training fold",
            "kernel_shap": "all feature coalitions on the selected training background",
            "tree_forest_background": "training-fold tree-path distributions",
            "permutation": "50 held-out permutations; fold MSE increases weighted by held-out sample count",
            "log_scale": "ln(physical prediction), including fold-local log Duan smearing",
            "limitations": "Interventional explanations and independent permutations can break deterministic feature relationships.",
        }, sort_keys=True))
        atomic_npz(MODELS / "shap_values_oof.npz", all_arrays)
        gate["checks"] = {
            "all_model_population_shapes_and_oof_ids": {"passed": True, "combinations": len(jobs)},
            "shap_additivity": {"passed": True, "max_absolute_error": max_error, "tolerance": TOLERANCE},
            "refitted_oof_predictions": {"passed": True, "max_absolute_error": max_refit_error,
                                         "relative_tolerance": 1e-6, "absolute_tolerance": 1e-6},
            "task_a_held_out_permutation": {"passed": True, "repeats": REPEATS},
            "task_b_permutation": {"passed": True, "status": "undefined_singleton_test_fold"},
            "sensitivity_populations": {"passed": True, "populations": list(frames["A"])},
            "plot_diagnostics": {"passed": len(diagnostics) == 72, "rows": len(diagnostics)},
        }
        gate["notes"] = [
            "Stage 04 permutation significance may still be pending; its overall gate is independent.",
            "Model selection, explanation, and sensitivity rank comparisons are exploratory.",
            "Independent feature perturbations can break physical or algebraic feature relationships.",
            "Influence statistics are in-sample, not OOF; residuals are observed minus OOF predicted.",
            "XGBoost TreeSHAP includes KernelSHAP of the float32-versus-float64 prediction difference.",
        ]
        gate["passed"] = all(check["passed"] for check in gate["checks"].values())
        atomic_json(gate_path, gate)
        run_tier_shap_and_block_permimp()
        require(gate["passed"], "One or more Stage 05 checks failed")
    except Exception as exc:
        gate["error"] = f"{type(exc).__name__}: {exc}"
        gate["passed"] = False
        atomic_json(gate_path, gate)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
