#!/usr/bin/env python3
"""Stage 04c: selection-honest validation and spatial-confounding audit of plot-level yield ML.

Stage 04 tunes hyperparameters inside nested LOO, but the reported "winner" is then chosen as
the best of 65 (family x target-space x feature-set) configurations on those same outer-fold
predictions. That maximum is optimistically biased (winner's curse). This stage reports:

1. Selection-honest nested LOO: in every outer fold, the configuration (family, target space and,
   for the global pool, feature set) is chosen by inner LOO MSE on the 11 training plots only,
   then refitted and used to predict the held-out plot. Pools: each feature set, and all 65.
2. Selection-honest physical leave-one-block-out CV with the same in-fold selection.
3. A spatial baseline that uses only the binary outer-corner indicator (LOO group means), plus
   corner-plus-log-canopy-area OLS, to show how much of the plot-level R2 the post hoc corner
   contrast alone explains.
4. Performance of the reported winner inside the 8 non-corner plots, and plot-mean canopy-yield
   correlations inside non-corner plots.
5. Paired plot-bootstrap 95% intervals for R2 differences between the reported winner and the
   other modality winners and the corner baseline (conditional on the saved OOF predictions).

Outputs: artifacts/tables/table_18_selection_honest_audit.csv,
         artifacts/models/selection_honest_oof.parquet,
         artifacts/logs/04c_selection_audit_gate.json
"""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "artifacts" / "clean"
MODELS = ROOT / "artifacts" / "models"
TABLES = ROOT / "artifacts" / "tables"
LOGS = ROOT / "artifacts" / "logs"
SEED = 42
N_BOOT = 5000
N_JOBS = 4
TARGETS = ["weight_per_plant_g", "fruits_per_plant", "mean_fruit_weight_g"]
CORNER_PLOTS = {"PLOT_01", "PLOT_04", "PLOT_09", "PLOT_12"}
BLOCKS = {
    "Bottom": ["PLOT_01", "PLOT_02", "PLOT_03", "PLOT_04"],
    "Middle": ["PLOT_05", "PLOT_06", "PLOT_07", "PLOT_08"],
    "Top": ["PLOT_09", "PLOT_10", "PLOT_11", "PLOT_12"],
}


def load_stage04():
    spec = importlib.util.spec_from_file_location("yield_training", ROOT / "src" / "04_ml_yield_training.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Y4 = load_stage04()


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def all_configs(pool):
    feature_sets = list(Y4.FEATURES) if pool == "ALL" else [pool]
    return [(fs, d) for fs in feature_sets for d in Y4.model_definitions(fs)]


def inner_score(frame, target, train_idx, fs, definition):
    """Tuned inner-LOO MSE on the training plots only (GridSearchCV best_score_)."""
    x = frame[definition["features"]].iloc[train_idx]
    y = frame[target].to_numpy(dtype=float)[train_idx]
    search = Y4.make_search(definition)
    search.fit(x, y)
    return -float(search.best_score_), search


def honest_fold(frame, target, train_idx, test_idx, pool):
    scored = []
    for fs, definition in all_configs(pool):
        mse, search = inner_score(frame, target, train_idx, fs, definition)
        scored.append((mse, fs, definition["model"], definition["space"], search, definition))
    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    mse, fs, model, space, search, definition = scored[0]
    pred = np.asarray(search.predict(frame[definition["features"]].iloc[test_idx]), dtype=float).reshape(-1)
    require(np.isfinite(pred).all(), "Nonfinite selection-honest prediction")
    return pred, f"{fs}|{model}|{space}", mse


def metrics(y, pred):
    return {
        "r2": float(r2_score(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": float(np.mean(np.abs(y - pred))),
    }


def run_honest(frame, target, pool, scheme):
    n = len(frame)
    plot_ids = frame["plot_id"].to_list()
    if scheme == "LOO":
        folds = [([i for i in range(n) if i != k], [k], plot_ids[k]) for k in range(n)]
    else:
        folds = []
        for name, members in BLOCKS.items():
            test = [i for i, p in enumerate(plot_ids) if p in members]
            folds.append(([i for i in range(n) if i not in test], test, name))
    results = Parallel(n_jobs=N_JOBS)(
        delayed(honest_fold)(frame, target, tr, te, pool) for tr, te, _ in folds
    )
    pred = np.empty(n)
    oof_rows = []
    selections = []
    for (tr, te, fold_name), (p, chosen, mse) in zip(folds, results):
        pred[te] = p
        selections.append(chosen)
        for i, val in zip(te, p):
            oof_rows.append({
                "target": target, "pool": pool, "scheme": scheme, "fold": fold_name,
                "plot_id": plot_ids[i], "y_true": float(frame[target].iloc[i]), "y_pred": float(val),
                "selected_config": chosen, "inner_mse": mse,
            })
    y = frame[target].to_numpy(dtype=float)
    out = metrics(y, pred)
    if scheme == "LOBO":
        per = {}
        for tr, te, name in folds:
            per[name] = metrics(y[te], pred[te])
        out["per_block_r2"] = {k: v["r2"] for k, v in per.items()}
    sel = pd.Series(selections).value_counts()
    out["selection_counts"] = {str(k): int(v) for k, v in sel.items()}
    out["modal_selection"] = str(sel.index[0])
    return out, oof_rows


def corner_baselines(frame, target):
    y = frame[target].to_numpy(dtype=float)
    corner = frame["plot_id"].isin(CORNER_PLOTS).to_numpy()
    n = len(y)
    dummy = np.array([y[(corner == corner[i]) & (np.arange(n) != i)].mean() for i in range(n)])
    # OLS: target ~ corner + ln(mean canopy area), LOO
    x = np.column_stack([np.ones(n), corner.astype(float), np.log(frame["mean_Ac_cm2"].to_numpy(dtype=float))])
    both = np.empty(n)
    for i in range(n):
        tr = np.arange(n) != i
        beta, *_ = np.linalg.lstsq(x[tr], y[tr], rcond=None)
        both[i] = x[i] @ beta
    return dummy, both


def paired_bootstrap(y, a, b, rng):
    diffs = []
    n = len(y)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if np.ptp(y[idx]) == 0:
            continue
        diffs.append(r2_score(y[idx], a[idx]) - r2_score(y[idx], b[idx]))
    diffs = np.asarray(diffs)
    return float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975)), float(np.mean(diffs <= 0))


def main():
    for p in (MODELS, TABLES, LOGS):
        p.mkdir(parents=True, exist_ok=True)
    gate = {"stage": "04c_selection_honest_audit", "passed": False, "seed": SEED, "checks": {}}
    frame = pd.read_parquet(CLEAN / "plot_primary.parquet").sort_values("plot_id").reset_index(drop=True)
    require(len(frame) == 12, "Expected 12 plots")
    bench = pd.read_csv(TABLES / "table_07_ml_yield_benchmark.csv")
    bench = bench[bench["population"] == "primary"]
    oof = pd.read_parquet(MODELS / "taskB_oof_predictions.parquet")
    oof = oof[oof["population"] == "primary"]
    rng = np.random.default_rng(SEED)

    rows, oof_rows = [], []
    corner = frame["plot_id"].isin(CORNER_PLOTS).to_numpy()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for target in TARGETS:
            y = frame[target].to_numpy(dtype=float)
            reported = bench[bench["target"] == target].sort_values("LOO_R2", ascending=False).iloc[0]
            rows.append({"target": target, "analysis": "reported_post_selection_winner", "pool": "ALL",
                         "scheme": "LOO", "r2": float(reported["LOO_R2"]), "rmse": float(reported["LOO_RMSE"]),
                         "detail": f"{reported['feature_set']}|{reported['model']}|{reported['target_space']}",
                         "n_candidates": int(len(bench[bench["target"] == target]))})
            for pool in [*Y4.FEATURES, "ALL"]:
                for scheme in (("LOO", "LOBO") if (target == "weight_per_plant_g" or pool == "ALL") else ("LOO",)):
                    print(f"Selection-honest {scheme} {target} pool={pool}", flush=True)
                    res, orows = run_honest(frame, target, pool, scheme)
                    oof_rows.extend(orows)
                    rows.append({"target": target, "analysis": "selection_honest_cv", "pool": pool, "scheme": scheme,
                                 "r2": res["r2"], "rmse": res["rmse"], "mae": res["mae"],
                                 "detail": json.dumps(res["selection_counts"], sort_keys=True),
                                 "modal_selection": res["modal_selection"],
                                 "per_block_r2": json.dumps(res.get("per_block_r2")) if "per_block_r2" in res else None,
                                 "n_candidates": len(all_configs(pool))})

            dummy, both = corner_baselines(frame, target)
            for name, pred in (("corner_indicator_only_LOO", dummy), ("corner_plus_log_canopy_area_OLS_LOO", both)):
                mm = metrics(y, pred)
                rows.append({"target": target, "analysis": name, "pool": "-", "scheme": "LOO", **mm,
                             "detail": "group means of the 4 corner vs 8 non-corner plots, held-out plot excluded"
                             if name.startswith("corner_indicator") else "OLS on corner dummy + ln(mean canopy area)"})

            win = oof[(oof["target"] == target) & (oof["feature_set"] == reported["feature_set"])
                      & (oof["model"] == reported["model"]) & (oof["target_space"] == reported["target_space"])]
            win = win.set_index("plot_id").loc[frame["plot_id"], "y_pred"].to_numpy(dtype=float)
            nc = ~corner
            rows.append({"target": target, "analysis": "reported_winner_within_noncorner", "pool": "-", "scheme": "LOO",
                         **metrics(y[nc], win[nc]), "detail": "R2 of saved OOF predictions restricted to 8 non-corner plots",
                         "noncorner_target_sd": float(np.std(y[nc], ddof=1))})
            for feat in ("mean_Ac_cm2", "mean_VW_cm", "mean_HW_cm", "mean_CAR", "mean_Vc_L", "mean_Htot_cm"):
                xv = frame[feat].to_numpy(dtype=float)[nc]
                r, p = pearsonr(xv, y[nc])
                rho, prho = spearmanr(xv, y[nc])
                rows.append({"target": target, "analysis": "noncorner_correlation", "pool": feat, "scheme": "-",
                             "pearson_r": float(r), "pearson_p": float(p), "spearman_rho": float(rho),
                             "spearman_p": float(prho), "n_plots": int(nc.sum())})

            comparators = {"corner_indicator_only": dummy}
            for fs in Y4.FEATURES:
                if fs == reported["feature_set"]:
                    continue
                best = bench[(bench["target"] == target) & (bench["feature_set"] == fs)].sort_values(
                    "LOO_R2", ascending=False).iloc[0]
                sub = oof[(oof["target"] == target) & (oof["feature_set"] == fs) & (oof["model"] == best["model"])
                          & (oof["target_space"] == best["target_space"])]
                comparators[f"{fs}|{best['model']}|{best['target_space']}"] = sub.set_index("plot_id").loc[
                    frame["plot_id"], "y_pred"].to_numpy(dtype=float)
            for name, pred in comparators.items():
                lo, hi, p_le0 = paired_bootstrap(y, win, pred, rng)
                rows.append({"target": target, "analysis": "paired_bootstrap_delta_r2", "pool": name, "scheme": "LOO",
                             "delta_r2": float(r2_score(y, win) - r2_score(y, pred)), "ci_low": lo, "ci_high": hi,
                             "boot_prop_le_0": p_le0, "detail": "reported winner minus comparator; plot bootstrap of OOF"})

    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "table_18_selection_honest_audit.csv", index=False)
    pd.DataFrame(oof_rows).to_parquet(MODELS / "selection_honest_oof.parquet", index=False)

    w = table[table["target"] == "weight_per_plant_g"]
    honest_all = w[(w["analysis"] == "selection_honest_cv") & (w["pool"] == "ALL") & (w["scheme"] == "LOO")].iloc[0]
    reported = w[w["analysis"] == "reported_post_selection_winner"].iloc[0]
    gate["checks"] = {
        "selection_honest_complete": {
            "passed": bool(np.isfinite(table.loc[table["analysis"] == "selection_honest_cv", "r2"]).all()),
            "biomass_reported_post_selection_r2": float(reported["r2"]),
            "biomass_selection_honest_all_pools_r2": float(honest_all["r2"]),
            "optimism_r2": float(reported["r2"] - honest_all["r2"]),
        },
        "corner_baseline_complete": {
            "passed": True,
            "biomass_corner_only_r2": float(w[w["analysis"] == "corner_indicator_only_LOO"]["r2"].iloc[0]),
            "biomass_winner_within_noncorner_r2": float(w[w["analysis"] == "reported_winner_within_noncorner"]["r2"].iloc[0]),
        },
    }
    gate["method_notes"] = [
        "Selection uses GridSearchCV best_score_ (tuned inner-LOO MSE) on training plots only; the outer estimate is "
        "therefore honest for the full selection procedure, though inner scores are mildly optimistic for large grids.",
        "Paired bootstrap resamples plots with replacement and conditions on saved OOF predictions; it ignores refit "
        "variability and is descriptive.",
        "The corner indicator was defined post hoc from inspection of the field layout and vigor, so it is an upper "
        "reference for spatial confounding, not a pre-registered covariate.",
    ]
    gate["passed"] = all(c["passed"] for c in gate["checks"].values())
    (LOGS / "04c_selection_audit_gate.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(gate["checks"], indent=2))
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
