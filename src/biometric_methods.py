"""Statistical methods shared by the biometric foundations stage."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import linalg, optimize, stats


LOGS = Path(__file__).resolve().parent.parent / "artifacts" / "logs"
DESCRIPTIVE_TRAITS = [
    "Hs_cm", "Dc_cm", "Htot_cm", "CR", "VW_cm", "HW_cm",
    "Ac_cm2", "Vc_L", "CAR", "VHR",
]
RAW_TRAITS = DESCRIPTIVE_TRAITS[:8]
LOG_TRAITS = ["Htot_cm", "Ac_cm2", "Vc_L"]
EXPECTED_PLOTS = {f"PLOT_{number:02d}" for number in range(1, 13)}
HARVEST_TRAITS = [
    "plant_count", "fruit_count", "total_weight_g",
    "fruits_per_plant", "weight_per_plant_g", "mean_fruit_weight_g",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_inputs(primary, all_plants):
    previous_gate = json.loads((LOGS / "01_gate.json").read_text(encoding="utf-8"))
    require(previous_gate.get("stage") == "01" and previous_gate.get("passed") is True,
            "Stage 01 gate is not passed")
    for label, frame, expected in (("primary", primary, 357), ("sensitivity", all_plants, 358)):
        require(len(frame) == expected, f"{label}: expected {expected} plants")
        require(set(frame["plot_id"]) == EXPECTED_PLOTS, f"{label}: unexpected plot identifiers")
        require(frame["plant_uid"].is_unique, f"{label}: duplicate plant IDs")
        require(not frame[["plot_id", "row_sampled"]].isna().any().any(),
                f"{label}: missing nested grouping identifiers")
        require(np.isfinite(frame[DESCRIPTIVE_TRAITS].to_numpy(dtype=float)).all(),
                f"{label}: non-finite trait values")
        require((frame[LOG_TRAITS] > 0).all().all(), f"{label}: log traits must be positive")
        groups = frame.groupby("plot_id")["row_sampled"].nunique()
        require(groups.eq(3).all(), f"{label}: expected exactly three sampled rows per plot")
    require(set(primary["plant_uid"]) == set(all_plants.loc[~all_plants["is_Hs_outlier"], "plant_uid"]),
            "Primary plants do not match the non-outlier sensitivity population")


def descriptives(frame, population):
    records = []
    for trait in DESCRIPTIVE_TRAITS:
        values = frame[trait]
        mean = float(values.mean())
        require(mean != 0, f"{population}/{trait}: CV undefined for zero mean")
        records.append({
            "population": population, "trait": trait, "n": len(values),
            "mean": mean, "sd": float(values.std(ddof=1)),
            "median": float(values.median()),
            "iqr": float(values.quantile(0.75) - values.quantile(0.25)),
            "min": float(values.min()), "max": float(values.max()),
            "cv_percent": float(100 * values.std(ddof=1) / mean),
            "skewness": float(values.skew()),
        })
    return records


def isotropy(frame):
    vw = frame["VW_cm"].to_numpy(dtype=float)
    hw = frame["HW_cm"].to_numpy(dtype=float)
    difference = vw - hw
    test = stats.ttest_rel(vw, hw)
    ci = test.confidence_interval(confidence_level=0.95)
    signed_rank = stats.wilcoxon(difference, zero_method="wilcox", alternative="two-sided", method="auto")
    pearson = stats.pearsonr(vw, hw)
    spearman = stats.spearmanr(vw, hw)
    return {
        "n": len(frame),
        "difference_definition": "VW_cm - HW_cm",
        "mean_difference_cm": float(difference.mean()),
        "mean_difference_95ci_cm": [float(ci.low), float(ci.high)],
        "paired_t_statistic": float(test.statistic),
        "paired_t_pvalue": float(test.pvalue),
        "wilcoxon_statistic": float(signed_rank.statistic),
        "wilcoxon_pvalue": float(signed_rank.pvalue),
        "pearson_r": float(pearson.statistic),
        "pearson_pvalue": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_pvalue": float(spearman.pvalue),
        "median_CAR": float(frame["CAR"].median()),
    }


def build_blocks(frame, trait, log_transform):
    blocks = []
    values = np.log(frame[trait].to_numpy(dtype=float)) if log_transform else frame[trait].to_numpy(dtype=float)
    center = float(values.mean())
    scale = float(values.std(ddof=1))
    require(np.isfinite(scale) and scale > 0, f"{trait}: zero or invalid sample variance")
    normalized = (values - center) / scale
    working = frame[["plot_id", "row_sampled"]].copy()
    working["y"] = normalized
    for _, group in working.groupby("plot_id", sort=True):
        y = group["y"].to_numpy()
        rows = group["row_sampled"].to_numpy()
        blocks.append((y, np.ones((len(y), len(y))), (rows[:, None] == rows).astype(float), np.eye(len(y))))
    return blocks, scale


def reml_objective(variances, blocks):
    logdet = 0.0
    one_inv_one = 0.0
    one_inv_y = 0.0
    y_inv_y = 0.0
    cached = []
    for y, plot_matrix, row_matrix, identity in blocks:
        matrices = (plot_matrix, row_matrix, identity)
        covariance = sum(var * matrix for var, matrix in zip(variances, matrices))
        factor = linalg.cho_factor(covariance, lower=True, check_finite=False)
        inverse = linalg.cho_solve(factor, identity, check_finite=False)
        inv_one = inverse.sum(axis=1)
        inv_y = inverse @ y
        logdet += 2 * np.log(np.diag(factor[0])).sum()
        one_inv_one += inv_one.sum()
        one_inv_y += inv_y.sum()
        y_inv_y += y @ inv_y
        cached.append((matrices, inverse, inv_one, inv_y))
    beta = one_inv_y / one_inv_one
    objective = 0.5 * (logdet + np.log(one_inv_one) + y_inv_y - one_inv_y * beta)
    gradient = np.zeros(3)
    for matrices, inverse, inv_one, inv_y in cached:
        residual = inv_y - beta * inv_one
        for index, matrix in enumerate(matrices):
            trace = np.sum(inverse * matrix) - inv_one @ matrix @ inv_one / one_inv_one
            gradient[index] += 0.5 * (trace - residual @ matrix @ residual)
    return float(objective), gradient


def fit_reml(frame, trait, log_transform):
    blocks, scale = build_blocks(frame, trait, log_transform)
    candidates = []
    for start in ([0.2, 0.2, 0.6], [0.0, 0.4, 0.6], [0.4, 0.0, 0.6]):
        result = optimize.minimize(
            reml_objective, start, args=(blocks,), method="L-BFGS-B", jac=True,
            bounds=((0, None), (0, None), (1e-8, None)),
            options={"maxiter": 1000, "ftol": 1e-13, "gtol": 1e-7, "maxls": 50},
        )
        if result.success and np.isfinite(result.fun):
            candidates.append(result)
    require(bool(candidates), f"REML did not converge for {trait} (log={log_transform})")
    best = min(candidates, key=lambda result: result.fun)
    gradient = reml_objective(best.x, blocks)[1]
    projected = np.where((best.x <= 1e-8) & (gradient > 0), 0.0, gradient)
    require(np.max(np.abs(projected)) < 1e-3,
            f"REML convergence gradient too large for {trait}: {projected.tolist()}")
    return best.x * scale ** 2, float(best.fun), float(np.max(np.abs(projected)))


def nested_anova(frame, trait, log_transform):
    work = frame[["plot_id", "row_sampled"]].copy()
    work["y"] = np.log(frame[trait]) if log_transform else frame[trait]
    row_stats = work.groupby(["plot_id", "row_sampled"])["y"].agg(["size", "mean"])
    plot_stats = work.groupby("plot_id")["y"].agg(["size", "mean"])
    n = len(work)
    n_plots = len(plot_stats)
    n_rows = len(row_stats)
    require(n_plots > 1 and n_rows > n_plots and n > n_rows, "Insufficient nested degrees of freedom")
    grand = work["y"].mean()
    row_plot_mean = row_stats.index.get_level_values("plot_id").map(plot_stats["mean"])
    plot_sizes = row_stats.index.get_level_values("plot_id").map(plot_stats["size"]).to_numpy(dtype=float)
    sizes = row_stats["size"].to_numpy(dtype=float)
    row_means = row_stats["mean"].to_numpy(dtype=float)
    ss_plot = float((plot_stats["size"] * (plot_stats["mean"] - grand) ** 2).sum())
    ss_row = float(np.sum(sizes * (row_means - row_plot_mean.to_numpy(dtype=float)) ** 2))
    within_means = work.groupby(["plot_id", "row_sampled"])["y"].transform("mean")
    ss_plant = float(((work["y"] - within_means) ** 2).sum())
    ms_plot = ss_plot / (n_plots - 1)
    ms_row = ss_row / (n_rows - n_plots)
    ms_plant = ss_plant / (n - n_rows)
    sum_row_sq_over_plot = np.sum(sizes ** 2 / plot_sizes)
    row_coefficient = (n - sum_row_sq_over_plot) / (n_rows - n_plots)
    plot_row_coefficient = (sum_row_sq_over_plot - np.sum(sizes ** 2) / n) / (n_plots - 1)
    plot_coefficient = (n - np.sum(plot_stats["size"].to_numpy(dtype=float) ** 2) / n) / (n_plots - 1)
    var_plant = ms_plant
    var_row = (ms_row - var_plant) / row_coefficient
    var_plot = (ms_plot - var_plant - plot_row_coefficient * var_row) / plot_coefficient
    return np.array([var_plot, var_row, var_plant])


def variance_record(frame, population, trait, log_transform):
    variance, objective, projected_gradient = fit_reml(frame, trait, log_transform)
    anova = nested_anova(frame, trait, log_transform)
    total = float(variance.sum())
    anova_total = float(anova.sum())
    require(total > 0 and anova_total > 0, f"{population}/{trait}: nonpositive total variance")
    plot_pct, row_pct, plant_pct = 100 * variance / total
    anova_plot_pct = 100 * anova[0] / anova_total
    reliability = variance[0] / (variance[0] + variance[1] / 3 + variance[2] / 30)
    sampling_variance = variance[1] * (1 / 3 - 1 / 12) + variance[2] * (1 / 30 - 1 / (12 * 43))
    moe = stats.norm.ppf(0.975) * np.sqrt(sampling_variance)
    mean = float((np.log(frame[trait]) if log_transform else frame[trait]).mean())
    return {
        "population": population, "trait": f"ln({trait})" if log_transform else trait,
        "scale": "natural_log" if log_transform else "original", "n": len(frame),
        "plot_variance": float(variance[0]), "row_variance": float(variance[1]),
        "plant_variance": float(variance[2]), "total_variance": total,
        "plot_percent": float(plot_pct), "row_percent": float(row_pct), "plant_percent": float(plant_pct),
        "anova_plot_variance": float(anova[0]), "anova_row_variance": float(anova[1]),
        "anova_plant_variance": float(anova[2]), "anova_plot_percent": float(anova_plot_pct),
        "plot_percent_difference_pp": float(abs(plot_pct - anova_plot_pct)),
        "plot_mean_reliability_3x10": float(reliability),
        "finite_population_moe_95": float(moe),
        "finite_population_moe_percent_of_mean": None if log_transform else float(100 * moe / abs(mean)),
        "model_mean": mean,
        "reml_normalized_objective": objective,
        "reml_projected_gradient_max": projected_gradient,
    }


def validate_census(frame):
    prior = json.loads((LOGS / "01_gate.json").read_text(encoding="utf-8"))
    require(prior.get("stage") == "01" and prior.get("passed") is True,
            "Stage 01 gate is not passed")
    require(len(frame) == 146 and set(frame["plot_id"]) == EXPECTED_PLOTS, "Unexpected census rows or plots")
    require(not frame.duplicated(["plot_id", "row_no"]).any(), "Duplicate harvest rows")
    require(not frame[["plot_id", "row_no"]].isna().any().any(), "Missing harvest row identifiers")
    require(np.isfinite(frame[HARVEST_TRAITS].to_numpy(dtype=float)).all()
            and (frame[HARVEST_TRAITS] > 0).all().all(), "Census values must be finite and positive")
    for column, expected in (("plant_count", 6339), ("fruit_count", 47040), ("total_weight_g", 374628)):
        require(frame[column].sum() == expected, f"Unexpected {column} census total")
    for column, expected in (
        ("fruits_per_plant", frame["fruit_count"] / frame["plant_count"]),
        ("weight_per_plant_g", frame["total_weight_g"] / frame["plant_count"]),
        ("mean_fruit_weight_g", frame["total_weight_g"] / frame["fruit_count"]),
    ):
        require(np.allclose(frame[column], expected, rtol=1e-12, atol=1e-12),
                f"Derived harvest variable {column} is inconsistent with census totals")
    for plot_id, group in frame.groupby("plot_id"):
        row_numbers = group["row_no"].sort_values().to_numpy()
        require(np.array_equal(row_numbers, np.arange(1, len(group) + 1)),
                f"{plot_id}: row numbers must be contiguous from 1 to identify edges")
        require(len(group) >= 3, f"{plot_id}: no interior rows")


def fit_mixed(formula, frame):
    model = smf.mixedlm(formula, frame, groups=frame["plot_id"], re_formula="1")
    result = model.fit(reml=True, method=["bfgs", "lbfgs", "cg"], maxiter=1000, disp=False)
    require(result.converged, f"REML did not converge: {formula}")
    require(np.isfinite(result.fe_params.to_numpy()).all()
            and np.isfinite(result.bse_fe.to_numpy()).all()
            and np.isfinite(result.pvalues[result.fe_params.index].to_numpy()).all(),
            f"Non-finite fixed-effect results: {formula}")
    require(np.isfinite(result.scale) and result.scale > 0
            and np.isfinite(result.cov_re.iloc[0, 0]) and result.cov_re.iloc[0, 0] >= 0,
            f"Invalid variance estimates: {formula}")
    return result


def random_intercept_models(frame):
    models = {}
    for trait in ("weight_per_plant_g", "fruits_per_plant", "mean_fruit_weight_g"):
        working = frame.assign(log_y=np.log(frame[trait]))
        fit = fit_mixed("log_y ~ 1", working)
        plot_variance = float(fit.cov_re.iloc[0, 0])
        row_variance = float(fit.scale)
        models[trait] = {
            "n_rows": int(fit.nobs),
            "n_plots": int(frame["plot_id"].nunique()),
            "converged": bool(fit.converged),
            "intercept_log_scale": float(fit.fe_params["Intercept"]),
            "plot_variance_log_scale": plot_variance,
            "within_plot_row_variance_log_scale": row_variance,
            "icc": plot_variance / (plot_variance + row_variance),
            "within_plot_row_cv_percent_lognormal": float(100 * np.sqrt(np.expm1(row_variance))),
            "reml_log_likelihood": float(fit.llf),
        }
    return models


def decompose(frame):
    logged = pd.DataFrame({
        "plot_id": frame["plot_id"],
        "ln_W": np.log(frame["weight_per_plant_g"]),
        "ln_N": np.log(frame["fruits_per_plant"]),
        "ln_MFW": np.log(frame["mean_fruit_weight_g"]),
    })
    columns = ["ln_W", "ln_N", "ln_MFW"]
    require(np.max(np.abs(logged["ln_W"] - logged["ln_N"] - logged["ln_MFW"])) < 1e-10,
            "Row-level log yield identity does not hold")
    means = logged.groupby("plot_id")[columns].transform("mean")
    within = logged[columns] - means
    between = logged.groupby("plot_id", sort=True)[columns].mean()
    records = []
    for level, group in (("total_rows", logged[columns]), ("within_plot_demeaned_rows", within),
                         ("between_plot_means", between)):
        covariance = group.cov(ddof=1)
        var_w = float(covariance.loc["ln_W", "ln_W"])
        var_n = float(covariance.loc["ln_N", "ln_N"])
        var_m = float(covariance.loc["ln_MFW", "ln_MFW"])
        cov_nm = float(covariance.loc["ln_N", "ln_MFW"])
        residual = var_n + var_m + 2 * cov_nm - var_w
        require(var_w > 0, f"{level}: zero yield variance")
        records.append({
            "level": level, "n": len(group), "variance_denominator": len(group) - 1,
            "var_ln_W": var_w, "var_ln_N": var_n, "var_ln_MFW": var_m,
            "cov_ln_N_ln_MFW": cov_nm, "two_cov_ln_N_ln_MFW": 2 * cov_nm,
            "var_ln_N_percent_of_var_ln_W": 100 * var_n / var_w,
            "var_ln_MFW_percent_of_var_ln_W": 100 * var_m / var_w,
            "two_cov_percent_of_var_ln_W": 200 * cov_nm / var_w,
            "closure_error": residual,
        })
    return pd.DataFrame(records), logged


def mundlak_model(logged):
    working = logged.copy()
    working["ln_N_plot_mean"] = working.groupby("plot_id")["ln_N"].transform("mean")
    working["ln_N_within"] = working["ln_N"] - working["ln_N_plot_mean"]
    fit = fit_mixed("ln_MFW ~ ln_N_plot_mean + ln_N_within", working)
    conf = fit.conf_int()
    terms = {}
    for term in fit.fe_params.index:
        terms[term] = {
            "estimate": float(fit.fe_params[term]),
            "standard_error": float(fit.bse_fe[term]),
            "z": float(fit.tvalues[term]),
            "p_value": float(fit.pvalues[term]),
            "ci_95": [float(conf.loc[term, 0]), float(conf.loc[term, 1])],
        }
    return {
        "formula": "ln_MFW ~ ln_N_plot_mean + ln_N_within + (1 | plot_id)",
        "n_rows": int(fit.nobs), "n_plots": int(working["plot_id"].nunique()),
        "converged": bool(fit.converged), "terms": terms,
        "plot_intercept_variance": float(fit.cov_re.iloc[0, 0]),
        "within_plot_row_variance": float(fit.scale),
        "reml_log_likelihood": float(fit.llf),
    }


def orientation_diagnostic(plants, harvest, population, expected_plots=12):
    rows = plants.groupby(["plot_id", "row_sampled"], as_index=False).agg(
        mean_Ac_cm2=("Ac_cm2", "mean"), n_plants=("plant_uid", "size")
    )
    require(len(rows) == 3 * expected_plots
            and rows["plot_id"].nunique() == expected_plots
            and rows.groupby("plot_id").size().eq(3).all(),
            f"{population}: expected three sampled rows in each of {expected_plots} plots")
    maxima = harvest.groupby("plot_id")["row_no"].max()
    rows["max_row"] = rows["plot_id"].map(maxima)
    records = []
    for orientation in ("direct", "reversed"):
        joined = rows.copy()
        joined["row_no"] = (
            joined["row_sampled"] if orientation == "direct"
            else joined["max_row"] + 1 - joined["row_sampled"]
        )
        joined = joined.merge(
            harvest[["plot_id", "row_no", "weight_per_plant_g"]],
            on=["plot_id", "row_no"], how="left", validate="one_to_one", indicator=True,
        )
        require(joined["_merge"].eq("both").all(), f"{population}/{orientation}: unmatched harvest rows")
        joined["ln_Ac"] = np.log(joined["mean_Ac_cm2"])
        joined["ln_W"] = np.log(joined["weight_per_plant_g"])
        demeaned = joined[["ln_Ac", "ln_W"]] - joined.groupby("plot_id")[["ln_Ac", "ln_W"]].transform("mean")
        r = float(stats.pearsonr(demeaned["ln_Ac"], demeaned["ln_W"]).statistic)
        df = len(joined) - joined["plot_id"].nunique() - 1
        require(df > 0 and np.isfinite(r) and abs(r) < 1, "Invalid orientation correlation")
        t = r * np.sqrt(df / (1 - r * r))
        records.append({
            "population": population, "orientation": orientation,
            "n_rows": len(joined), "n_plots": joined["plot_id"].nunique(),
            "within_plot_pearson_r": r, "fixed_effects_t": float(t), "df": df,
            "fixed_effects_p_value": float(2 * stats.t.sf(abs(t), df)),
        })
    return records
