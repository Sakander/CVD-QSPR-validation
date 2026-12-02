"""Training-only descriptor domains and reproducible single-descriptor OLS reports.

Uses only the packages already in requirements-validation.txt. No data are changed.
Domain flags are descriptive warnings, never automatic exclusions or guarantees.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def _metrics(y, prediction):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    if not len(y):
        return dict(R2=np.nan, RMSE=np.nan, MAE=np.nan,
                    R2_note="No observations")
    sst = np.sum((y - y.mean()) ** 2)
    valid = len(y) >= 2 and np.ptp(y) > 0 and sst > 0
    return dict(R2=float(1 - np.sum((y - prediction) ** 2) / sst)
                if valid else np.nan,
                RMSE=float(np.sqrt(np.mean((y - prediction) ** 2))),
                MAE=float(np.mean(np.abs(y - prediction))),
                R2_note="" if valid else "Fewer than two observations or zero variance")


def descriptor_domain(X, groups, train, test, k=5, quantile=0.95):
    """Mean k-NN distance in a training-standardized descriptor space.

    Fit the scaler on one representative of each TRAINING identity. Set the cutoff
    to the specified quantile of their leave-self-out k-NN distances. Test rows and
    response values play no role in fitting or calibrating this domain.
    """
    X, groups = np.asarray(X, float), np.asarray(groups)
    train, test = np.asarray(train, int), np.asarray(test, int)
    if set(groups[train]) & set(groups[test]):
        raise ValueError("An identity crosses the domain training/test split")
    representatives = []
    for group in np.unique(groups[train]):
        members = train[groups[train] == group]
        if not np.allclose(X[members], X[members[0]], rtol=1e-10, atol=1e-10):
            raise ValueError("One identity has conflicting descriptor values")
        representatives.append(members[0])
    if len(representatives) < 2:
        raise ValueError("At least two distinct training identities are required")
    k_used = min(k, len(representatives) - 1)
    scaler = StandardScaler().fit(X[representatives])
    z = scaler.transform(X[representatives])
    nn = NearestNeighbors(metric="euclidean").fit(z)
    # Remove one self-distance. Other identities with identical descriptors remain.
    calibration = nn.kneighbors(z, n_neighbors=k_used + 1)[0][:, 1:].mean(axis=1)
    cutoff = float(np.quantile(calibration, quantile))
    distances = nn.kneighbors(scaler.transform(X[test]),
                              n_neighbors=k_used)[0].mean(axis=1)
    return pd.DataFrame({
        "row_index": test,
        "domain_distance": distances,
        "domain_cutoff": cutoff,
        "in_domain": distances <= cutoff + 1e-12 * max(1.0, abs(cutoff)),
        "domain_k": k_used,
        "training_identity_groups": len(representatives),
    })


def applicability_domain_reports(d, g, train, test, out, features, properties,
                                 k=5, quantile=0.95, require_repeated=True):
    """Annotate NEW saved ANN/SVR predictions without refitting those models."""
    out = Path(out)
    dest = out / "applicability_domain"
    dest.mkdir(parents=True, exist_ok=True)
    X, g = d[features].to_numpy(float), np.asarray(g)
    nested_parts = []
    for group in np.unique(g):
        a, b = np.flatnonzero(g != group), np.flatnonzero(g == group)
        nested_parts.append(descriptor_domain(X, g, a, b, k, quantile))
    nested = pd.concat(nested_parts).set_index("row_index").sort_index()
    holdout = descriptor_domain(X, g, train, test, k, quantile).set_index("row_index")
    blocks = []

    def attach(p, indices, flags, family, prop, evaluation, repeat=0, seed=42):
        indices = np.asarray(indices, int)
        expected = d.iloc[indices]
        if len(p) != len(indices):
            raise ValueError("Saved prediction count does not match the current data")
        if list(p.Drug.astype(str).str.strip()) != list(expected.Drug.astype(str).str.strip()):
            raise ValueError("Saved prediction names/order do not match current data")
        if not np.array_equal(pd.to_numeric(p.CID).to_numpy(),
                              pd.to_numeric(expected.CID).to_numpy()):
            raise ValueError("Saved prediction identities do not match current data")
        np.testing.assert_allclose(p.observed.to_numpy(float),
                                   expected[prop].to_numpy(float), rtol=1e-10, atol=1e-10)
        if "identity_group" in p:
            np.testing.assert_array_equal(p.identity_group.to_numpy(), g[indices])
        result = expected[["Drug", "CID"]].copy().reset_index(drop=True)
        result["row_index"] = indices
        result["identity_group"] = g[indices]
        result["Property"], result["Model"] = prop, family
        result["Evaluation"], result["Repeat"], result["Seed"] = evaluation, repeat, seed
        result["observed"] = p.observed.to_numpy(float)
        result["prediction"] = p.prediction.to_numpy(float)
        for col in flags.columns:
            result[col] = flags.loc[indices, col].to_numpy()
        blocks.append(result)

    for prop in properties:
        for family in ["ANN", "SVR"]:
            prefix = out / f"{family}_{prop}"
            p = pd.read_csv(str(prefix) + "_predictions.csv")
            fold_path = Path(str(prefix) + "_folds.json")
            if not fold_path.exists():
                raise ValueError("Nested fold records are required to verify domain assignments")
            folds = json.loads(fold_path.read_text())
            seen = []
            for fold in folds:
                a, b = np.asarray(fold["train_rows"], int), np.asarray(fold["test_rows"], int)
                if len(np.unique(g[b])) != 1 or set(g[a]) & set(g[b]):
                    raise ValueError("The saved folds are not leave-one-identity-out")
                if sorted(a.tolist() + b.tolist()) != list(range(len(d))):
                    raise ValueError("Incomplete or overlapping saved outer fold")
                seen.extend(b.tolist())
            if sorted(seen) != list(range(len(d))):
                raise ValueError("Saved outer predictions do not cover every current row once")
            q = p.rename(columns={"nested_prediction": "prediction"})
            attach(q, np.arange(len(d)), nested, family, prop, "nested_identity_LOOCV")
            present = np.flatnonzero(p.holdout_prediction.notna().to_numpy())
            if sorted(present.tolist()) != sorted(np.asarray(test).tolist()):
                raise ValueError("Saved hold-out predictions use a different split")
            q = p.iloc[test].rename(columns={"holdout_prediction": "prediction"})
            attach(q, test, holdout, family, prop, "holdout")

    repeat_file = out / "repeated_holdout/test_predictions.csv"
    if require_repeated and not repeat_file.exists():
        raise FileNotFoundError("Run repeated_holdout_validation() before domain reporting")
    if repeat_file.exists():
        repeated = pd.read_csv(repeat_file)
        lookup = {str(name).strip(): i for i, name in enumerate(d.Drug)}
        if len(lookup) != len(d):
            raise ValueError("Compound record labels are not unique")
        expected_combinations = {(p, m) for p in properties for m in ["ANN", "SVR"]}
        for repeat, part in repeated.groupby("Repeat", sort=True):
            if part.Seed.nunique() != 1:
                raise ValueError("A repeated split has inconsistent seeds")
            seed = int(part.Seed.iloc[0])
            test_names = set(part.Drug.astype(str).str.strip())
            b = np.array(sorted(lookup[name] for name in test_names), int)
            a = np.array([i for i in range(len(d)) if i not in set(b)], int)
            flags = descriptor_domain(X, g, a, b, k, quantile).set_index("row_index")
            combinations = set(zip(part.Property, part.Model))
            if combinations != expected_combinations:
                raise ValueError("A repeated split is missing model/property combinations")
            for (prop, family), p in part.groupby(["Property", "Model"], sort=False):
                indices = np.array([lookup[str(name).strip()] for name in p.Drug], int)
                if len(indices) != len(set(indices)) or set(indices) != set(b):
                    raise ValueError("Models do not share the same repeated test rows")
                attach(p, indices, flags, family, prop, "repeated_holdout", int(repeat), seed)

    predictions = pd.concat(blocks, ignore_index=True)
    predictions.to_csv(dest / "prediction_domain_flags.csv", index=False)
    summary = []
    keys = ["Evaluation", "Repeat", "Seed", "Property", "Model"]
    for key, part in predictions.groupby(keys, sort=False):
        for inside in [True, False]:
            selected = part.loc[part.in_domain == inside]
            summary.append({**dict(zip(keys, key)),
                            "Domain": "inside" if inside else "outside",
                            "n_records": len(selected),
                            "n_identity_groups": selected.identity_group.nunique(),
                            "fraction_of_test_records": len(selected) / len(part),
                            **_metrics(selected.observed, selected.prediction)})
    summary = pd.DataFrame(summary)
    summary.to_csv(dest / "domain_performance.csv", index=False)
    repeats = summary.loc[summary.Evaluation == "repeated_holdout"]
    if len(repeats):
        repeated_summary = repeats.groupby(["Property", "Model", "Domain"])[
            ["fraction_of_test_records", "n_records", "R2", "RMSE", "MAE"]
        ].agg(["mean", "std", "count"])
        repeated_summary.columns = [f"{metric}_{stat}" for metric, stat in repeated_summary.columns]
        repeated_summary.reset_index().to_csv(dest / "repeated_domain_summary.csv", index=False)
    assignments = predictions.drop_duplicates(["Evaluation", "Repeat", "row_index"])
    assignments.drop(columns=["Property", "Model", "observed", "prediction"]).to_csv(
        dest / "domain_assignments.csv", index=False)
    protocol = {"features": list(features), "k": k, "cutoff_quantile": quantile,
                "calibration": "Unique training identities, leave-self-out mean k-NN distances",
                "scaling": "StandardScaler fitted on unique training identities only",
                "scope": "Descriptor-space coverage; not a chemical-similarity or 3D guarantee",
                "interpretation": "Flags only. No compounds removed. Threshold not tuned to test errors.",
                "outside_domain_policy": "Flag as descriptor-space extrapolation; do not describe as validated reliable estimates. Report separately and require further validation before application.",
                "input_table_sha256": hashlib.sha256(pd.util.hash_pandas_object(
                    d[["Drug", "CID"] + list(features) + list(properties)], index=False
                ).values.tobytes()).hexdigest()}
    (dest / "domain_protocol.json").write_text(json.dumps(protocol, indent=2))
    return summary


def _ols_details(x, y, groups):
    """Univariate row-weighted OLS with identity-cluster-robust coefficient SEs."""
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    n, p = len(y), 2
    xc, yc = x - x.mean(), y - y.mean()
    ssx, ssy = float(xc @ xc), float(yc @ yc)
    if n <= p or ssx <= 0 or ssy <= 0:
        raise ValueError("Regression requires nonconstant predictor/response and n > 2")
    slope = float(xc @ yc / ssx)
    intercept = float(y.mean() - slope * x.mean())
    fitted = intercept + slope * x
    residual = y - fitted
    sse = float(residual @ residual)
    mse = sse / (n - p)
    leverage = 1 / n + xc ** 2 / ssx
    one_minus_h = np.maximum(1 - leverage, np.finfo(float).eps)
    studentized = residual / np.sqrt(mse * one_minus_h) if mse > 0 else np.full(n, np.nan)
    cooks = residual ** 2 * leverage / (p * mse * one_minus_h ** 2) if mse > 0 else np.full(n, np.nan)
    # Cluster sandwich covariance in the numerically stable centered-X basis.
    design = np.column_stack([np.ones(n), xc])
    bread = np.diag([1 / n, 1 / ssx])
    meat = np.zeros((p, p))
    unique = np.unique(groups)
    for group in unique:
        member = groups == group
        score = design[member].T @ residual[member]
        meat += np.outer(score, score)
    count = len(unique)
    if count <= 2:
        raise ValueError("At least three independent identity groups are required")
    correction = count / (count - 1) * (n - 1) / (n - p)
    transform = np.array([[1, -x.mean()], [0, 1]])
    covariance = transform @ (correction * bread @ meat @ bread) @ transform.T
    se = np.sqrt(np.maximum(np.diag(covariance), 0))
    beta = np.array([intercept, slope])
    t_value = np.divide(beta, se, out=np.full(p, np.nan), where=se > 0)
    p_value = 2 * stats.t.sf(np.abs(t_value), count - 1)
    critical = stats.t.ppf(0.975, count - 1)
    group_cooks = {}
    for group in unique:
        keep = groups != group
        xx, yy = x[keep], y[keep]
        centered = xx - xx.mean()
        if centered @ centered <= 0:
            group_cooks[group] = np.nan
            continue
        b = float(centered @ (yy - yy.mean()) / (centered @ centered))
        deleted_prediction = yy.mean() - b * xx.mean() + b * x
        group_cooks[group] = float(np.sum((fitted - deleted_prediction) ** 2) / (p * mse)) if mse > 0 else np.nan
    summary = dict(n_records=n, n_identity_groups=count, intercept=intercept, slope=slope,
                   r=float(np.corrcoef(x, y)[0, 1]), R2_fit=float(1 - sse / ssy),
                   SEE=float(np.sqrt(mse)), RMSE_fit=float(np.sqrt(sse / n)),
                   MAE_fit=float(np.mean(np.abs(residual))),
                   intercept_SE_cluster=se[0], slope_SE_cluster=se[1],
                   intercept_CI_low=beta[0] - critical * se[0],
                   intercept_CI_high=beta[0] + critical * se[0],
                   slope_CI_low=beta[1] - critical * se[1],
                   slope_CI_high=beta[1] + critical * se[1],
                   t_slope_cluster=t_value[1], p_slope_cluster=p_value[1],
                   F_Wald_cluster=t_value[1] ** 2, cluster_df=count - 1,
                   inference="Identity-cluster sandwich covariance, finite-sample correction")
    diagnostics = pd.DataFrame({"observed": y, "fitted": fitted, "residual": residual,
                                "leverage": leverage, "studentized_residual": studentized,
                                "Cooks_distance": cooks,
                                "identity_deletion_Cooks_distance": [group_cooks[v] for v in groups]})
    diagnostics["high_leverage_flag"] = leverage > 2 * p / n
    diagnostics["large_residual_flag"] = np.abs(studentized) > 3
    diagnostics["influence_flag"] = cooks > 4 / n
    diagnostics["identity_influence_flag"] = diagnostics.identity_deletion_Cooks_distance > 4 / count
    return summary, diagnostics


def _linear_predictions(X, y, train, test):
    """Fit each candidate descriptor separately; return one column per candidate."""
    a, b = np.asarray(train, int), np.asarray(test, int)
    x, target = X[a], y[a]
    center = x - x.mean(axis=0)
    denominator = np.sum(center ** 2, axis=0)
    slope = np.divide(center.T @ (target - target.mean()), denominator,
                      out=np.zeros(X.shape[1]), where=denominator > 0)
    return target.mean() + (X[b] - x.mean(axis=0)) * slope


def _select_linear(X, y, g, train, seed=42):
    train = np.asarray(train, int)
    unique = np.unique(g[train])
    prediction = np.full((len(train), X.shape[1]), np.nan)
    for a, b in KFold(5, shuffle=True, random_state=seed).split(unique):
        inner_train = np.flatnonzero(np.isin(g[train], unique[a]))
        inner_test = np.flatnonzero(np.isin(g[train], unique[b]))
        prediction[inner_test] = _linear_predictions(
            X[train], y[train], inner_train, inner_test)
    if not np.isfinite(prediction).all():
        raise ValueError("Incomplete inner linear-regression predictions")
    return int(np.argmin(np.sum((y[train, None] - prediction) ** 2, axis=0)))


def linear_regression_reports(d, g, train, test, out, features, properties,
                              bootstrap_fn=None, bootstrap_draws=2000, seed=42):
    """All univariate fits/diagnostics and separately validated descriptor selection."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest = Path(out) / "linear_regressions"
    plot_dir = dest / "diagnostic_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    X, g = d[features].to_numpy(float), np.asarray(g)
    train, test = np.asarray(train, int), np.asarray(test, int)
    if set(g[train]) & set(g[test]):
        raise ValueError("An identity crosses the linear model hold-out split")
    summaries, diagnostic_rows, selected_fits, validation, fold_rows = [], [], [], [], []
    units = {"LogP": "dimensionless", "CLogP": "dimensionless", "PSA": "angstrom^2",
             "tPSA": "angstrom^2", "MW": "g/mol", "Rot_Bonds": "bond count",
             "Polar": "angstrom^3", "CMR": "cm^3/mol", "LogS": "log10 molar-solubility units"}
    for prop in properties:
        y = d[prop].to_numpy(float)
        candidates, candidate_diagnostics = [], []
        for j, feature in enumerate(features):
            fit, diag = _ols_details(X[:, j], y, g)
            fit.update(Property=prop, Descriptor=feature, Units=units.get(prop, ""))
            summaries.append(fit)
            candidates.append(fit)
            diag.insert(0, "identity_group", g)
            diag.insert(0, "CID", d.CID.to_numpy())
            diag.insert(0, "Drug", d.Drug.to_numpy())
            diag["Property"], diag["Descriptor"] = prop, feature
            diagnostic_rows.append(diag)
            candidate_diagnostics.append(diag)
        best = int(np.argmax([r["R2_fit"] for r in candidates]))
        # Full-data selection here is ONLY for descriptive equations/diagnostic plots.
        selected_fits.append(candidates[best])
        diag = candidate_diagnostics[best]
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        axes[0, 0].scatter(diag.fitted, diag.observed, s=14)
        low, high = min(y.min(), diag.fitted.min()), max(y.max(), diag.fitted.max())
        axes[0, 0].plot([low, high], [low, high], "k--", lw=1)
        axes[0, 0].set(xlabel="Fitted value", ylabel="Observed value")
        axes[0, 1].scatter(diag.fitted, diag.residual, s=14)
        axes[0, 1].axhline(0, color="black", lw=1)
        axes[0, 1].set(xlabel="Fitted value", ylabel="Residual (observed - fitted)")
        stats.probplot(diag.residual, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title("Residual normal Q-Q plot")
        flags = diag.high_leverage_flag | diag.large_residual_flag | diag.influence_flag | diag.identity_influence_flag
        axes[1, 1].scatter(diag.leverage, diag.studentized_residual,
                           c=np.where(flags, "#B22222", "#245A81"), s=16)
        axes[1, 1].axvline(4 / len(d), color="grey", ls="--", lw=1)
        for value in [-3, 3]:axes[1, 1].axhline(value, color="grey", ls="--", lw=1)
        for index in np.argsort(diag.identity_deletion_Cooks_distance.to_numpy())[-3:]:
            axes[1, 1].annotate(str(diag.Drug.iloc[index]).strip(),
                                (diag.leverage.iloc[index], diag.studentized_residual.iloc[index]), fontsize=7)
        axes[1, 1].set(xlabel="Leverage", ylabel="Internally studentized residual")
        fig.suptitle(f"{prop} versus {features[best]}: descriptive full-data fit\nResponse units: {units.get(prop, '')}")
        fig.tight_layout()
        fig.savefig(plot_dir / f"{prop}_diagnostics.png", dpi=300)
        plt.close(fig)
        lp = np.full(len(y), np.nan)
        for fold, group in enumerate(np.unique(g)):
            a, b = np.flatnonzero(g != group), np.flatnonzero(g == group)
            selected = _select_linear(X, y, g, a, seed)
            lp[b] = _linear_predictions(X, y, a, b)[:, selected]
            fold_rows.append(dict(Property=prop, fold=fold, test_identity=int(group),
                                  test_rows=json.dumps(b.tolist()), Descriptor=features[selected]))
        selected = _select_linear(X, y, g, train, seed)
        hp = _linear_predictions(X, y, train, test)[:, selected]
        prediction = d[["Drug", "CID"]].copy()
        prediction["identity_group"], prediction["observed"] = g, y
        prediction["nested_prediction"] = lp
        prediction["holdout_prediction"] = np.nan
        prediction.loc[test, "holdout_prediction"] = hp
        prediction["descriptive_full_fit_prediction"] = diag.fitted.to_numpy()
        prediction.to_csv(dest / f"SLR_{prop}_predictions.csv", index=False)
        for evaluation, observed, predicted, groups in [
            ("nested_identity_LOOCV", y, lp, g), ("holdout", y[test], hp, g[test])]:
            row = dict(Property=prop, Evaluation=evaluation, n_test=len(observed),
                       holdout_descriptor=features[selected] if evaluation == "holdout" else "Selected within each outer training set",
                       **_metrics(observed, predicted))
            if bootstrap_fn is not None:
                row.update(bootstrap_fn(observed, predicted, groups, bootstrap_draws,
                                        seed + (100 if evaluation == "nested_identity_LOOCV" else 200)))
            validation.append(row)
    pd.DataFrame(summaries).to_csv(dest / "all_117_regression_statistics.csv", index=False)
    pd.concat(diagnostic_rows, ignore_index=True).to_csv(dest / "all_regression_residuals.csv", index=False)
    pd.DataFrame(selected_fits).to_csv(dest / "descriptive_fitting_equations.csv", index=False)
    pd.DataFrame(validation).to_csv(dest / "selected_SLR_validation.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(dest / "selected_SLR_outer_folds.csv", index=False)
    (dest / "interpretation.txt").write_text(
        "All 13 descriptors are fitted separately to each response. Full-data equations and "
        "R2_fit are descriptive, selected by full-data fitting R2; their plots are not validation. "
        "Nested and hold-out predictions select one descriptor by grouped five-fold training-only "
        "CV, using pooled squared prediction error and a first-candidate tie break. "
        "Full-data fitting residuals are observed minus fitted. Coefficient SEs, confidence intervals, "
        "slope t/p and the one-slope Wald F use identity-cluster sandwich covariance with a finite-sample "
        "correction and G-1 reference degrees of freedom; these are approximate, exploratory tests. "
        "The 117 comparisons are not multiplicity-adjusted. Row-weighted coefficients retain both "
        "Allisartan/Losartan records. SEE=sqrt(SSE/(n-2)) is a conventional fit residual scale. "
        "High leverage >4/n, absolute internally studentized residual >3, Cook's D >4/n, and "
        "identity-deletion Cook's D >4/G are review heuristics, not reasons to delete data. "
        "No rows are removed. Bootstrap intervals, if requested, resample fixed prediction pairs by "
        "identity group and do not refit models. Predictive Q2 is not obtained by validating a "
        "descriptor chosen using all responses."
    )
    return pd.DataFrame(validation)
