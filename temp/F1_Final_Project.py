
"""
Foundations of Data Science - Formula 1 Final Project

Research Question:
Does starting grid position affect Formula 1 race performance
after adjusting for constructor points in the previous 5 races?

X = Starting Grid Advantage
Y = Final Race Performance (6 ordered categories)
C = Constructor Points in Previous 5 Races

DAG:
C -> X -> Y
C -> Y

Dataset: F1DB
https://github.com/f1db/f1db

Commands:
python F1_Final_Project.py --self-test
python F1_Final_Project.py --quick
python F1_Final_Project.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from scipy.special import expit


SEED = 2026
RNG = np.random.default_rng(SEED)


# ============================================================
# 1. Convert Race Position into Ordered Categories
# ============================================================

def performance_tier(position):

    # Python uses categories 0-5
    # 0 = 16th or worse
    # 1 = 11th-15th
    # 2 = 8th-10th
    # 3 = 5th-7th
    # 4 = 2nd-4th
    # 5 = 1st

    if position == 1:
        return 5

    if position <= 4:
        return 4

    if position <= 7:
        return 3

    if position <= 10:
        return 2

    if position <= 15:
        return 1

    return 0


# ============================================================
# 2. Prepare Real Formula 1 Dataset
# ============================================================

def prepare_data(results, start_year=2014, end_year=2025):

    required = {
        "raceId",
        "year",
        "round",
        "driverId",
        "constructorId",
        "gridPositionNumber",
        "positionNumber",
        "points"
    }

    missing = required - set(results.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    r = results.copy()

    numeric_columns = [
        "year",
        "round",
        "gridPositionNumber",
        "positionNumber",
        "points"
    ]

    for col in numeric_columns:
        r[col] = pd.to_numeric(
            r[col], errors="coerce"
        )

    r = r.loc[
        r["year"].between(start_year, end_year)
    ].copy()

    if r.empty:
        raise ValueError("No records in selected years.")

    if r.duplicated(["raceId", "driverId"]).any():
        raise ValueError("Duplicate driver-race entries.")

    r["points"] = r["points"].fillna(0)

    # Calculate constructor points per Grand Prix.
    # Both drivers' points are included.

    team_round = (
        r.groupby(
            ["year", "round", "constructorId"],
            as_index=False
        )
        .agg(gp_points=("points", "sum"))
    )

    # Create a complete calendar for every constructor.

    constructors = r[
        ["year", "constructorId"]
    ].drop_duplicates()

    calendar = r[
        ["year", "round"]
    ].drop_duplicates()

    full = constructors.merge(
        calendar,
        on="year",
        how="inner"
    )

    full = full.merge(
        team_round,
        on=["year", "round", "constructorId"],
        how="left"
    )

    full["gp_points"] = full["gp_points"].fillna(0)

    full = full.sort_values(
        ["year", "constructorId", "round"]
    )

    # Calculate previous 5 GP points.
    # shift(1) excludes the current race.

    full["previous5_points"] = (
        full.groupby(
            ["year", "constructorId"]
        )["gp_points"]
        .transform(
            lambda s: s.shift(1).rolling(
                5,
                min_periods=5
            ).sum()
        )
    )

    df = r.merge(
        full[
            [
                "year",
                "round",
                "constructorId",
                "previous5_points"
            ]
        ],
        on=["year", "round", "constructorId"],
        how="left",
        validate="many_to_one"
    )

    # Keep races from round 6 onward.
    # Exclude missing positions.

    keep = (
        df["round"].ge(6)
        & df["previous5_points"].notna()
        & df["gridPositionNumber"].ge(1)
        & df["positionNumber"].ge(1)
    )

    # Exclude recorded retirements.

    if "reasonRetired" in df.columns:

        retired = (
            df["reasonRetired"]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
        )

        keep = keep & ~retired

    df = df.loc[keep].copy()

    if df.empty:
        raise ValueError(
            "No observations after filtering."
        )

    # Create outcome variable.

    df["Y"] = df["positionNumber"].apply(
        performance_tier
    ).astype(int)

    # Higher X means a better starting position.

    df["grid_advantage"] = (
        -df["gridPositionNumber"].astype(float)
    )

    df["recent_points"] = (
        df["previous5_points"].astype(float)
    )

    # Standardize X and C.

    x_mean = df["grid_advantage"].mean()
    x_sd = df["grid_advantage"].std()

    c_mean = df["recent_points"].mean()
    c_sd = df["recent_points"].std()

    if not (x_sd > 0 and c_sd > 0):
        raise ValueError(
            "X and C must both have variation."
        )

    df["X"] = (
        df["grid_advantage"] - x_mean
    ) / x_sd

    df["C"] = (
        df["recent_points"] - c_mean
    ) / c_sd

    return df, (x_mean, x_sd)


# ============================================================
# 3. Descriptive Statistics
# ============================================================

def plot_descriptives(df, output):

    print("Observations:", len(df))
    print("Races:", df["raceId"].nunique())

    print(
        df[
            [
                "gridPositionNumber",
                "positionNumber",
                "recent_points",
                "Y"
            ]
        ].describe()
    )

    print(
        "Tier counts:",
        df["Y"].value_counts().sort_index().to_dict()
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(11, 3)
    )

    axes[0].hist(
        df["gridPositionNumber"],
        bins=20
    )

    axes[0].set(
        xlabel="Starting Grid",
        ylabel="Count"
    )

    axes[1].hist(
        df["recent_points"],
        bins=20
    )

    axes[1].set(
        xlabel="Previous 5 GP Team Points"
    )

    axes[2].bar(
        range(1, 7),
        np.bincount(df["Y"], minlength=6)
    )

    axes[2].set(
        xlabel="Finishing Tier (1-6)",
        ylabel="Count"
    )

    fig.tight_layout()

    fig.savefig(
        output / "01_data_summary.png",
        dpi=180
    )

    plt.close(fig)


# ============================================================
# 4. Ordered Logistic Probabilities
# ============================================================

def ordinal_probabilities(phi, cuts):

    cumulative = expit(
        np.asarray(cuts)[None, :]
        - np.asarray(phi)[:, None]
    )

    probs = np.diff(
        np.column_stack(
            (
                np.zeros(len(phi)),
                cumulative,
                np.ones(len(phi))
            )
        ),
        axis=1
    )

    return np.maximum(probs, 0)


def sample_ordinal(phi, cuts, rng):

    cumulative = expit(
        np.asarray(cuts)[None, :]
        - np.asarray(phi)[:, None]
    )

    return (
        rng.random(len(phi))[:, None]
        > cumulative
    ).sum(axis=1).astype(int)


# ============================================================
# 5. Prior Predictive Simulation
# ============================================================

def prior_simulation(output):

    rng = np.random.default_rng(SEED)

    n = 1200

    # Draw samples from prior distributions.

    beta_x = stats.norm.rvs(
        0, 1,
        size=n,
        random_state=rng
    )

    beta_c = stats.norm.rvs(
        0, 1,
        size=n,
        random_state=rng
    )

    k1 = stats.norm.rvs(
        0, 2,
        size=n,
        random_state=rng
    )

    delta = stats.halfnorm.rvs(
        scale=1.5,
        size=(n, 4),
        random_state=rng
    )

    # Construct ordered cutpoints.

    cuts = np.column_stack(
        (
            k1,
            k1[:, None] + np.cumsum(
                delta, axis=1
            )
        )
    )

    assert (
        np.diff(cuts, axis=1) > 0
    ).all()

    x = np.linspace(-2, 2, 60)

    fig, ax = plt.subplots(
        figsize=(7, 4)
    )

    for c in [-1, 0, 1]:

        eta = (
            beta_x[:, None] * x[None, :]
            + beta_c[:, None] * c
        )

        top4 = expit(
            eta - cuts[:, 3, None]
        )

        ax.plot(
            x,
            np.median(top4, axis=0),
            label=f"C={c}"
        )

    ax.set(
        xlabel="Standardized Starting Grid Advantage",
        ylabel="Prior Median P(Top Four)",
        title="Prior Predictive Check"
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        output / "02_prior_predictive.png",
        dpi=180
    )

    plt.close(fig)

    print(
        "Prior P(top-four) quantiles:",
        np.quantile(
            expit(-cuts[:, 3]),
            [0.055, 0.5, 0.945]
        )
    )

    print(
        "Check prior plausibility before interpreting results."
    )


# ============================================================
# 6. Build Bayesian Ordered Logistic Model
# ============================================================

def make_model(pm, x, c, y, adjusted):

    with pm.Model() as model:

        beta_x = pm.Normal(
            "beta_x",
            mu=0,
            sigma=1
        )

        phi = beta_x * x

        # Add confounder for adjusted model.

        if adjusted:

            beta_c = pm.Normal(
                "beta_c",
                mu=0,
                sigma=1
            )

            phi = phi + beta_c * c

        # Cutpoint priors.

        kappa1 = pm.Normal(
            "kappa1",
            mu=0,
            sigma=2
        )

        delta = pm.HalfNormal(
            "delta",
            sigma=1.5,
            shape=4
        )

        cutpoints = pm.Deterministic(
            "cutpoints",
            pm.math.concatenate(
                [
                    pm.math.stack([kappa1]),
                    kappa1 + pm.math.cumsum(delta)
                ]
            )
        )

        # Outcome likelihood.

        pm.OrderedLogistic(
            "tier",
            eta=phi,
            cutpoints=cutpoints,
            observed=y,
            compute_p=False
        )

    return model


# ============================================================
# 7. MCMC Sampling
# ============================================================

def sample_model(pm, model, quick=False, seed=SEED):

    if quick:

        draws = 250
        tune = 250
        chains = 2

    else:

        draws = 1000
        tune = 1000
        chains = 4

    with model:

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=min(chains, 2),
            target_accept=0.95,
            random_seed=seed,
            return_inferencedata=True
        )

    return idata


# ============================================================
# 8. Model Validation Using Simulated Data
# ============================================================

def simulation_validation(pm, az, output, quick):

    rng = np.random.default_rng(2027)

    n = 750 if quick else 1500

    # Generate simulated confounder and treatment.

    c = rng.normal(size=n)

    x = (
        0.5 * c
        + np.sqrt(0.75) * rng.normal(size=n)
    )

    # Known parameter values.

    true_x = 0.8
    true_c = 0.6

    true_cuts = np.array(
        [-2, -0.8, 0.3, 1.5, 2.7]
    )

    phi = (
        true_x * x
        + true_c * c
    )

    y = sample_ordinal(
        phi,
        true_cuts,
        rng
    )

    # Fit adjusted model to simulated data.

    model = make_model(
        pm,
        x,
        c,
        y,
        adjusted=True
    )

    idata = sample_model(
        pm,
        model,
        quick,
        seed=2028
    )

    summary = az.summary(
        idata,
        var_names=[
            "beta_x",
            "beta_c",
            "cutpoints"
        ],
        hdi_prob=0.89
    )

    summary.to_csv(
        output / "simulation_recovery.csv"
    )

    print(
        "True beta_x = 0.8; true beta_c = 0.6"
    )

    print(
        summary.loc[
            ["beta_x", "beta_c"]
        ]
    )

    # FIXED: Avoid ArviZ ref_val dictionary error.

    axes = az.plot_posterior(
        idata,
        var_names=["beta_x", "beta_c"],
        hdi_prob=0.89
    )

    axes = np.asarray(axes).flatten()

    # Add true parameter reference lines.

    axes[0].axvline(
        true_x,
        color="red",
        linestyle="--",
        label="True beta_x"
    )

    axes[1].axvline(
        true_c,
        color="red",
        linestyle="--",
        label="True beta_c"
    )

    for ax in axes[:2]:
        ax.legend()

    plt.tight_layout()

    plt.savefig(
        output / "03_parameter_recovery.png",
        dpi=180
    )

    plt.close("all")


# ============================================================
# 9. Posterior Diagnostics
# ============================================================

def diagnostics(az, idata, label, output):

    names = [
        "beta_x",
        "cutpoints"
    ]

    if label == "adjusted":

        names = [
            "beta_x",
            "beta_c",
            "cutpoints"
        ]

    table = az.summary(
        idata,
        var_names=names,
        hdi_prob=0.89
    )

    table.to_csv(
        output / f"{label}_posterior_summary.csv"
    )

    divergences = int(
        idata.sample_stats["diverging"].sum().values
    )

    print(
        f"{label}: divergences = {divergences}"
    )

    coefficients = [
        v for v in ["beta_x", "beta_c"]
        if v in table.index
    ]

    print(table.loc[coefficients])

    if (
        divergences
        or (table["r_hat"] > 1.01).any()
    ):

        print(
            "WARNING: Investigate sampling diagnostics."
        )

    variables = ["beta_x"]

    if label == "adjusted":
        variables.append("beta_c")

    az.plot_trace(
        idata,
        var_names=variables
    )

    plt.tight_layout()

    plt.savefig(
        output / f"{label}_trace.png",
        dpi=180
    )

    plt.close("all")


# ============================================================
# 10. Extract Posterior Samples
# ============================================================

def posterior_arrays(idata):

    p = idata.posterior

    beta_x = p["beta_x"].values.reshape(-1)

    beta_c = p["beta_c"].values.reshape(-1)

    cuts = p["cutpoints"].values.reshape(-1, 5)

    return beta_x, beta_c, cuts


# ============================================================
# 11. Compare Models With and Without Confounder
# ============================================================

def compare_models(unadjusted, adjusted, output):

    b1 = (
        unadjusted.posterior["beta_x"]
        .values.reshape(-1)
    )

    b2 = (
        adjusted.posterior["beta_x"]
        .values.reshape(-1)
    )

    fig, ax = plt.subplots(
        figsize=(7, 4)
    )

    ax.hist(
        b1,
        bins=35,
        density=True,
        alpha=0.5,
        label="Without Confounder"
    )

    ax.hist(
        b2,
        bins=35,
        density=True,
        alpha=0.5,
        label="With Confounder"
    )

    ax.axvline(
        0,
        linestyle="--",
        color="black"
    )

    ax.set(
        xlabel="Posterior beta_x",
        ylabel="Density"
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        output / "04_compare_models.png",
        dpi=180
    )

    plt.close(fig)

    print(
        "Unadjusted beta_x mean:",
        b1.mean()
    )

    print(
        "Adjusted beta_x mean:",
        b2.mean()
    )

    print(
        "Adjusted P(beta_x > 0):",
        (b2 > 0).mean()
    )


# ============================================================
# 12. Posterior Predictive Checks
# ============================================================

def posterior_predictions(df, idata, x_scale, output):

    x = df["X"].to_numpy()
    c = df["C"].to_numpy()
    y = df["Y"].to_numpy()

    bx, bc, cuts = posterior_arrays(idata)

    indices = np.linspace(
        0,
        len(bx) - 1,
        min(300, len(bx)),
        dtype=int
    )

    rng = np.random.default_rng(2029)

    expected = []
    replicated = []

    for j in indices:

        phi = (
            bx[j] * x
            + bc[j] * c
        )

        p = ordinal_probabilities(
            phi,
            cuts[j]
        )

        expected.append(
            p.mean(axis=0)
        )

        y_new = sample_ordinal(
            phi,
            cuts[j],
            rng
        )

        replicated.append(
            np.bincount(
                y_new,
                minlength=6
            ) / len(y_new)
        )

    expected = np.asarray(expected)
    replicated = np.asarray(replicated)

    observed = (
        np.bincount(y, minlength=6) / len(y)
    )

    mean = expected.mean(axis=0)

    lo, hi = np.quantile(
        expected,
        [0.055, 0.945],
        axis=0
    )

    rep_lo, rep_hi = np.quantile(
        replicated,
        [0.055, 0.945],
        axis=0
    )

    xx = np.arange(1, 7)

    fig, ax = plt.subplots(
        figsize=(9, 4.5)
    )

    ax.bar(
        xx - 0.17,
        observed,
        width=0.34,
        label="Observed"
    )

    ax.bar(
        xx + 0.17,
        mean,
        width=0.34,
        label="Posterior Mean"
    )

    ax.errorbar(
        xx + 0.17,
        mean,
        yerr=np.vstack(
            (mean - lo, hi - mean)
        ),
        fmt="none",
        capsize=3,
        label="89% Mean Uncertainty"
    )

    ax.vlines(
        xx + 0.40,
        rep_lo,
        rep_hi,
        linewidth=3,
        label="89% Predictive Interval"
    )

    ax.set(
        xlabel="Performance Tier (1-6)",
        ylabel="Frequency",
        xticks=xx
    )

    ax.legend(fontsize=8)
    fig.tight_layout()

    fig.savefig(
        output / "05_posterior_predictive.png",
        dpi=180
    )

    plt.close(fig)

    # ========================================================
    # 13. Estimate Grid 2 vs Grid 10 Effect
    # ========================================================

    x_mean, x_sd = x_scale

    x2 = (-2 - x_mean) / x_sd
    x10 = (-10 - x_mean) / x_sd

    p2 = []
    p10 = []

    for j in indices:

        # Probability of finishing in top four.

        p2.append(
            expit(
                bx[j] * x2
                + bc[j] * c
                - cuts[j, 3]
            ).mean()
        )

        p10.append(
            expit(
                bx[j] * x10
                + bc[j] * c
                - cuts[j, 3]
            ).mean()
        )

    p2 = np.asarray(p2)
    p10 = np.asarray(p10)

    diff = p2 - p10

    rows = []

    scenarios = [
        ("Grid 2", p2),
        ("Grid 10", p10),
        ("Difference", diff)
    ]

    for name, values in scenarios:

        lower, upper = np.quantile(
            values,
            [0.055, 0.945]
        )

        rows.append(
            {
                "scenario": name,
                "mean": values.mean(),
                "5.5%": lower,
                "94.5%": upper
            }
        )

    table = pd.DataFrame(rows)

    print(
        table.to_string(index=False)
    )

    table.to_csv(
        output / "06_topfour_contrast.csv",
        index=False
    )

    fig, ax = plt.subplots(
        figsize=(7, 3.5)
    )

    ax.hist(
        diff,
        bins=35
    )

    ax.axvline(
        0,
        linestyle="--",
        color="black"
    )

    ax.set(
        xlabel="P(Top Four | Grid 2) - P(Top Four | Grid 10)",
        ylabel="Posterior Draws"
    )

    fig.tight_layout()

    fig.savefig(
        output / "06_topfour_contrast.png",
        dpi=180
    )

    plt.close(fig)


# ============================================================
# 14. Self-Test
# ============================================================

def self_test():

    rows = []

    for round_number in range(1, 8):

        for constructor in ["teamA", "teamB"]:

            for driver_number in [1, 2]:

                rows.append(
                    {
                        "raceId": round_number,
                        "year": 2020,
                        "round": round_number,
                        "driverId": (
                            constructor + str(driver_number)
                        ),
                        "constructorId": constructor,
                        "gridPositionNumber": (
                            driver_number
                            + (
                                0 if constructor == "teamA"
                                else 5
                            )
                        ),
                        "positionNumber": (
                            driver_number
                            + (
                                0 if constructor == "teamA"
                                else 5
                            )
                        ),
                        "points": (
                            round_number
                            if constructor == "teamA"
                            else 1
                        ),
                        "reasonRetired": ""
                    }
                )

    toy = pd.DataFrame(rows)

    df, scale = prepare_data(
        toy, 2020, 2020
    )

    a6 = df.loc[
        (df["round"] == 6)
        & (df["constructorId"] == "teamA")
    ]

    assert (
        a6["recent_points"] == 30
    ).all()

    a7 = df.loc[
        (df["round"] == 7)
        & (df["constructorId"] == "teamA")
    ]

    assert (
        a7["recent_points"] == 40
    ).all()

    # Check no current-race data leakage.

    changed = toy.copy()

    changed.loc[
        (changed["round"] == 6)
        & (changed["constructorId"] == "teamA"),
        "points"
    ] = 999

    changed_df, _ = prepare_data(
        changed, 2020, 2020
    )

    changed_a6 = changed_df.loc[
        (changed_df["round"] == 6)
        & (changed_df["constructorId"] == "teamA")
    ]

    assert (
        changed_a6["recent_points"] == 30
    ).all()

    # Check retirement handling.

    retired = toy.copy()

    retired.loc[
        (retired["round"] == 6)
        & (retired["driverId"] == "teamA1"),
        "reasonRetired"
    ] = "Engine"

    retired_df, _ = prepare_data(
        retired, 2020, 2020
    )

    assert not (
        (retired_df["round"] == 6)
        & (retired_df["driverId"] == "teamA1")
    ).any()

    # Verify categories.

    assert (df["round"] >= 6).all()
    assert df["Y"].between(0, 5).all()

    assert performance_tier(1) == 5
    assert performance_tier(4) == 4
    assert performance_tier(10) == 2
    assert performance_tier(16) == 0

    cuts = np.array(
        [-2, -1, 0, 1, 2]
    )

    phi = np.zeros(1000)

    p = ordinal_probabilities(
        phi, cuts
    )

    assert np.allclose(
        p.sum(axis=1), 1
    )

    assert (p >= 0).all()

    y = sample_ordinal(
        phi,
        cuts,
        np.random.default_rng(1)
    )

    assert y.min() >= 0
    assert y.max() <= 5

    print(
        "SELF-TEST PASS: previous five races, "
        "no current-race leak, tiers, ordinal probabilities."
    )


# ============================================================
# 15. Main Function
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        default="Data"
    )

    parser.add_argument(
        "--output-dir",
        default="Results"
    )

    parser.add_argument(
        "--start-year",
        type=int,
        default=2014
    )

    parser.add_argument(
        "--end-year",
        type=int,
        default=2025
    )

    parser.add_argument(
        "--quick",
        action="store_true"
    )

    parser.add_argument(
        "--self-test",
        action="store_true"
    )

    args = parser.parse_args()

    # Self-test without requiring PyMC.

    if args.self_test:
        self_test()
        return

    # Import PyMC and ArviZ.

    try:
        import pymc as pm
        import arviz as az

    except ImportError as exc:

        raise RuntimeError(
            'Install compatible PyMC and ArviZ versions.'
        ) from exc

    # Create Results folder.

    out = Path(args.output_dir)

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load real dataset.

    path = (
        Path(args.data_dir)
        / "f1db-races-race-results.csv"
    )

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV not found: {path}"
        )

    results = pd.read_csv(
        path,
        low_memory=False
    )

    df, x_scale = prepare_data(
        results,
        args.start_year,
        args.end_year
    )

    df.to_csv(
        out / "f1_prepared_observed_data.csv",
        index=False
    )

    # Descriptive analysis.

    plot_descriptives(df, out)

    # Prior predictive simulation.

    prior_simulation(out)

    # Validate model using simulated data.

    print(
        "\nValidating model on simulated data..."
    )

    simulation_validation(
        pm,
        az,
        out,
        args.quick
    )

    # Get standardized variables.

    x = df["X"].to_numpy()
    c = df["C"].to_numpy()
    y = df["Y"].to_numpy()

    # Model 1: Without confounder.

    print(
        "\nModel 1: Without Confounder"
    )

    m1 = make_model(
        pm,
        x,
        c,
        y,
        adjusted=False
    )

    fit1 = sample_model(
        pm,
        m1,
        args.quick,
        seed=2026
    )

    diagnostics(
        az,
        fit1,
        "unadjusted",
        out
    )

    # Model 2: With confounder.

    print(
        "\nModel 2: With Confounder"
    )

    m2 = make_model(
        pm,
        x,
        c,
        y,
        adjusted=True
    )

    fit2 = sample_model(
        pm,
        m2,
        args.quick,
        seed=2027
    )

    diagnostics(
        az,
        fit2,
        "adjusted",
        out
    )

    # Compare the two models.

    compare_models(
        fit1,
        fit2,
        out
    )

    # Posterior predictive check and causal contrast.

    posterior_predictions(
        df,
        fit2,
        x_scale,
        out
    )

    print(
        "\nDone. Outputs in:",
        out.resolve()
    )

    print(
        "Discuss prior plausibility, diagnostics, "
        "DNF selection bias, unmeasured confounding, "
        "repeated drivers/races, and grid-slot interference."
    )


if __name__ == "__main__":
    main()
