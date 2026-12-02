
"""F1 Final Project — Bayesian Ordered Logistic Regression."""

import matplotlib
matplotlib.use("Agg")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymc as pm
import pytensor.tensor as pt
import arviz as az
from scipy import stats
from scipy.special import expit

RESULTS = Path("Results")
RESULTS.mkdir(exist_ok=True)


def make_model(X, C, Y, adjusted=True):
    # Bayesian ordered logistic regression
    with pm.Model() as model:
        bX = pm.Normal("bX", 0, 1)
        phi = bX * X

        if adjusted:
            bC = pm.Normal("bC", 0, 1)
            phi = phi + bC * C

        k1 = pm.Normal("k1", 0, 2)
        delta = pm.HalfNormal("delta", 1.5, shape=4)

        kappa = pm.Deterministic(
            "kappa",
            pt.concatenate([
                k1[None],
                k1 + pt.cumsum(delta)
            ])
        )

        pm.OrderedLogistic(
            "Y",
            eta=phi,
            cutpoints=kappa,
            observed=Y,
            compute_p=False
        )

    return model


def sample_tiers(phi, kappa, rng):
    # Simulate outcomes Y = 0, 1, 2, 3, 4, 5
    cumulative = expit(
        kappa[None, :] - phi[:, None]
    )

    return (
        rng.uniform(size=len(phi))[:, None] > cumulative
    ).sum(axis=1)


def main():

    # 1. Load F1 data

    df = pd.read_csv(
        "Data/f1db-races-race-results.csv",
        low_memory=False
    )

    df = df[df["year"].between(2014, 2025)].copy()

    for col in [
        "round", "gridPositionNumber",
        "positionNumber", "points"
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["points"] = df["points"].fillna(0)

    # Previous five GP constructor points

    team = df.groupby(
        ["year", "round", "constructorId"],
        as_index=False
    )["points"].sum()

    rounds = df[["year", "round"]].drop_duplicates()
    teams = df[["year", "constructorId"]].drop_duplicates()

    history = teams.merge(rounds, on="year")

    history = history.merge(
        team,
        on=["year", "round", "constructorId"],
        how="left"
    )

    history["points"] = history["points"].fillna(0)

    history = history.sort_values(
        ["year", "constructorId", "round"]
    )

    history["recent_points"] = history.groupby(
        ["year", "constructorId"]
    )["points"].transform(
        lambda s: s.shift(1).rolling(
            5, min_periods=5
        ).sum()
    )

    df = df.merge(
        history[
            ["year", "round", "constructorId", "recent_points"]
        ],
        on=["year", "round", "constructorId"],
        how="left",
        validate="many_to_one"
    )

    df = df[
        (df["round"] >= 6)
        & (df["gridPositionNumber"] >= 1)
        & (df["positionNumber"] >= 1)
    ].dropna(
        subset=[
            "gridPositionNumber",
            "positionNumber",
            "recent_points"
        ]
    ).copy()

    # 2. Create outcome Y and standardize X, C
    # Y=0: 16th+, Y=1: 11th-15th, Y=2: 8th-10th
    # Y=3: 5th-7th, Y=4: 2nd-4th, Y=5: 1st

    df["Y"] = np.select(
        [
            df["positionNumber"] == 1,
            df["positionNumber"] <= 4,
            df["positionNumber"] <= 7,
            df["positionNumber"] <= 10,
            df["positionNumber"] <= 15
        ],
        [5, 4, 3, 2, 1],
        default=0
    )

    df["grid_advantage"] = -df["gridPositionNumber"]

    x_mean = df["grid_advantage"].mean()
    x_sd = df["grid_advantage"].std()

    c_mean = df["recent_points"].mean()
    c_sd = df["recent_points"].std()

    if x_sd <= 0 or c_sd <= 0 or not np.isfinite(
        [x_sd, c_sd]
    ).all():
        raise ValueError("X and C need variation.")

    X = (
        (df["grid_advantage"] - x_mean) / x_sd
    ).to_numpy()

    C = (
        (df["recent_points"] - c_mean) / c_sd
    ).to_numpy()

    Y = df["Y"].to_numpy(dtype="int64")

    print("Observations:", len(Y))
    print("Categories:", np.bincount(Y, minlength=6))

    # 3. Prior predictive simulation

    rng = np.random.default_rng(2026)
    n_prior = 1000

    bX_prior = stats.norm.rvs(
        0, 1, size=n_prior, random_state=rng
    )

    bC_prior = stats.norm.rvs(
        0, 1, size=n_prior, random_state=rng
    )

    k1_prior = stats.norm.rvs(
        0, 2, size=n_prior, random_state=rng
    )

    delta_prior = stats.halfnorm.rvs(
        scale=1.5,
        size=(n_prior, 4),
        random_state=rng
    )

    cuts_prior = np.column_stack([
        k1_prior,
        k1_prior[:, None] + np.cumsum(
            delta_prior, axis=1
        )
    ])

    # Original reference: X=0, C=0

    baseline = expit(-cuts_prior[:, 3])

    print(
        "Prior P(top 4) at X=C=0:",
        np.quantile(baseline, [0.055, 0.5, 0.945])
    )

    fig, ax = plt.subplots()

    ax.hist(baseline, bins=30)

    ax.set(
        xlabel="Prior P(top 4), X=0, C=0",
        ylabel="Frequency"
    )

    fig.tight_layout()
    fig.savefig(
        RESULTS / "01_prior_baseline.png", dpi=160
    )
    plt.close(fig)

    # NEW: Prior predictive for different X and C

    x_values = np.linspace(-2, 2, 50)

    fig, ax = plt.subplots(figsize=(8, 4.5))

    for c_value in [-1, 0, 1]:

        phi = (
            bX_prior[:, None] * x_values[None, :]
            + bC_prior[:, None] * c_value
        )

        top4 = expit(
            phi - cuts_prior[:, 3, None]
        )

        lower, median, upper = np.quantile(
            top4,
            [0.055, 0.5, 0.945],
            axis=0
        )

        line, = ax.plot(
            x_values, median,
            label=f"C = {c_value}"
        )

        ax.fill_between(
            x_values, lower, upper,
            color=line.get_color(),
            alpha=0.09
        )

    ax.set(
        xlabel="Standardized grid advantage X",
        ylabel="Prior P(top 4)",
        title="Prior Predictive: Median and 89% Interval",
        ylim=(0, 1)
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        RESULTS / "02_prior_predictive_X_C.png",
        dpi=160
    )
    plt.close(fig)

    # 4. Parameter recovery using simulated data

    rng = np.random.default_rng(123)

    C_sim = rng.normal(size=1200)

    X_sim = (
        0.6 * C_sim
        + 0.8 * rng.normal(size=1200)
    )

    true_bX = 0.8
    true_bC = 0.6

    true_kappa = np.array([
        -2, -0.8, 0.3, 1.5, 2.7
    ])

    phi_sim = (
        true_bX * X_sim
        + true_bC * C_sim
    )

    Y_sim = sample_tiers(
        phi_sim, true_kappa, rng
    )

    sim_model = make_model(X_sim, C_sim, Y_sim)

    with sim_model:
        sim_fit = pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            cores=2,
            random_seed=123,
            target_accept=0.95
        )

    sim_summary = az.summary(
        sim_fit,
        var_names=["bX", "bC", "kappa"],
        hdi_prob=0.89
    )

    sim_summary.to_csv(
        RESULTS / "simulation_recovery.csv"
    )

    print("Simulated true bX=0.8, true bC=0.6")
    print(sim_summary.loc[["bX", "bC"]])

    axes = np.asarray(
        az.plot_posterior(
            sim_fit,
            var_names=["bX", "bC"],
            hdi_prob=0.89
        )
    ).ravel()

    axes[0].axvline(
        true_bX, color="red", linestyle="--"
    )

    axes[1].axvline(
        true_bC, color="red", linestyle="--"
    )

    plt.tight_layout()
    plt.savefig(
        RESULTS / "03_parameter_recovery.png",
        dpi=160
    )
    plt.close("all")

    # 5. Fit two real-data models

    # Model 1: Without confounder C

    m1 = make_model(X, C, Y, adjusted=False)

    with m1:
        fit1 = pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            cores=2,
            random_seed=123,
            target_accept=0.95
        )

    # Model 2: With confounder C

    m2 = make_model(X, C, Y, adjusted=True)

    with m2:
        fit2 = pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            cores=2,
            random_seed=124,
            target_accept=0.95
        )

    # Posterior summaries and diagnostics

    s1 = az.summary(
        fit1,
        var_names=["bX", "kappa"],
        hdi_prob=0.89
    )

    s2 = az.summary(
        fit2,
        var_names=["bX", "bC", "kappa"],
        hdi_prob=0.89
    )

    print("Model 1:\n", s1)
    print("Model 2:\n", s2)

    s1.to_csv(RESULTS / "model1_summary.csv")
    s2.to_csv(RESULTS / "model2_summary.csv")

    for name, fit in [
        ("Model 1", fit1),
        ("Model 2", fit2)
    ]:
        print(
            name, "divergences:",
            int(fit.sample_stats["diverging"].sum())
        )

    az.plot_trace(
        fit2,
        var_names=["bX", "bC"]
    )

    plt.tight_layout()
    plt.savefig(
        RESULTS / "04_mcmc_trace.png", dpi=160
    )
    plt.close("all")

    # 6. Compare Model 1 and Model 2

    b1 = fit1.posterior["bX"].values.reshape(-1)
    bX = fit2.posterior["bX"].values.reshape(-1)

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(
        b1, bins=35, density=True,
        alpha=0.5, label="Model 1 (no C)"
    )

    ax.hist(
        bX, bins=35, density=True,
        alpha=0.5, label="Model 2 (with C)"
    )

    ax.axvline(
        0, color="black", linestyle="--"
    )

    ax.set(
        xlabel="Posterior bX",
        ylabel="Density"
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        RESULTS / "05_compare_models.png", dpi=160
    )
    plt.close(fig)

    # 7. Posterior predictive check

    post = fit2.posterior

    bC = post["bC"].values.reshape(-1)
    kappa = post["kappa"].values.reshape(-1, 5)

    selected = np.linspace(
        0, len(bX) - 1, 300, dtype=int
    )

    rng = np.random.default_rng(321)

    expected_freq = []
    replicated_freq = []

    for j in selected:

        phi = bX[j] * X + bC[j] * C

        cumulative = expit(
            kappa[j][None, :] - phi[:, None]
        )

        probs = np.diff(
            np.column_stack([
                np.zeros(len(Y)),
                cumulative,
                np.ones(len(Y))
            ]),
            axis=1
        )

        expected_freq.append(
            probs.mean(axis=0)
        )

        y_rep = (
            rng.uniform(size=len(Y))[:, None] > cumulative
        ).sum(axis=1)

        replicated_freq.append(
            np.bincount(
                y_rep, minlength=6
            ) / len(Y)
        )

    expected_freq = np.array(expected_freq)
    replicated_freq = np.array(replicated_freq)

    observed = (
        np.bincount(Y, minlength=6) / len(Y)
    )

    predicted = expected_freq.mean(axis=0)

    mean_lo, mean_hi = np.quantile(
        expected_freq,
        [0.055, 0.945],
        axis=0
    )

    pred_lo, pred_hi = np.quantile(
        replicated_freq,
        [0.055, 0.945],
        axis=0
    )

    x = np.arange(6)

    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.bar(
        x - 0.16, observed,
        width=0.32, label="Observed"
    )

    ax.bar(
        x + 0.16, predicted,
        width=0.32, label="Posterior Mean"
    )

    # Uncertainty of posterior mean

    ax.errorbar(
        x + 0.16,
        predicted,
        yerr=[
            np.maximum(predicted - mean_lo, 0),
            np.maximum(mean_hi - predicted, 0)
        ],
        fmt="none",
        capsize=3,
        label="89% Mean Interval"
    )

    # Uncertainty of replicated predictions

    ax.vlines(
        x + 0.37,
        pred_lo,
        pred_hi,
        linewidth=3,
        label="89% Predictive Interval"
    )

    ax.set(
        xlabel="Finishing Category (0-5)",
        ylabel="Proportion",
        xticks=x
    )

    ax.legend(fontsize=8)
    fig.tight_layout()

    fig.savefig(
        RESULTS / "06_posterior_predictive.png",
        dpi=160
    )
    plt.close(fig)

    # 8. Grid 2 vs Grid 10 Top-four probability

    X2 = (-2 - x_mean) / x_sd
    X10 = (-10 - x_mean) / x_sd

    p2 = np.array([
        expit(
            bX[j] * X2
            + bC[j] * C
            - kappa[j, 3]
        ).mean()
        for j in range(len(bX))
    ])

    p10 = np.array([
        expit(
            bX[j] * X10
            + bC[j] * C
            - kappa[j, 3]
        ).mean()
        for j in range(len(bX))
    ])

    effect = p2 - p10

    print("P(top 4 | Grid 2):", p2.mean())
    print("P(top 4 | Grid 10):", p10.mean())
    print("Difference:", effect.mean())

    print(
        "89% percentile interval:",
        np.quantile(effect, [0.055, 0.945])
    )

    pd.DataFrame({
        "P_grid2": p2,
        "P_grid10": p10,
        "difference": effect
    }).to_csv(
        RESULTS / "top4_posterior_draws.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(effect, bins=35)

    ax.axvline(
        0, color="black", linestyle="--"
    )

    ax.set(
        xlabel="P(top 4 | Grid 2) - P(top 4 | Grid 10)",
        ylabel="Posterior Draws"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS / "07_top4_difference.png",
        dpi=160
    )
    plt.close(fig)

    print("Saved results in:", RESULTS.resolve())


if __name__ == "__main__":
    main()
