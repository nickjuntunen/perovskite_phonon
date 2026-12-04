"""Score the prospective proposal set (propose_candidates.py) against its MLIP
phonons: did the proposals land on their targets, more often than random
controls from the same pool, and was the forward model right about them?

Inputs, in --set (default data/proposals/mp_pool_v1):
    proposals.csv, targets.csv     from propose_candidates.py
    mlip/selection/                select_stable_polymorphs.py --group-by run --mp-metadata pool_metadata.csv
    mlip/design_descriptors.csv    extract_design_descriptors.py (+ _quantiles.npz)
Targets are the notebook's (descriptor_selection.ipynb cell 5), shape PCs in the
MP training basis; units are the gauntlet MLIP noise (data/target_clusters/noise_scale.csv).

A structure is scored only if its selected state passes the training-set cuts
(dynamically stable, every site assigned, A and B sublattices present); the rest
are listed as not scored, with the reason. A dynamically unstable proposal is a
feasibility miss, not a target miss.

Measures:
    miss       Chebyshev distance to the target, max_j |y_j - t_j| / noise_j
    hit@tol    miss <= tol, for tol in HIT_TOLS
    proposals: each against its own target; controls: each against every target
               (the base rate without the model)
    forward model: z_j = (y_j - mu_j) / sigma_j per axis (calibration: |z| <= 2
               should hold ~95% of the time) and the residual in noise units

Outputs, in <set>/mlip/:
    evaluation.csv     one row per proposal / control x target: y, mu, sigma, miss, z
    evaluation_summary.csv   hit rates by role and tol, with n
    fig_evaluation.png  (a) per-target miss, proposals vs controls; (b) predicted vs
                       measured miss of the proposals; (c) measured vs predicted per axis

Usage: uv run python3 scripts/analysis/evaluate_proposals.py [--set data/proposals/mp_pool_v1]
"""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CORE_TARGETS = ["log_omega_log", "rel_centroid_A", "rel_width_A", "shape_pc1", "rel_centroid_B"]
HIT_TOLS = (2.0, 3.0, 5.0)
GREY, BLUE, ORANGE, INK = "#8a8984", "#2a78d6", "#eb6834", "#333333"


def notebook_tables() -> dict:
    cwd = os.getcwd()
    os.chdir(PROJECT_ROOT)
    try:
        g: dict = {}
        exec(open(PROJECT_ROOT / "gp_vs_tree" / "gp_setup.py").read(), g)
    finally:
        os.chdir(cwd)
    return g


def measured(set_dir: Path, g: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Y, status): core targets of every scored run (index run_name), and per
    run whether it was scored and why not."""
    m = set_dir / "mlip"
    design = pd.read_csv(m / "design_descriptors.csv")
    poly = pd.read_csv(m / "selection" / "stable_polymorphs.csv")
    poly["key"] = poly["run_name"] + "/" + poly["state"]
    d = design.merge(poly[["key", "dynamically_stable", "omega_min_cm1"]], on="key", how="inner")
    reason = pd.Series("", index=d.index)
    if "error" in d:
        reason[d["error"].notna()] = "descriptor error"
    reason[(reason == "") & ~d["dynamically_stable"].astype(bool)] = "dynamically unstable"
    reason[(reason == "") & (d["sublattice_unassigned"] != 0)] = "sites unassigned"
    reason[(reason == "") & ((d["n_A"] == 0) | (d["n_B"] == 0))] = "no A or B sublattice"
    status = pd.DataFrame({"run_name": d["run_name"], "state": d["state"], "omega_min_cm1": d["omega_min_cm1"],
                           "not_scored": reason})
    ok = d[reason == ""].reset_index(drop=True)
    Y = g["phonon_targets"](ok)
    qz = np.load(m / "design_descriptors_quantiles.npz")
    qmap = dict(zip(qz["keys"], qz["quantiles_cm1"]))
    Q = np.array([qmap[k] for k in ok["key"]])
    S = g["shape_pca"].transform(Q / Q.mean(axis=1, keepdims=True))
    for k in range(g["n_shape"]):
        Y[f"shape_pc{k + 1}"] = S[:, k]
    Y.index = ok["run_name"]
    return Y[CORE_TARGETS], status.set_index("run_name")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", type=Path, default=PROJECT_ROOT / "data" / "proposals" / "mp_pool_v1")
    args = parser.parse_args()
    noise = pd.read_csv(PROJECT_ROOT / "data" / "target_clusters" / "noise_scale.csv",
                        index_col=0)["noise"].reindex(CORE_TARGETS)
    prop = pd.read_csv(args.set / "proposals.csv")
    targets = pd.read_csv(args.set / "targets.csv").set_index("target_id")
    g = notebook_tables()
    Y, status = measured(args.set, g)

    rows = []
    for _, p in prop.iterrows():
        tids = [p["target_id"]] if p["role"] == "proposal" else list(targets.index)
        for tid in tids:
            r = {"name": p["name"], "formula": p["formula_pretty"], "x_site": p["x_site"], "role": p["role"],
                 "target_id": tid, "rank": p["rank"], "predicted_miss": p["predicted_miss"],
                 "computed": p["name"] in status.index,
                 "not_scored": status["not_scored"].get(p["name"], "not computed yet")}
            t = targets.loc[tid, CORE_TARGETS].astype(float)
            mu = pd.Series({c: p[f"mu_{c}"] for c in CORE_TARGETS})
            sd = pd.Series({c: p[f"sigma_{c}"] for c in CORE_TARGETS})
            r["predicted_miss_vs_target"] = ((mu - t) / noise).abs().max()
            if p["name"] in Y.index:
                y = Y.loc[p["name"]]
                r["miss"] = ((y - t) / noise).abs().max()
                for c in CORE_TARGETS:
                    r[f"y_{c}"], r[f"mu_{c}"], r[f"sigma_{c}"] = y[c], mu[c], sd[c]
                    r[f"z_{c}"] = (y[c] - mu[c]) / sd[c]
                    r[f"resid_{c}"] = (y[c] - mu[c]) / noise[c]
            rows.append(r)
    ev = pd.DataFrame(rows)
    out = args.set / "mlip"
    ev.to_csv(out / "evaluation.csv", index=False)

    # ---- report
    uniq = prop.drop_duplicates("name")
    done = uniq[uniq["name"].isin(status.index)]
    print(f"computed: {len(done)}/{len(uniq)} structures "
          f"({(done['role'] == 'proposal').sum()} proposals, {(done['role'] == 'control').sum()} controls)")
    ns = status[status["not_scored"] != ""]
    if len(ns):
        print("not scored:")
        print(ns.join(uniq.set_index("name")[["role"]]).to_string())
    sc = ev[ev["miss"].notna()]
    summ = []
    for role in ("proposal", "control"):
        s = sc[sc["role"] == role]
        for tol in HIT_TOLS:
            summ.append({"role": role, "tol": tol, "n_pairs": len(s), "n_structures": s["name"].nunique(),
                         "hit_rate": (s["miss"] <= tol).mean() if len(s) else np.nan})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "evaluation_summary.csv", index=False)
    print("\nhit rate (proposal: vs its own target; control: vs every target = base rate):")
    print(summ.pivot(index="tol", columns="role", values="hit_rate").round(3).to_string())
    print("pairs scored:", summ.groupby("role")["n_pairs"].first().to_dict())
    p = sc[sc["role"] == "proposal"]
    print("\nproposals, per target: measured vs predicted Chebyshev miss (noise units)")
    print(p[["target_id", "formula", "x_site", "rank", "predicted_miss", "miss"]].sort_values(
        ["target_id", "rank"]).round(2).to_string(index=False))
    print(f"\nmedian miss: proposals {p['miss'].median():.2f}, controls "
          f"{sc.loc[sc['role'] == 'control', 'miss'].median():.2f}")
    one = sc.drop_duplicates("name")
    zc = [f"z_{c}" for c in CORE_TARGETS]
    print("\nforward model on these new compositions (one row per structure, n = %d):" % len(one))
    print(pd.DataFrame({
        "|z|<=2": (one[zc].abs() <= 2).mean().values,
        "median |resid| (noise)": one[[f"resid_{c}" for c in CORE_TARGETS]].abs().median().values,
        "corr(mu, y)": [one[f"mu_{c}"].corr(one[f"y_{c}"]) for c in CORE_TARGETS]},
        index=CORE_TARGETS).round(2).to_string())
    figure(sc, one, out)


def figure(sc: pd.DataFrame, one: pd.DataFrame, out: Path) -> None:
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GREY, "xtick.color": "#555", "ytick.color": "#555"})
    fig = plt.figure(figsize=(13, 6.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.15, 1], hspace=0.5, wspace=0.45)
    a, b = fig.add_subplot(gs[0, :3]), fig.add_subplot(gs[0, 3:])
    tids = sorted(sc["target_id"].unique())
    rng = np.random.default_rng(0)
    for k, tid in enumerate(tids):
        c = sc[(sc["role"] == "control") & (sc["target_id"] == tid)]["miss"]
        p = sc[(sc["role"] == "proposal") & (sc["target_id"] == tid)]["miss"]
        a.scatter(k - 0.17 + rng.uniform(-0.07, 0.07, len(c)), c, s=16, color=GREY, lw=0, alpha=0.8,
                  label="control vs this target" if k == 0 else None)
        a.scatter(k + 0.17 + rng.uniform(-0.07, 0.07, len(p)), p, s=22, color=BLUE, edgecolor="white", lw=0.5,
                  label="proposal for this target" if k == 0 else None)
    a.axhspan(0, 3, color="#eeede9", lw=0, zorder=0)
    a.set_yscale("log")
    a.set_yticks([1, 2, 3, 5, 10, 20, 50], ["1", "2", "3", "5", "10", "20", "50"])
    a.set_xticks(range(len(tids)), tids)
    a.set_ylabel("Chebyshev miss (MLIP-noise units)")
    a.set_title("(a) distance to each target: proposals vs random pool controls (band: within ±3)",
                fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=7.5, loc="upper left")

    p = sc[sc["role"] == "proposal"]
    lim = [0.8, max(p["miss"].max(), p["predicted_miss"].max()) * 1.2]
    b.plot(lim, lim, color=GREY, lw=1)
    b.scatter(p["predicted_miss"], p["miss"], s=22, color=BLUE, edgecolor="white", lw=0.5)
    b.set_xscale("log")
    b.set_yscale("log")
    for ax_ in (b.xaxis, b.yaxis):
        ax_.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    b.set_xlim(lim)
    b.set_ylim(lim)
    b.set_xlabel("predicted miss (GP mean)")
    b.set_ylabel("measured miss (MLIP)")
    b.set_title("(b) proposals: predicted vs measured distance", fontsize=9, loc="left")

    for k, c in enumerate(CORE_TARGETS):
        ax = fig.add_subplot(gs[1, k])
        x, y, s = one[f"mu_{c}"], one[f"y_{c}"], one[f"sigma_{c}"]
        lo, hi = np.nanmin([x.min(), y.min()]), np.nanmax([x.max(), y.max()])
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=GREY, lw=1)
        col = one["role"].map({"proposal": BLUE, "control": GREY})
        ax.errorbar(x, y, xerr=2 * s, fmt="none", ecolor="#cfcfca", lw=0.8, zorder=1)
        ax.scatter(x, y, s=16, c=col, edgecolor="white", lw=0.4, zorder=2)
        ax.set_title(c, fontsize=8.5)
        ax.set_xlabel("predicted (±2σ)")
        if k == 0:
            ax.set_ylabel("measured")
    fig.text(0.07, 0.445, "(c) forward model on the new compositions (blue: proposals, grey: controls)",
             fontsize=9, color=INK)
    fig.savefig(out / "fig_evaluation.png", dpi=170, bbox_inches="tight")
    print(f"-> {out}/evaluation.csv, evaluation_summary.csv, fig_evaluation.png")


if __name__ == "__main__":
    main()
