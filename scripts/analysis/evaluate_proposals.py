"""Score the prospective proposal set (propose_candidates.py) against its MLIP
phonons: did the proposals land on their targets, more often than random
controls from the same pool, and was the forward model right about them?

Inputs, in --set (default data/proposals/mp_pool_v1):
    proposals.csv, targets.csv     from propose_candidates.py
    mlip/selection/                select_stable_polymorphs.py --group-by run --mp-metadata pool_metadata.csv
    mlip/design_descriptors.csv    extract_design_descriptors.py (+ _quantiles.npz)
Targets are the notebook's (descriptor_selection.ipynb cell 5), shape PCs in the
MP training basis, re-read from each target's medoid row (--frozen-targets: as
in targets.csv; predicted_miss is always against targets.csv); units are the gauntlet MLIP noise (data/target_clusters/noise_scale.csv).

A structure is scored only if its selected state passes the training-set cuts
(dynamically stable, every site assigned, A and B sublattices present); the rest
are listed as not scored, with the reason. A dynamically unstable proposal is a
feasibility miss, not a target miss.

Measures (all in noise units):
    miss       Chebyshev distance to the target over the four scalar axes
               (log_omega_log, rel_centroid_A, rel_width_A, rel_centroid_B,
               |y_j - t_j| / noise_j) and a shape axis: the log-W2 distance between
               the structure's and the target medoid's vDOS, W2 on ln Q(p) - <ln Q>
               (ln of Q/omega_log; descriptor_selection.md 2a: W2^2 = mean over the
               quantile levels of the squared difference). Log, so a shift counts
               relatively: a rattler moving 0.30 -> 0.25 w_bar counts like a stretch
               band moving 2.0 -> 1.67. The two lowest levels (p < 1/32: acoustic, set by
               the q-mesh, up to 70% of W2^2 otherwise) are dropped; then ~20% / 25% /
               45% of W2^2 comes from p < 0.2 / 0.2-0.8 / >= 0.8. The noise unit is the
               model-to-model spread on the gauntlet (same source as noise_scale.csv):
               sqrt(sum_m W2^2(m, mean) / (n-1)).
    worst_axis the axis that sets miss
    miss_pc1   the same with the shape axis = |d shape_pc1|, the metric the proposals
               were ranked on (the forward model predicts shape_pc1, not a quantile
               function, so predicted_miss is on this scale)
    miss_w2    the same with linear W2 of Q(p)/w_bar (~75% of its W2^2 is the stretch band)
    hit@tol    miss <= tol, for tol in HIT_TOLS
    proposals: each against its own target; controls: each against every target
               (the base rate without the model)
    forward model: z_j = (y_j - mu_j) / sigma_j per axis (calibration: |z| <= 2
               should hold ~95% of the time) and the residual in noise units

Outputs, in <set>/mlip/:
    evaluation.csv     one row per proposal / control x target: y, mu, sigma, miss, z
    evaluation_summary.csv   hit rates by metric (miss / miss_pc1 / miss_w2), role and tol, with n
    fig_evaluation.png  (a) per-target miss, proposals vs controls; (b) predicted vs
                       measured miss_pc1 of the proposals; (c) measured vs predicted per axis
    fig_shape_w2.png   (a) |d shape_pc1| vs W2 and vs log-W2; (b) miss_pc1 vs miss; (c) target
                       vs closest/farthest proposal Q(p)/w_bar by log-W2, log y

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
NON_SHAPE = [c for c in CORE_TARGETS if c != "shape_pc1"]
LEVELS = (np.arange(64) + 0.5) / 64
LOG_KEEP = LEVELS >= 1 / 32  # log-W2: drop the two acoustic, q-mesh-set levels
GAUNTLET_Q = PROJECT_ROOT / "data" / "phonon_benchmark" / "design_descriptors_gauntlet_quantiles.npz"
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


def shape(Q: np.ndarray) -> np.ndarray:
    """Scale-free quantile functions Q(p) / w_bar (rows)."""
    return Q / Q.mean(axis=-1, keepdims=True)


def log_shape(Q: np.ndarray) -> np.ndarray:
    """ln Q(p) - <ln Q> on LOG_KEEP levels: ln of Q / omega_log, scale-free in log space."""
    lq = np.log(Q[..., LOG_KEEP])
    return lq - lq.mean(axis=-1, keepdims=True)


SHAPES = {"w2": shape, "w2log": log_shape}
AXES = NON_SHAPE + ["shape (log-W2)"]


def w2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Wasserstein-2 distance between quantile functions on the same levels."""
    return np.sqrt(((a - b) ** 2).mean(axis=-1))


def w2_noise(transform=shape, path: Path = GAUNTLET_Q) -> float:
    """Model-to-model W2 spread of the shape on the gauntlet: the W2 analogue of
    the per-axis std in noise_scale.csv (one structure, 8 MLIPs)."""
    M = transform(np.load(path)["quantiles_cm1"])
    return float(np.sqrt((w2(M, M.mean(axis=0)) ** 2).sum() / (len(M) - 1)))


def target_shapes(targets: pd.DataFrame, g: dict, noise: pd.Series) -> dict[str, np.ndarray]:
    """target_id -> quantile function (cm-1) of its medoid (the training row of
    medoid_run_name closest to the target vector, if the run has several)."""
    df, T, Qs = g["df"], g["T"], g["Q"]
    out = {}
    for tid, t in targets.iterrows():
        rows = np.flatnonzero(df["run_name"].to_numpy() == t["medoid_run_name"])
        if not len(rows):
            raise SystemExit(f"target {tid}: medoid {t['medoid_run_name']} not in the training table")
        d = ((T.iloc[rows][CORE_TARGETS] - t[CORE_TARGETS].astype(float)) / noise).abs().max(axis=1)
        if d.min() > 1e-6:
            print(f"warning: target {tid} is {d.min():.2g} noise units from its medoid's row")
        out[tid] = Qs[rows[int(np.argmin(d.to_numpy()))]]
    return out


def refresh_targets(targets: pd.DataFrame, g: dict, noise: pd.Series) -> pd.DataFrame:
    """targets.csv with each target vector replaced by its medoid's current
    values (the row of medoid_run_name closest to the frozen vector); prints
    any target that moved by more than 0.1 noise units."""
    df, T = g["df"], g["T"]
    out = targets.copy()
    for tid, t in targets.iterrows():
        rows = np.flatnonzero(df["run_name"].to_numpy() == t["medoid_run_name"])
        new = T.iloc[rows][CORE_TARGETS]
        dev = ((new - t[CORE_TARGETS].astype(float)) / noise).abs()
        best = new.iloc[int(np.argmin(dev.max(axis=1).to_numpy()))]
        shift = ((best - t[CORE_TARGETS].astype(float)) / noise)
        if shift.abs().max() > 0.1:
            print(f"target {tid} ({t['medoid_run_name']}) moved since targets.csv, noise units: "
                  + ", ".join(f"{c} {v:+.2f}" for c, v in shift.items() if abs(v) > 0.1))
        out.loc[tid, CORE_TARGETS] = best.to_numpy()
    return out


def measured(set_dir: Path, g: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """(Y, status, shapes): core targets of every scored run (index run_name), per
    run whether it was scored and why not, and each scored run's quantile function (cm-1)."""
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
    return Y[CORE_TARGETS], status.set_index("run_name"), dict(zip(ok["run_name"], Q))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", type=Path, default=PROJECT_ROOT / "data" / "proposals" / "mp_pool_v1")
    parser.add_argument("--frozen-targets", action="store_true",
                        help="Score against targets.csv as written by propose_candidates.py instead of the medoids' "
                             "current descriptor values (they differ where a medoid's descriptors were recomputed, "
                             "e.g. the 2026-12-04 A-site fix moved t5, Ca3Cr2O7)")
    args = parser.parse_args()
    noise = pd.read_csv(PROJECT_ROOT / "data" / "target_clusters" / "noise_scale.csv",
                        index_col=0)["noise"].reindex(CORE_TARGETS)
    prop = pd.read_csv(args.set / "proposals.csv")
    targets = pd.read_csv(args.set / "targets.csv").set_index("target_id")
    g = notebook_tables()
    Y, status, qshape = measured(args.set, g)
    noise_w2 = {m: w2_noise(f) for m, f in SHAPES.items()}
    tshape = target_shapes(targets, g, noise)
    if not args.frozen_targets:
        targets = refresh_targets(targets, g, noise)
    print(f"W2 shape noise units (gauntlet, 8 MLIPs): linear {noise_w2['w2']:.4f} (units of w_bar), "
          f"log {noise_w2['w2log']:.4f}")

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
                dev = ((y - t) / noise).abs()
                r["miss_pc1"] = dev.max()
                r["d_shape_pc1"] = dev["shape_pc1"]
                for m, f in SHAPES.items():
                    r[f"{m}_shape"] = w2(f(qshape[p["name"]]), f(tshape[tid])) / noise_w2[m]
                r["miss_w2"] = max(dev[NON_SHAPE].max(), r["w2_shape"])
                axes = pd.Series([*dev[NON_SHAPE], r["w2log_shape"]], index=AXES)
                r["miss"], r["worst_axis"] = axes.max(), axes.idxmax()
                for c in NON_SHAPE:
                    r[f"d_{c}"] = dev[c]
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
    for metric in ("miss", "miss_pc1", "miss_w2"):
        for role in ("proposal", "control"):
            s = sc[sc["role"] == role]
            for tol in HIT_TOLS:
                summ.append({"metric": metric, "role": role, "tol": tol, "n_pairs": len(s),
                             "n_structures": s["name"].nunique(), "n_hits": int((s[metric] <= tol).sum()),
                             "hit_rate": (s[metric] <= tol).mean() if len(s) else np.nan})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "evaluation_summary.csv", index=False)
    print("\nhit rate (proposal: vs its own target; control: vs every target = base rate);")
    print("shape axis: miss = log-W2 of ln Q(p) - <ln Q>; miss_pc1 = shape_pc1; miss_w2 = linear W2 of Q(p)/w_bar")
    print(summ.pivot(index="tol", columns=["metric", "role"], values="hit_rate").round(3).to_string())
    print("pairs scored:", summ.groupby("role")["n_pairs"].first().to_dict())
    p = sc[sc["role"] == "proposal"]
    print("\nproposals, per target: measured vs predicted Chebyshev miss (noise units)")
    print(p[["target_id", "formula", "x_site", "rank", "predicted_miss", "miss_pc1", "d_shape_pc1",
             "w2log_shape", "miss", "worst_axis"]].sort_values(
        ["target_id", "rank"]).round(2).to_string(index=False))
    print()
    for m in ("miss", "miss_pc1", "miss_w2"):
        print(f"median {m}: proposals {p[m].median():.2f}, controls {sc.loc[sc['role'] == 'control', m].median():.2f}")
    print("\nwhich axis sets the miss (proposals vs own target; controls vs every target):")
    fam = sc["x_site"].map(lambda x: "oxide" if x == "O" else "halide" if x in ("F", "Cl", "Br", "I") else "other")
    wa = pd.crosstab([sc["role"], fam], sc["worst_axis"]).reindex(columns=AXES, fill_value=0)
    print(wa.to_string())
    dcols = [f"d_{c}" for c in NON_SHAPE] + ["w2log_shape"]
    print("\nmedian per-axis deviation, proposals (noise units):")
    print(p.groupby(fam[p.index])[dcols].median().set_axis(AXES, axis=1).round(2).to_string())
    print("corr over all scored pairs: "
          + ", ".join(f"{a} vs {b} {sc[a].corr(sc[b]):.2f}" for a, b in
                      [("d_shape_pc1", "w2_shape"), ("d_shape_pc1", "w2log_shape"), ("w2_shape", "w2log_shape")]))
    one = sc.drop_duplicates("name")
    zc = [f"z_{c}" for c in CORE_TARGETS]
    print("\nforward model on these new compositions (one row per structure, n = %d):" % len(one))
    print(pd.DataFrame({
        "|z|<=2": (one[zc].abs() <= 2).mean().values,
        "median |resid| (noise)": one[[f"resid_{c}" for c in CORE_TARGETS]].abs().median().values,
        "corr(mu, y)": [one[f"mu_{c}"].corr(one[f"y_{c}"]) for c in CORE_TARGETS]},
        index=CORE_TARGETS).round(2).to_string())
    figure(sc, one, out)
    figure_w2(sc, qshape, tshape, out)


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
    a.set_ylabel("Chebyshev miss, shape = log-W2 (noise units)")
    a.set_title("(a) distance to each target: proposals vs random pool controls (band: within ±3)",
                fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=7.5, loc="upper left")

    p = sc[sc["role"] == "proposal"]
    lim = [0.8, max(p["miss_pc1"].max(), p["predicted_miss"].max()) * 1.2]
    b.plot(lim, lim, color=GREY, lw=1)
    b.scatter(p["predicted_miss"], p["miss_pc1"], s=22, color=BLUE, edgecolor="white", lw=0.5)
    b.set_xscale("log")
    b.set_yscale("log")
    for ax_ in (b.xaxis, b.yaxis):
        ax_.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    b.set_xlim(lim)
    b.set_ylim(lim)
    b.set_xlabel("predicted miss (GP mean)")
    b.set_ylabel("measured miss_pc1 (MLIP)")
    b.set_title("(b) proposals: predicted vs measured (shape = shape_pc1)", fontsize=9, loc="left")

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


def figure_w2(sc: pd.DataFrame, qshape: dict, tshape: dict, out: Path) -> None:
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.0), gridspec_kw={"wspace": 0.35})
    x = sc["d_shape_pc1"].clip(lower=0.1)
    a.scatter(x, sc["w2_shape"], s=16, facecolor="none", edgecolor=GREY, lw=0.8, label="linear W2")
    a.scatter(x, sc["w2log_shape"], s=16, color=BLUE, edgecolor="white", lw=0.4, label="log-W2")
    for role, col, sz in (("control", GREY, 14), ("proposal", BLUE, 24)):
        s = sc[sc["role"] == role]
        b.scatter(s["miss_pc1"], s["miss"], s=sz, color=col, edgecolor="white", lw=0.4, label=role)
    for ax, lo in ((a, 0.1), (b, 0.8)):
        ax.set_xscale("log")
        ax.set_yscale("log")
        hi = 1.15 * max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], color=GREY, lw=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        for ax_ in (ax.xaxis, ax.yaxis):
            ax_.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_xlabel("|Δ shape_pc1| (noise units, floored at 0.1)")
    a.set_ylabel("W2 shape distance (noise units)")
    a.set_title("(a) shape axis alone, all scored pairs", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    b.fill_between([0.8, 2], 0.8, 2, color="#eeede9", lw=0, zorder=0)
    b.set_xlabel("miss_pc1, shape axis = shape_pc1")
    b.set_ylabel("miss, shape axis = log-W2")
    b.set_title("(b) Chebyshev miss (band: both ≤ 2)", fontsize=9, loc="left")
    b.legend(frameon=False, fontsize=8, loc="upper left")
    p = sc[sc["role"] == "proposal"].sort_values("w2log_shape")
    shown = set()
    for r, col in ((p.iloc[0], BLUE), (p.iloc[-1], ORANGE)):
        if r["target_id"] not in shown:
            c.plot(LEVELS, shape(tshape[r["target_id"]]), color=INK, lw=2, ls="--" if shown else "-",
                   label=f"target {r['target_id']}")
            shown.add(r["target_id"])
        c.plot(LEVELS, shape(qshape[r["name"]]), color=col, lw=1.6,
               label=f"{r['formula']} (for {r['target_id']}): log-W2 {r['w2log_shape']:.1f}, "
                     f"W2 {r['w2_shape']:.1f}")
    c.axvline(0.8, color=GREY, lw=0.8, ls=":")
    c.axvspan(0, 1 / 32, color="#eeede9", lw=0, zorder=0)
    c.set_yscale("log")
    c.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.2, 0.3, 0.5, 1, 2, 3]))
    c.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    c.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    c.set_xlim(0, 1)
    c.set_xlabel("fraction of modes below, p (shaded: dropped from log-W2)")
    c.set_ylabel("Q(p) / ω̄ (log scale)")
    c.set_title("(c) closest and farthest proposal by log-W2", fontsize=9, loc="left")
    c.legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(out / "fig_shape_w2.png", dpi=170, bbox_inches="tight")


if __name__ == "__main__":
    main()
