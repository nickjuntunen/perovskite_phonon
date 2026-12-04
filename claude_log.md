# Claude session log

Progress record for Claude Code sessions on this repo (CLAUDE.md points new sessions here).

**Conventions**
- One entry per session, newest first. Each entry has: date range, what was done, where the outputs are, current state, open threads.
- Write facts verified in the session; mark anything not checked as such.
- Keep standing constraints (Sherlock policy, workflow rules) in the section below, not in entries.
- At the end of a session, add an entry or update the current one before stopping.
- The last section is always "## Goals and key evidence (keep last; rewrite on every update)" (CLAUDE.md). New entries go above it; rewrite it on every update of this file.

## Standing constraints

- **Sherlock:** read `/etc/agents/AGENTS.md` at the start of every session and after any context compaction, plus the relevant topic files (`slurm.md`, `storage.md`, `software.md`, `policy.md`).
- **Login nodes** are for light inspection and job preparation only.
- **Jobs:**
  - Every job gets an explicit `--time`.
  - Wait at least 60 s between status checks, with no polling loops.
  - Never resubmit a failed job without finding the cause.
- **Who submits:** the user normally submits sbatch jobs. Draft the command and check it with `sbatch --test-only`.
- **Sherlock code vs local:** since 2026-11-18 the local tree contains every Sherlock code edit (see that day's entry), so local is the superset. Sherlock still runs its own older copy.
  - Never sync local code over Sherlock without the user's explicit go-ahead.
  - Local makes DFT-D3(BJ) the default, which would change Sherlock's output directories and physics.
  - Copying new data directories to a new path is fine.
- **`mnt/`** is an sshfs mount of `sherlock:$SCRATCH/perovskite_phonon`. If it's empty, it's unmounted; the data isn't missing.
- **Running notebooks:** run `descriptor_selection.ipynb` with nbclient (`uv run --with nbformat --with nbclient --with ipykernel python run_nb.py <in> <out>`). Don't set `MPLBACKEND=Agg` for notebooks; do set it for scripts.

---

## 2026-12-04 (afternoon): log-W2 shape axis, A-site fix applied

- **shape_pc1 checks:** stable as a basis (bootstrap |cos| 1.000, per-family PC1 |cos| 0.96–0.99), and ≈ the top-20%-minus-rest contrast of Q/ω̄ (r ≥ 0.99 in every family). But the cut is fixed at p = 0.8 while the real gap moves (median p_gap 0.80 halides, 0.94 oxides), so it doesn't mean "stretch-band separation" for most oxides.
- **Shape axis now log-W2** (`evaluate_proposals.py`, `miss`): W2 between ln Q(p) − ⟨ln Q⟩ of the structure and the target medoid, the two lowest levels (p < 1/32, acoustic, mesh-set) dropped. Noise unit 0.0223 from the gauntlet's 8 MLIPs. Linear W2 is 77% stretch band and 3% soft end; log-W2 is 44% and 19%. `miss_pc1` (the shape_pc1 version, the metric the proposals were ranked on) and `miss_w2` (linear) are kept; new `worst_axis` and per-axis `d_*` columns; `fig_shape_w2.png`.
- **Schematic:** `scripts/analysis/plot_target_schematic.py` → `data/target_clusters/target_schematic.png`. Four panels (cell, scalar targets on a cartoon vDOS, log-W2 shape, hit box), labels only.
- **A-site fix, applied at the user's go-ahead** (approved 2026-12-04; the user also asked to raise the guard from 4.5):
  - `assign_sublattices`: if B is listed, A isn't, and exactly one cation element is on neither list, that element is A when its median ECoN ≥ `ECON_ELIM_MIN` = **5.75**. Below that: oxyanion formers (~3) and the small cations of non-perovskite orderings (LiNbO₃-type Li 5.4, ilmenite FeSnO₃ 5.5, Mg₂BB′O₆ 5.2–5.5, Zn₂BB′O₆ 3.3–4.6, In⁺ halides 5.3–5.7) stay unassigned and drop. BiFeO₃'s Bi (5.80) and ScMnO₃'s Sc (5.88) are kept. AgNbO₃'s Ag reads 4.2–4.6 and stays dropped (pool only).
  - New `src/analysis/site_overrides.py`: hand-made A lists for the multi-leftover entries (9 MP sweep, 20 pool incl. the Ca–Mn oxides). Applied in `extract_design_descriptors.py`, `composition_features.mp_feature_rows` and `propose_candidates.py`.
  - Recomputed: the 283 sweep rows without a_sites (158 now pass the site cuts, was 110; none lost; other 2,941 rows bit-identical), composition features (64 rows changed), the notebook (scratchpad run; 2,694 polymorphs kept, was 2,657; PR 4.5), target clusters and noise scales (noise units unchanged to 4 decimals), proposal selection + descriptors (now on `pool_metadata.csv`; the 5 Ca–Mn oxides go from e.g. 9:23 to 16:16 A:B).
  - Scorecard moves are small except rel_centroid_A: R²w C+G 0.93 → 0.88 (R² 0.95 → 0.91); held-out anion log_k_A −0.42 → −0.13. Not yet explained; plausibly the added lone-pair Pb/Bi and K/Tl-halide A sites are harder.
  - Backups of everything overwritten: `data/pre_asite_fix_2026-12-04/`.
- **Target t5's medoid (Ca₃Cr₂O₇, a Ruddlesden–Popper phase) was itself mis-assigned:** corrected, its rel_centroid_A/rel_width_A/rel_centroid_B move by +3.3/+3.3/+3.8 noise units. `evaluate_proposals.py` now re-reads target vectors from the medoids (`--frozen-targets` for targets.csv as written); predicted_miss stays against targets.csv.
- **Interim evaluation after the fix (29/65; log-W2 shape; refreshed targets):** hits at ±2/±3/±5: proposals 5/9/15 of 19, controls 0/0/1 of 18; median miss 3.1 vs 18.8. Frozen targets: 3/5/10. rel_centroid_B still sets most misses (7 oxide proposals, 9 controls); halides miss by 3.9–13.
- **Committed** fd6dc71; the stale GP outputs removed in 30f6106 (old results stay in fd6dc71's tree; on Sherlock they're also in `gp_vs_tree/pre_asite_fix/`). Code and fixed data synced to Sherlock (md5 checked).
- **Refits submitted (at the user's request), on the fixed data:**
  - Sherlock `gp_disorder.py` GP arrays (9 tasks each, `run_gp_disorder.sbatch`) + `--summarize` jobs: base **54741636** → **54741641**; `--labels ensemble --geometry ensemble --variants base --out …/disorder_CG_ensembleL_ensembleG_gp` **54741644** → **54741646**; `--tier C --labels ensemble --variants base --out …/disorder_C_ensembleL_singleG_gp` **54741652** → **54741656**.
  - Local, tmux session `perovskite`, window `refits`, started 15:03: `gp_vs_tree/run_asite_refits.sh` runs `gp_try.py` over the 23 `gp_all.csv` targets, then the four tree-only `gp_disorder.py --no-gp` configs (9 targets each) and their summaries. Log `gp_vs_tree/run_asite_refits.log` ("ALL DONE" at the end).
- **Then:** rsync the three Sherlock output dirs back, rerun `sqs_ensemble_rescore.py` and `plot_gp_disorder.py` / `plot_gp_vs_tree.py`, update `descriptor_selection.md` §5–§9b and §12.

---

## 2026-12-04: proposal set, interim evaluation (29/65 structures)

- **Array 54580898 at 10:55:** tasks 1–4 COMPLETED; tasks 0, 5 and 6 were preempted once each and requeued; tasks 7–12 pending. 29 of 65 structures have meta.json; no failed structures in any log.
- **New `scripts/analysis/evaluate_proposals.py`:**
  - targets are the notebook's, with shape PCs in the MP basis;
  - miss is Chebyshev, in MLIP-noise units; proposals are scored against their own target, controls against every target;
  - the forward-model check is z = (y − μ)/σ;
  - outputs: `data/proposals/mp_pool_v1/mlip/{evaluation.csv, evaluation_summary.csv, fig_evaluation.png}`.
- **Pipeline for the set:**
  ```
  R=mnt/mlip_phonons_proposals/MACE-matpes-r2scan-omat-ft; O=data/proposals/mp_pool_v1/mlip
  select_stable_polymorphs.py --group-by run --root $R --out-dir $O/selection --no-copy-structures --mp-metadata $O/site_metadata.csv
  extract_design_descriptors.py --root $R --polymorphs-csv $O/selection/stable_polymorphs.csv --candidates-csv $O/selection/candidates.csv --out-csv $O/design_descriptors.csv
  evaluate_proposals.py
  ```
- **`select_stable_polymorphs.py --mp-metadata` (new):**
  - Without it, the site lists came only from `metadata_stable.csv`, which has none of the pool structures. So every proposal got empty site lists, and the two mixed-valence Au compounds failed with "no anion found".
  - `site_metadata.csv` is `pool_metadata.csv` with the A site filled in where exactly one cation is not listed as B or X (214 of the 235 missing rows).
  - The Ca–Mn oxides list only Mn as B, so they stay on the coordination-based assignment.
  - Before the fill, K2NaNdCl6 and K2ScInCl6 had K counted on the B sublattice (n_A = 0).
- **Result:**
  - 7 of the 29 structures stay dynamically unstable, all halides.
  - At ±3, 8 of 19 proposals hit their target, against 0 of 18 control–target pairs; at ±5, 14/19 against 1/18. The median miss is 3.6 vs 20.
  - All hits are oxides; halide proposals miss by 4–13.
  - Forward model on the new compositions: correlation of predicted with measured 0.81–0.99, |z| ≤ 2 for 86–95%.
  - Only 3 controls are scored so far. See `descriptor_selection.md` §12.
- **A-site audit of the training set (checked 2026-12-04; `data/mp_perovskites/a_site_audit.csv`):**
  - `metadata_stable.csv` has no a_sites for 404 of 3,949 rows. CrystalNN undercounts A-site CN in tilted cells, so the structure check leaves those cations off both lists.
  - The descriptor fallback then assigns A per atom only if ECoN ≥ 7.5. Real A cations in tilted or lone-pair cells sit at 5.9–7.5.
  - Of the 179 stable, site-assigned training rows without a_sites:
    - 84 are dropped, because every A atom went to B (n_A = 0);
    - 30 are kept, but part of their A cations is counted as B. These are mainly Ruddlesden–Popper phases and tilted double perovskites, so their per-sublattice targets are wrong;
    - 65 are fine.
  - About 52 of the dropped formulas are genuine perovskites: PbZrO₃, PbHfO₃, PZT, PSN, NaNbO₃, KCaCl₃, K₂AgBiBr₆, K₂NaBiCl₆, Tl halides, BiFeO₃.
  - About 20 are oxyanion compounds (selenites, iodates, chlorates; ECoN 3.0), where dropping them is correct.
  - **Decision (2026-12-04): hold off.** You asked to wait, so the interim proposal evaluation isn't compared across two training sets. Do not change the site lists or rerun descriptors until you give the go-ahead.
  - **Proposed fix, for when it's approved:**
    - assign A by elimination (any cation not listed as B or X) for the 389 rows with exactly one leftover cation;
    - keep the drop where that cation's ECoN is < 4.5, i.e. oxyanion formers in selenites, iodates and chlorates;
    - give the 15 rows with two leftover cations hand-made site lists;
    - rerun `extract_design_descriptors.py` for the about 114 affected rows (delete them from the CSV first; `--resume` keys on run/state, so it won't redo them otherwise).
  - **Downstream to redo after the fix:**
    - the notebook (scorecard, §5–§8), the GP-vs-tree and `gp_disorder.py` fits, the SQS-ensemble re-scoring and the target clusters;
    - the proposal pool's C-tier site features (built the same way from `metadata_verified.csv`);
    - the proposal evaluation (`evaluate_proposals.py`; `mlip/site_metadata.csv` already uses the elimination fill for the 214 single-leftover pool rows).
- **Open:**
  - re-run the pipeline and evaluation when 54580898 finishes;
  - then decide on the A-site fix above.

---

## 2026-12-03: submissions (GP ensemble refits, proposal MLIP array); bowing-only tree refit

- **Sherlock check:** no jobs from this project had run since 2026-11-20; every job since is in `mat_tmmc`. I remounted `mnt/` after you re-opened the SSH tunnel.
- **Copied to Sherlock:** `data/mixed_halides_ensemble/analysis/{ensemble_targets.csv,ensemble_average.csv}` and `data/proposals/mp_pool_v1/{mlip_structures.txt,proposals.csv,structures/}`. All 65 listed structures are present.
- **Submitted, at your request:**
  - **GP refit on averaged labels and geometry (C+G):** array **54580879**, summary **54580881**, output `gp_vs_tree/disorder_CG_ensembleL_ensembleG_gp`.
  - **GP refit, C tier, averaged labels:** array **54580885**, summary **54580891**, output `gp_vs_tree/disorder_C_ensembleL_singleG_gp`.
  - **Proposal MLIP phonons:** `mlip-proposals`, array **54580898** (13 tasks × 5 structures, `+nod3`, 24 h), via `run_mlip_mp_array.sbatch` with STRUCTURE_LIST, MODEL, OUT_ROOT=`$SCRATCH/perovskite_phonon/mlip_phonons_proposals` and NUM_TASKS=13. Cells range from 5 to 156 atoms (median 10); each of the first three tasks gets one of the 152–156-atom Ca–Mn oxides.
- **Why the GP runs use `_gp` output dirs:** the local tree-only runs (`--no-gp`) left checkpoints in the default dirs. `gp_disorder.py` skips any (variant, scheme, fold) part that already exists, so a GP run there would never fit the GP. `sqs_ensemble_rescore.py` picks up the `_gp` dirs automatically, tagged ", gp".
- **Bowing-only tree on averaged labels and geometry (local, done):** no noise tracking, and R² changed by ≤ 0.3. Against the mean: ω_log 0.95, centroids A/B 0.61/0.67, shape_pc1 −0.42, rel_width_X −0.66. See `descriptor_selection.md` §9b.
- **Log truncation, found and fixed:** a script that edited this file looked up the Goals heading by its text, and that text also appears in the Conventions line near the top. It matched there and cut everything after it. That is how c718ff9 lost the file, and it happened again in b95b9e0; both are repaired. When editing this file by script, anchor on `\n## Goals` at the start of a line.
- **GP ensemble refits (done; all 18 tasks and both summaries COMPLETED):**
  - Rsynced back and re-scored, against the 5-cell mean on held-out series.
  - **C+G GP on averaged labels and geometry vs the single-label GP:** rel_centroid_A 0.62 → 0.84, rel_centroid_B 0.68 → 0.81, log_k_A −0.18 → 0.62, rel_width_A −0.15 → 0.27, rel_width_X −0.12 → 0.12, shape_pc1 −0.11 → 0.13, ω_log 0.94 → 0.95. Series-bootstrap CIs on the gain exclude 0 for all but ω_max. `tracks_cell` is ≈ 0.
  - **C tier fails** on every target except ω_log (0.75).
  - Written up as `descriptor_selection.md` §9b item 4.
  - `sqs_ensemble_rescore.py` figures now show the ensemble GP, with short panel titles.
- **Proposal array 54580898 (checked 15:05):**
  - Tasks 1 and 2 COMPLETED in about 8 min each; both 152-atom Ca–Mn cells are stable.
  - Task 0 was preempted once and requeued; tasks 3–12 are pending.
  - 4 of the 10 structures in tasks 1 and 2 still have small imaginary modes (−9 to −21 cm⁻¹) after the soft-mode freeze-in.
- **Next:**
  - once 54580898 finishes, run selection and descriptors on `mlip_phonons_proposals`, then compare against the targets in `proposals.csv`.

---

## 2026-11-20: SQS-ensemble post-processing and re-scoring; GP disorder and retrospective write-ups

- **Pipeline:** `scripts/analysis/postprocess_sqs_ensemble.sh [workers]` runs, in order:
  - `link_ensemble_runs.py`, which builds `data/mixed_halides_ensemble/runs/` as symlinks (reused cells point to the `reuse.csv` path);
  - selection, then `extract_design_descriptors --resume`, then `sqs_ensemble_average.py`, then `sqs_ensemble_rescore.py`.
- **Mount drop:** the first pass lost the sshfs mount partway, and 2,798 cells failed with "Transport endpoint is not connected". I remounted with `-o reconnect,ServerAliveInterval=15,ServerAliveCountMax=3`. The rerun had 0 failures and took 208 min wall time.
- **Array 52996336:** 40 tasks COMPLETED and 10 FAILED, each losing one structure. 10 cells are unfinished, all dropped.
- **Result (`descriptor_selection.md` §9b):**
  - Coverage: 3,709 stable cells, 885 compositions, 530 scored in 118 series.
  - The models predict that cell's disorder noise (`tracks_cell` 0.6–1.0). Against the 5-cell mean, the base series GP drops: rel_centroid_A 0.85 → 0.62, log_k_A 0.78 → −0.18, rel_width_X 0.20 → −0.12, shape_pc1 0.25 → −0.11. ω_log is unchanged at 0.94.
  - The tree-only refits (`gp_disorder.py --no-gp`; dirs `gp_vs_tree/disorder_{CG_ensembleL_singleG,CG_ensembleL_ensembleG,C_singleL_singleG,C_ensembleL_singleG}`) recover the centroids and log_k_A, but widths and shape stay below 0. The C tier is much worse.
- **New files:**
  - `gp_vs_tree/plot_gp_disorder.py` → `fig_gp_disorder.png`;
  - `scripts/analysis/plot_retrospective.py` → `data/proposals/retrospective/fig_retrospective.png`.
  - In `descriptor_selection.md`: §8a (GP disorder explained: the disorder features act as a pair label, and the mixtures sit off the end-member line) and §12 (retrospective: the chem clusters split by anion, so holding out a halide cluster is a held-out-anion test).
- **Repaired this log:** commit c718ff9 had cut it to 53 lines, losing every entry before 2026-11-20 and the standing constraints. I rebuilt it from 796a818 plus the 2026-11-20 job-check entry.
- **Open:**
  - GP refits with ensemble labels and geometry on Sherlock, not submitted (they need `ensemble_targets.csv` and `ensemble_average.csv` copied there);
  - the ensemble refit of the bowing-only tree;
  - the proposal `+nod3` MLIP array, still not submitted.

---

## 2026-11-20: job check — SQS ensemble, retrospective, GP disorder, zwitterion D3

- **SQS ensemble (`mlip-mixed-ens`, array 52996336, 50 tasks, no D3).** Submitted by the tmux pipeline 2026-11-19 14:18.
  - Generation: 4,143 cells for the 179 Cl/Br + Br/I series. 1,200 reuse a finished run (878 production seed-0, 322 noise-check), listed in `data/mixed_halides_ensemble/reuse.csv`; 2,943 computed.
  - As of 2026-11-20 10:56: 33 tasks COMPLETED, 7 FAILED, 10 running. Output: `$SCRATCH/perovskite_phonon/mlip_phonons_mixed_ensemble`.
  - Each FAILED task lost exactly one structure; its other runs finished. The 7 lost: 4 × "Niggli reduction failed" (K2Ca2IBr5 sqs0, Rb2Pb2Br5Cl sqs0/sqs4, RbPbBrCl2 sqs2), 1 × "Failed to recognize lattice" (Cs2NaIn(BrCl)3 sqs4), 2 × relaxation not reaching fmax 1e-3 in 1000 steps (Cs2YCu(BrCl)3 sqs2, K2Ag2Br5Cl sqs0). Not resubmitted: these are per-structure failures, dropped like production's.
- **Retrospective check (`propose_candidates.py --retrospective`), done.** Each chemical cluster held out in turn, top 8 per target, Chebyshev miss in MLIP-noise units, n = 60 target draws:

  | tol | base rate | hit rate top 8 | enrichment |
  |---|---|---|---|
  | 2 | 0.013 | 0.062 | 4.7× |
  | 3 | 0.036 | 0.183 | 5.1× |
  | 5 | 0.120 | 0.465 | 3.9× |

  Median miss is 5.3 for the top picks vs 11.7 for the pool. Per cluster (tol 3) the hit rate ranges from 0 (cluster 5) and ~0.02–0.06 (clusters 1, 6, 9) to 0.27–0.38 (clusters 0, 3, 4, 7, 8). Output: `data/proposals/retrospective/`. `propose_candidates.py` committed.
- **GP disorder (52985751 → summary 52985752), done.** `gp_vs_tree/disorder/gp_disorder.csv` (Sherlock; copy in the scratchpad). R², 672 compositions scored:
  - The X-site disorder features don't help. Held-out pair: rel_width_X base GP −3.19 → with disorder features −13.87; rel_centroid_B 0.71 → 0.30; ω_max −2.61 → −5.66; the rest change by ≤ 0.1. Within series: unchanged (±0.02).
  - Predicting the bowing only (`dis_delta`) is far worse: within series, R² from −1.8 to −18 for all but ω_log (0.59).
  - So the unseen-pair width/shape gap stays open, and these features don't close it.
- **Zwitterion D3 (52858514), done.** 10/15 COMPLETED. The 5 FAILED tasks (0, 6, 7, 10, 13) each name one structure whose relaxation missed fmax 1e-3 in 1000 steps (zw-29580-PbCl, zw-88879801-PbCl, zw-12634510-PbBr, zw-155140147-PbBr, zw-54315514-PbBr).


---

## 2026-11-18: Sherlock → local code merge, SQS noise-check post-processing, commit

- **Merge** (local only; Sherlock untouched).
  - Both trees sit on commit 272d1e1 with uncommitted work. Sherlock was overwritten with the local tree on 2026-10-02. After that:
    - On Sherlock, 12 files were edited (Oct 2–7).
    - Locally, the user refactored on 2026-11-11, from the Oct 2 tree: `phonon_pipeline.py` split out, D3 default, `src/paths.py`, `src/analysis/`, `src/utils/`.
  - Files with Sherlock mtimes ≤ Oct 2 are unchanged since the sync, so the local version stands for all of them. That includes `src/visualize.py` and `src/phonon_benchmark.py`: the refactor moved them, and dropped `parse_qe_modes`, which nothing uses.
  - **Ported from Sherlock into the local layout:**
    - `--mesh-length` (q-density vDOS mesh, `PhononRunConfig.mesh_length`) and `_dos_mesh`, which now also documents the organic-cation tetrahedron-weight memory.
    - `--reuse-fc` (`_reused_attempt`, `mlip_phonons.load_force_constant_run`, `ForceConstantRun.wall_time_s` may be None).
    - Saving `phonopy_params.yaml` before the DOS/band step (`save_dir`), and `_spectra_attempt`.
    - The soft-mode DOS mesh now comes from the first attempt's `dos_mesh`.
    - meta: `force_constants_reused`, per-attempt `dos_mesh`, `dos_mesh_length_A`.
    - `--max-env-failures`, `_is_environment_error`.
    - MACE `enable_cueq` on CUDA.
    - The array sbatch: GPU_CC 8.0/9.0 only (no sm_70 kernels), `PYTORCH_CUDA_ALLOC_CONF`, the real default MODEL path, and absolute `/scratch` log paths. The four other sbatches got the same log paths.
    - `test_mlip_mp_smoke.sbatch`, adapted to the D3 suffixes: MODEL_PATH stripping, and the label via `model_label`.
  - **Not copied:** `sourceme.sh` (environment, not in git).
  - **Tested locally** on CsPbBr3 with MACE-matpes `+nod3`, 2×2×2: a fresh run, then `--reuse-fc`, which gives `force_constants_reused: true`.
- **Commit:** `caf4727` on the new branch `merge-sherlock-refactor`, not pushed.
  - `pubchem_*.parquet` and `pubchem_*.csv` were added to `.gitignore`.
  - `get_sh_molecules.ipynb` outputs were cleared; there were 23 MB in cell 1.
- **D3 deployed to Sherlock** (user request):
  - Backup of the old Sherlock code: `$GROUP_HOME/nick/perovskite_phonon_code_backup_20261118.tar.gz`.
  - Synced the code, the top-level tracked files and `.git`. Sherlock's checkout is now exactly `caf4727` plus `sourceme.sh`. The only deletions were the moved `src/visualize.py` and `src/phonon_benchmark.py`.
  - **Zwitterions:** the user chose to redo all 90 with D3.
    - Cancelled pending tasks 52692210_[3-14].
    - The 18 no-D3 results stay in `mlip_phonons_zwitterions/MACE-matpes-r2scan-omat-ft/`.
  - **Job chain:**

    | Job | Name | What | Dependency |
    |---|---|---|---|
    | 52857069 | `install-d3` | owners/normal, 30 min. pip installs `nvalchemi-toolkit-ops==0.3.1` and `warp-lang==1.17.0` in the venv, builds `~/.cache/nvalchemiops/dftd3_parameters.pt`, and checks E_D3(cubic CsPbBr3, r2scan) = −0.407128 eV against local. Script: `$SCRATCH/perovskite_phonon/jobs/install_d3.sbatch`. | — |
    | 52857094 | `mlip-mp-smoke` | `test_mlip_mp_smoke.sbatch` with the default model, so D3 r2scan | afterok:52857069 |
    | 52857102 | `mlip-zw-d3` | `--array=0-14`, `NUM_TASKS=15`, `--mem=64G`, 6 h. Output in `mlip_phonons_zwitterions/MACE-matpes-r2scan-omat-ft-D3BJ-r2scan/`. | afterok:52857094 |

  - If any job in the chain fails, the ones after it never start (DependencyNeverSatisfied): find the cause, then scancel them.
  - **First attempt failed.** 52857069 FAILED after 8 s. The install script's `set -e` was active while sourcing `sourceme.sh`, whose `find` exits nonzero on an absent `nvidia/cuda_nvrtc`. Slurm cancelled 52857094 and 52857102 itself.
    - Fixed: `set +eo pipefail` around the source, as the array sbatch does.
    - **Resubmitted:** install **52858500** → smoke **52858505** → `mlip-zw-d3` **52858514**. Same settings as before.
- **SQS noise check:**
  - 528/529 realizations finished. The exception is `nc-sqs4-1x1x1_Cs2NaIn(BrCl)3`, which fails deterministically with "Failed to recognize lattice" (ASE bandpath) after its force constants are saved.
  - Post-processing: the three steps from `sqs_ensemble_average.py`'s docstring, with production's default `--imag-tol 1`. Log: `data/mixed_halides_noise_check_mp/analysis/postprocess.log`.
  - **Done** (23 min, 0 failures): 855 states from 528 runs, 115 compositions. 509 of 528 realizations are stable; stable realizations per composition: {2: 2, 3: 9, 4: 42, 5: 62}.
  - The notebook ran to `<scratchpad>/descriptor_selection_run.ipynb`; the user's copy is unchanged. It wrote `data/mlip_stable_polymorphs/descriptor_sqs_noise.csv`.
  - `sqs0_repro` = 0 for every target, so the noise-check seed 0 reproduces production.
  - **Ceilings on R²(series):**
    - ≥ 0.96: rel_centroid_X, cv, ω_log, S, log_k_X.
    - 0.85–0.93: low_enrich_A/X, shape_pc1–4, log_k_B, high_enrich_B, rel_centroid_A/B.
    - Disorder-limited (SNR_series ≤ 1.9): ω_max 0.73, rel_width_X 0.77, rel_width_A 0.62, rel_width_B 0.67, log_msd_A/B/X 0.35–0.62, log_k_A 0.28.
  - Re-scoring against the ensemble mean barely changes any model's R². Where models fall short, the x-dependence is unlearned, not drowned in noise; most targets have models well below their ceiling.
  - GP beats trees and linear on almost every target.
  - **Core targets, seed noise vs gauntlet MLIP noise:** ω_log 0.29×, rel_centroid_A 1.02×, rel_width_A 0.78×, shape_pc1 0.59×, rel_centroid_B 1.47×. So single-SQS noise doesn't swamp the MLIP-noise units of `cluster_targets.py`, except it inflates rel_centroid_B.

- **D3 chain result:**
  - Install **52858500** COMPLETED. E_D3(CsPbBr3) = −0.407128 eV matches local, and the cache was built.
  - Smoke **52858505** PASSED: BaSnO3, Ba2MgWO6 and CsPbBr3, label `-D3BJ-r2scan`.
  - Note: with D3, cubic CsPbBr3 is only −3.4 cm⁻¹ unstable. The soft-mode step reached Cm at +0.00 meV/atom with −7.1 cm⁻¹ left, not a tilted phase. D3 visibly softens the tilt instability; compare with no-D3 before trusting either.
  - The zwitterion D3 array **52858514** is now released and queued.
- **Why the models fail along series** (diagnostic, trees, production mixed set):
  - Within-series std is 0.2–0.47 of the total.
  - The poor targets bow: a line fits 42–63%, a quadratic 85–91%.
  - Held-out pair is much worse than held-out series (rel_centroid_B 0.51 → −0.60).
  - The C tier has no X-site disorder feature.
- **Experiment for it:**
  - `src/analysis/composition_features.py`: `x_site_disorder()` and `X_DISORDER_FEATURES` (x_mix = 1−Σx², mass_cv_X, r_spread_X, en_spread_X), from x_frac only.
  - `gp_vs_tree/gp_disorder.py`: 9 targets × {base, +dis, +dis with the bowing-only Δ target} × {held-out pair, GroupKFold(5) series} × {GP, tree}, checkpointed.
  - The quick local test reproduces the notebook's linear R²(series) for rel_centroid_A (0.1868).
  - `scripts/jobs/sherlock/run_gp_disorder.sbatch` (array 0–8, 16 CPU, 12 h, requeue).
  - Its environment is a new analysis venv, `$GROUP_HOME/nick/python_venvs/perovskite_analysis` (python/3.12.1 module, pinned to local versions), built by `$SCRATCH/perovskite_phonon/jobs/setup_analysis_venv.sbatch`.
  - Inputs copied to new Sherlock paths: `data/mlip_stable_polymorphs/` (4 files), `data/mp_perovskites/composition_features.csv`, `data/mixed_halides/analysis/` (4 files), `data/nomad/nomad_ions.json`.
  - **Jobs:** venv **52863595** → array **52863609** → summary **52863615**. Output: `~/perovskite_phonon/gp_vs_tree/disorder/gp_disorder.csv` on Sherlock.
  - **2026-11-19: venv job 52863595 FAILED** (12 min); Slurm cancelled the array and the summary.
    - Cause: Sherlock is CentOS 7 (glibc 2.17). numpy 2.5.2 has no manylinux2014 wheel, so pip built it from source, and the system assembler rejects `endbr64`.
    - Fix: `scripts/jobs/sherlock/setup_analysis_venv.sbatch` (now in the repo) installs with `--only-binary=:all:`. The pins are the newest versions with glibc-2.17 wheels: numpy 2.2.6, pandas 2.3.2, scipy 1.16.3, scikit-learn 1.7.2, matplotlib 3.11.2, mendeleev 1.3.0, pymatgen 2026.10.24. It rebuilds the venv from scratch and writes `requirements.lock` into it.
    - `install_d3.sbatch` (job 52858500, worked) is also in the repo now.
    - **Resubmitted** from the repo scripts: venv **52979192** → array **52979195** → summary **52979199**. The scratch copies of both one-off scripts were removed.
- **2026-11-19: `descriptor_selection.md` rewritten** to the 2026-11-18 notebook numbers: 2,657 MP polymorphs, PR 4.6, and the updated scorecard and held-out-anion table. New sections: §7 mixed halides, §8 GP vs trees, §9 SQS disorder noise, §10 target-space redundancy. Caveats on no-D3 data and on the stale chem clusters. The Test 6 attribution table is carried over from the 1,984-polymorph run, unverified.
- **2026-11-19: chemical clusters regenerated** (user request).
  - `cluster_compositions.py --features-csv` clusters `data/mp_perovskites/composition_features.csv`. It writes the new `data/mp_perovskites/composition_clusters.csv` (`MP_CHEM_CLUSTERS_CSV`).
    - KMeans k=10 is fitted on the 3,305 complete rows. 122 rows missing 2–4 radii are assigned to the nearest centroid over the descriptors they have. 522 rows with no oxidation state stay unlabelled.
    - ARI vs the old labels on the 2,759 shared rows: 0.93, with labels renumbered.
  - The old `data/mp_composition_clusters.csv` is untouched: `write_mp_structure_list.py` and `generate_mixed_halides.py` read it as the sweep's structure list.
  - `select_stable_polymorphs.py` now attaches the new file when it exists. New `--reattach-clusters` swaps only the cluster, t and μ columns of `candidates.csv`, `stable_polymorphs.csv` and `polymorph_clusters.csv` in place. It needs no `mnt/`, which was unmounted (I/O error).
    - Ran it: all other columns are bit-identical (round-trip floats); t and μ are identical where they existed. Backups in scratchpad `backup_chem_clusters/`.
    - Unlabelled selected polymorphs: 788 → 323 (all without oxidation states).
  - **Venv job 52979192 FAILED** (the GP chain was cancelled). Cause: PyPI `pyrovskite==1.0.0` has no `pyrovskite.data`, which `perovskite_builder.py` imports; the local venv has the GitHub build at commit 3c89f4b. Fixed: `pyproject.toml` and `setup_analysis_venv.sbatch` pin that commit (separate `--no-deps` install). The git install was tested on the login node (pure Python, seconds).
    - **Resubmitted:** venv **52985748** → array **52985751** → summary **52985752**.
    - **Status 2026-11-19:** venv 52985748 COMPLETED; array 52985751 had 6/9 COMPLETED, 3 RUNNING; summary 52985752 pending.
- **2026-11-19: SQS convergence** (user request). New `scripts/analysis/sqs_convergence.py` → `data/mixed_halides_noise_check_mp/analysis/sqs_convergence{,_by_pair}.csv`.
  - N cells needed: σ_seed/√N ≤ ½ MLIP noise and R²(series) ceiling ≥ 0.95, pooled over compositions.
  - Core targets: ω_log 1, rel_centroid_A 5, shape_pc1 5, rel_width_A 7, rel_centroid_B 9. Widths 7, log_msd/log_k_A/low_enrich_A 11–14.
  - Br/I and Cl/I need about 2–4× more than Cl/Br. The p90 composition needs 2–3× more (a conservative bound from 5-seed variances).
  - Only 62/115 compositions gave 5 distinct cells; the finite-cell bias is unmeasured. Details in `descriptor_selection.md` §9.
- **2026-11-19: prospective proposal set, in progress** (user request). New `scripts/analysis/propose_candidates.py`.
  - Pool: uncomputed verified MP perovskites within 0.1 eV/atom of the hull, with new formulas: 1,219 structures, 1,135 formulas.
  - Model: C-tier GP per core target (5; distortion energy left out). Targets: 6 KMeans medoids of the ionic MP rows.
  - Selection: 8 proposals per target plus 16 random controls; output in `data/proposals/mp_pool_v1/`.
  - `--retrospective` runs the same procedure with a held-out chemical cluster. Both runs are going locally; results not in yet.
    - Restarted 2026-11-19 13:36 in local tmux session `perovskite`, window `retro`, so it survives the laptop closing. Log: scratchpad `prop_retro.log`.
- **2026-11-19: SQS ensemble averaging, submitting** (user request: skip Cl/I).
  - Series: all 179 production Cl/Br and Br/I frameworks (`data/mixed_halides_ensemble/series.csv`).
  - `generate_mixed_halides.py --mode noise-check --source mp-clusters` generates 5 seeds per composition into `data/mixed_halides_ensemble/`.
  - Cells identical to a finished run are reused, not rerun: seed 0 vs production, and noise-check cells of the same name (`reuse.csv`, scratchpad `dedupe_ensemble.py`). K|Ca and the 15 cubic-parent Cs|Pb compositions differ from production, so they get all 5 seeds.
  - Runs **without D3** (`MODEL=...+nod3`), like production, into `$SCRATCH/perovskite_phonon/mlip_phonons_mixed_ensemble/MACE-matpes-r2scan-omat-ft/`. About 60 structures per array task, 3 h limit.
  - Runs unattended in local tmux `perovskite`, window `sqs` (scratchpad `ensemble_pipeline.sh`): generate → dedupe → rsync to Sherlock → `sbatch --test-only` → submit once. Status and job ID: scratchpad `ensemble_pipeline.log`.
  - Notebook rerun to scratchpad `descriptor_selection_chem.ipynb`: no errors; scorecard, interpolation and noise CSVs bit-identical; chem-cluster η² changes ≤ 0.05.
  - `vdos_by_chem_cluster.py` now skips unlabelled rows; its `astype(int)` would fail on NaN, already true for the old file. Rerun once `mnt/` was back, on 2,439 polymorphs: η² of vDOS variance is chem clusters 0.86 (W2) / 0.89 (log), X anion 0.85 / 0.87, both 0.89 / 0.93, vDOS KMeans 0.93 / 0.92. Chem vs vDOS clusters: ARI 0.36, NMI 0.53. Old outputs backed up in scratchpad `backup_chem_clusters/`.
- **2026-11-19: mixing energies** (user request): new `scripts/analysis/mixing_energies.py` → `<set>/analysis/mixing_energies.csv`. It computes ΔE_mix vs the end members' MLIP ground states, ideal ΔS_conf, ΔS_vib (exact) and ΔF_vib (quantile quadrature), ΔF_mix(T), and the height above each series' lower hull.
  - **Production:** 689 stable rows. Median ΔE_mix: Cl/Br 5.2, Br/I 6.7, Cl/I 22.7 meV/atom. ΔF_mix(300 K) < 0 for 99% / 85% / 6%.
  - **Noise check:** SQS seed std of ΔE_mix is 0.74 median, 3.6 p90.
  - 19/689 rows have ΔE_mix < −2: the end-member reference is not the ground state (the rattled 40-atom SQS cell finds distortions the 10-atom end-member cell can't). Documented in the docstring and in `descriptor_selection.md` §11.

## 2026-11-17: target-space clustering (redundant compositions)

- **`scripts/analysis/cluster_targets.py`** (new) clusters compositions on the six core targets of `descriptor_selection.md` §6.
  - **Data:** the MP stable polymorphs (2,657) and the mixed halides (993); 3,650 polymorphs and 3,606 formulas in all. These match the notebook's current counts. The `.md`'s figure of 1,984 is stale.
  - **Units:** each target is divided by its gauntlet MLIP noise, as in notebook cell 11. `log_distortion_energy` has no gauntlet value, so its noise is set to std / median SNR of the others (10.3). This is an assumption.
  - **Method:** complete linkage with the Chebyshev metric, cut at tol = 1, 2 and 3 noise units. Every member pair is then within tol on every target.
  - **Chemical spread:** median pairwise distance in standardized C descriptors, divided by the random-pair median.
- **Results** (in `data/target_clusters/`):

  | tol | Formulas with a partner | Redundant clusters | Max formulas per cluster | Clusters with chem spread > 0.5 |
  |---|---|---|---|---|
  | 1 | 18% | 276 | 5 | 1 |
  | 2 | 48% | 660 | 10 | 19 |
  | 3 | 72% | 892 | 17 | 55 |

  - Most redundancy is chemically trivial (median spread 0.14): rare-earth swaps in oxides, and different orderings or supercells of one parent. Oxides have the most: 71% of them have a partner at tol 2.
  - The non-trivial cases are almost all mixed-halide double perovskites, e.g. Cs2AgSb(I2Cl)2 ≈ CsEuBr3 and Rb2NaY(I2Cl)2 ≈ Rb2TlCu(Br2Cl)2.
- **Caveats:**
  - The noise unit is measured on CsPbBr3 only.
  - For mixed halides, the single-SQS disorder noise hasn't been measured yet (noise-check post-processing is pending), so their clusters at tol ≤ 2 aren't reliable.
  - ~~The "other" family is still included.~~ **Fixed the same day:** `X_ANIONS` now keeps only MP polymorphs whose X site is O, S, Se, Te, N, F, Cl, Br or I.
    - Dropped 212 antiperovskite formulas with a metal on the X site. This includes ionic ones such as Ca3BiN and Sr3PbO.
    - Rerun: 3,438 polymorphs (2,445 MP).

      | tol | Formulas with a partner | Max formulas per cluster | Clusters with spread > 0.5 |
      |---|---|---|---|
      | 1 | 19% | 5 | 1 |
      | 2 | 51% | 11 | 28 |
      | 3 | 75% | 16 | 63 |

    - More clusters now clear spread > 0.5 because the random-pair reference got smaller. The antiperovskites had widened it.
    - At tol 2, 11 of the 28 are oxides, e.g. TiCdO3 ≈ La10MgTi7O30. The rest are mixed-halide double perovskites.
  - `log_omega_log` keeps clusters mostly within one anion family. Drop it to look for scale-free redundancy across anions.

---

## 2026-11-16: thiol zwitterions for the X/A-site replacement

- **`get_sh_molecules.ipynb`:**
  - Cell 1: the single GET of all 808,870 `[SH]` CIDs failed (SSLEOFError, because the URL was too long). It now sends batched POSTs.
  - Cell 2: keeps molecules that can be +1/−1 zwitterions. Also adds zwitterions drawn as charged, from a second search (`MatchCharges=true`). Keeps 3–4 bonds between N and S and drops weak bases. Molecules are deduplicated by their neutral parent.
  - Cell 3: aliphatic, stable, single-basic-site "simple" class, giving 1,109 molecules. Picks 40 of them, stratified by cation class × bond count, with cysteamine forced in.
  - Outputs: `pubchem_zwitterion_picks.csv`, `pubchem_zwitterions_aliphatic.parquet`.
- **`scripts/dataset/build_zwitterion_perovskites.py`** (new) builds from the cysteamine prototype `data/organic_halide_replacement_structures/CYS-PbCl-ZW.cif`.
  - Each structure is 6 × PbX2(zwitterion), for X = Cl, Br, I. The lattice is scaled by the CsPbX3 lattice parameter, and the cell is expanded isotropically until the molecules are clash-free.
  - Output: `data/organic_halide_replacement_structures/zwitterion_picks/`, holding 120 CIFs, `manifest.csv` and `mlip_structures.txt`.
  - Cysteamine-Cl reproduces the prototype (heavy-atom match).
- **First build: most picks don't fit the 3D cage.** This is the A-site size limit behind the Goldschmidt tolerance factor.
  - The median expansion was 1.28 for Cl, 1.22 for Br and 1.14 for I. Pb–X gets stretched to as much as 4.0 Å.
  - 9 structures still clashed at the 1.40 cap.
  - Only cysteamine and 2-(methylamino)propane-1-thiol fit at ≤ 1.06 for all three halides.
  - Those 120 CIFs were deleted and replaced by the fit-screened set (below).
- **Builder changes made after that build:**
  - Conformers now come from rotating each rotatable bond to 60°, 180° and 300°. ETKDG alone gave only the folded N–H···S shape, so cysteamine needed a 6% expansion; with the change it needs none.
  - The S→N axis can tilt up to 25° (6 azimuths). 24 spin angles.
  - Placement starts from the best symmetric packing (the same pose on all 6 sites, as in the prototype), then refines site by site with a soft score (0.3 Å margin).
  - New options: `--screen` (writes only `screen.csv`), `--max-expansion`, `--jobs`, and `.parquet` input.
  - Check: cysteamine-Cl builds at 1.00. 3-aminobutane-2-thiol (6 heavy atoms) still needs 1.16, so even C4 branched molecules are too big.
- **Steric-fit screen, done:**
  - Command: `--picks pubchem_zwitterions_aliphatic.parquet --halides Cl --max-expansion 1.10 --screen --jobs 10 --out data/organic_halide_replacement_structures/fit_screen`. Run locally, about 45 min.
  - Output: `fit_screen/screen.csv`.
  - Only 34 of 1,109 fit at ≤ 1.10 with Cl, and only 9 at ≤ 1.04. None have more than 7 heavy atoms, and no quaternary ammonium fits.
- **Notebook cell 4** (`get_sh_molecules.ipynb`) keeps every molecule that fits at ≤ 1.10 with Cl.
  - It drops 2 N,O-acetal ethers and 2 fused bicyclics (strained), leaving 30 molecules.
  - Cation classes: 11 primary, 11 secondary, 5 tertiary, 3 amidine. Includes cysteamine.
  - Output: `pubchem_zwitterion_fit_picks.csv`.
  - `pubchem_zwitterion_picks.csv` (the 40-molecule pick) is now only an intermediate.
- **Final build:** `zwitterion_picks/` holds 90 structures (30 × Cl/Br/I), 84–138 atoms each, all clash-free.
  - Expansion medians: Cl 1.10 (max 1.10), Br 1.04 (max 1.06), I 1.00 (max 1.02).
  - Files: `manifest.csv`, `mlip_structures.txt`.
- **Submitted 2026-11-16 16:08** (the user asked Claude to transfer and submit):
  - Data copied to `$HOME/perovskite_phonon/data/organic_halide_replacement_structures/`: `CYS-PbCl-ZW.cif` and `zwitterion_picks/`.
  - Both jobs use `run_mlip_mp_array.sbatch` with the default model (MACE-matpes-r2scan-omat-ft), `--relax full`.
  - `OUT_ROOT=$SCRATCH/perovskite_phonon/mlip_phonons_zwitterions`.
  - Jobs:
    - **52574151**, `mlip-zw-test`: `--array=0`, `NUM_TASKS=90`, 1 h. Structure 0 only (cysteamine-PbCl2).
    - **52574153**, `mlip-zw`: `--array=0-14`, `NUM_TASKS=15`, 6 h, `--dependency=afterok:52574151`. Resumable, so it skips the structure the test finished.
  - If the test fails, 52574153 stays pending (DependencyNeverSatisfied). Find the cause, then `scancel` it before resubmitting.
  - **2026-11-17: the test failed with OUT_OF_MEMORY** after 3 min 54 s at the 32G limit (MaxRSS 33.5 GB). Slurm cancelled 52574153 on its own.
    - Relax and forces finished: `phonopy_params.yaml` was written with 168 displacements on a 2×2×1 supercell, P1.
    - Reproduced locally from that file. The OOM is phonopy's tetrahedron DOS, `get_integration_weights`, which allocates (n_q, n_bins, n_bands) float64: (2268, 8004, 252) = 34.1 GiB.
    - n_bins is 8004 because the organic N–H/C–H stretches put the frequency range near 4000 cm⁻¹ at 0.5 cm⁻¹ pitch. Inorganic cells top out near 300 cm⁻¹, which is why other sets never hit this.
    - Estimated over all 90 structures: at the default mesh-length of 120, median 31.6 GiB, max 37.9. At 80, max 11.9. At 60, max 5.2. A 1 cm⁻¹ pitch halves each figure.
    - Fix options: `--mem=64G` with unchanged DOS settings, so it stays comparable with the production vDOS; or `EXTRA_ARGS="--mesh-length 60"`. Add `--reuse-fc` so the test structure's forces aren't recomputed.
  - **2026-11-17: resubmitted with option 1**, `--mem=64G` and `EXTRA_ARGS=--reuse-fc`. Everything else is as before.
    - **52692197**, `mlip-zw-test`: `--array=0`, `NUM_TASKS=90`, 1 h.
    - **52692210**, `mlip-zw`: `--array=0-14`, `NUM_TASKS=15`, 6 h, `afterok:52692197`.
    - Logs: `$SCRATCH/perovskite_phonon/logs/mlip-zw-test-52692197_0.*`.
  - **52692197 (test) COMPLETED** in 12 min 40 s. Cysteamine-PbCl2 is stable (soft-mode Pna2_1, −1.1 cm⁻¹).
    - Checked locally: S stays on the bridging X site (Pb–S 2.83–2.89 Å), NH3+ is intact, ΔV +0.3%. Its input was not expanded.
  - **2026-11-18, array task 52692210_0:** 5 of 6 done; marked FAILED because one structure failed. Ran 52 min, MaxRSS 45 GB, so the 64G request was needed.
    - **zw-15137414-PbCl** (NC(=[NH2+])CC[S-]): the full relaxation didn't reach fmax 0.001 in 1000 steps. No output.
    - The other four relaxed and are stable to within about −1.6 cm⁻¹. zw-167773 needed the soft-mode step: P1, 432 atoms, min 0.0 cm⁻¹.
    - **Structure check** (scratchpad `check_zw.py`, `oct.py`): every molecule is intact, with no proton transfer and no S–H. But the framework reconstructs:

      | Structure | ΔV vs input | S still bridging 2 Pb | Notes |
      |---|---|---|---|
      | zw-89561906 | −14% | 6/6 | Octahedra distorted; 6th Pb–X median 3.72 Å |
      | zw-29580 | −3% | 3/6 | |
      | zw-167773 | −9% | 3/6 | |
      | zw-23525521 | −2% | 0/6 | All S terminal: Pb–S 2.67 Å, 2nd Pb 4.29 Å; Pb effectively 4–5-coordinated. No longer a corner-sharing perovskite. |

      For comparison, cysteamine has regular octahedra (all Pb–X ≤ 2.99 Å).
    - Takeaway: in the expanded cells, thiolate prefers a short terminal Pb–S. Run a corner-sharing check (`src/data/perovskite_structure_check.py` or an S-bridging test) on every relaxed output before using its phonons.
  - **52692210_1** was preempted on owners after 8 min (07:07–07:15) and requeued, as expected. It is resumable; zw-6058-PbBr had already finished.
  - **2026-11-18 (orchestrator queue check, sacct only):** tasks 1 and 2 COMPLETED; tasks 3–14 PENDING (Priority). Outputs not inspected.
- **Next:**
  - Check the test's `.out`/`.err` in `$SCRATCH/perovskite_phonon/logs/mlip-zw-test-52574151_0.*`.
  - Expect the Cl cells to contract back. Check that each relaxed structure still has the S on its X site.
  - Caveat: the model is trained on inorganic data plus OMat. Organic and H-bond energetics are weaker, and there is no D3 (consistent with the MP sweep).
- Larger molecules would need a layered (2D) prototype; not started.

---

## 2026-10-22 – 2026-11-03: composition features, halide interpolation, GP vs trees, SQS noise check

Earlier parts of this session are summarized from its compaction notes.

### Done

**Clustering at k=2 and k=3** (`scripts/analysis/cluster_polymorphs.py --n-clusters {2,3}`)
- Output: `data/mlip_stable_polymorphs/clusters_k{2,3}`.
- k=2 has silhouette 0.615 and splits soft (Cl/Br/I plus part of the F) from stiff (oxides).
- k=10 remains the default `polymorph_clusters.csv`.

**Composition features** (new `src/analysis/composition_features.py`, `scripts/analysis/extract_composition_features.py`)
- Oxidation states come from charge-balance guesses, then bond valence, then all oxidation states, with a plausibility check. Radii are Shannon with a small fallback table.
- Each feature is NaN only when that feature itself can't be resolved.
- `x_frac_{F,Cl,Br,I}` gives each halide's share of the X site.
- Outputs:
  - `data/mp_perovskites/composition_features.csv` (3,949 rows). It matches the old `mp_composition_clusters.csv` exactly where both have a row.
  - `data/mixed_halides/analysis/composition_features.csv` (1,160 rows, no NaN).
- Within-family R² for composition-only inputs rose a lot: rel_centroid_B 0.39 → 0.95, s_300K −0.36 → 0.86.

**Halide interpolation section** in `descriptor_selection.ipynb`, using 993 kept mixed compositions in 231 series. The output is `data/mlip_stable_polymorphs/descriptor_halide_interpolation.csv`.
- **Test 1, MP → mixed:** trees trained on MP only get the framework offsets right but not the trend along x (R²(series) is negative).
- **Linear end-member baseline:** strong for the frequency-scale targets (s_300K 0.93), poor for the width and shape targets.
- **Test 2, held-out pair:** adding the other pairs' mixtures helps.
- **Test 3, held-out pure family:** adding mixed data bridges the families.

**GP vs trees** (`gp_vs_tree/`)
- **Model:** ARD-RBF + white-noise GP on the C+G inputs. Kernels are fitted on a 1,000-row subsample of each split's training set. The full run takes about 3.3 h on 12 cores.
- **Files:** scripts `gp_setup.py`, `gp_try.py` and `plot_gp_vs_tree.py`; results `gp_all.csv` and `pred_<target>.csv`; figures `fig_r2_by_test.png`, `fig_r2_scatter.png` and `fig_series.png`.
- **Results** (medians over 23 targets, tree → GP):

  | Test | Tree | GP | GP better on |
  |---|---|---|---|
  | MP within-family R² | 0.87 | 0.86 | 11/23 |
  | Held-out pair, R²(series) | −0.30 | 0.02 | 20/23 |
  | Held-out chloride + mixed | 0.49 | 0.80 | 22/23 |
  | Held-out Br/I + mixed | 0.68 | 0.79 | 17/23 |

  For s_300K and log_omega_log the GP reaches 0.95, matching the linear baseline. It beats the baseline where the mixtures bow (log_k_A/B, rel_centroid_A/B).
- **Width, MSD and shape targets** stay negative for every model.
- **Notebook:** GP section added as cells 31–34. It reads the saved results and does not refit.

**SQS disorder-noise check, set up**
- `scripts/dataset/select_noise_check_series.py` → `data/mixed_halides_noise_check_mp/series.csv`. It picks 23 series, stratified by halide pair and single vs double perovskite. K|Ca is excluded because its KCaCl₃ parent changed after the production set was generated.
- `generate_mixed_halides.py` has a new `--series-csv` option. With `--mode noise-check --source mp-clusters`, it produced 529 SQS cells for 115 compositions, 5 seeds each; symmetry-equivalent cells are pooled. Every nc-sqs0 cell is identical to its production structure.
- The data directory was copied to Sherlock: `$HOME/perovskite_phonon/data/mixed_halides_noise_check_mp/`.
- Submit command (checked with `sbatch --test-only`): `run_mlip_mp_array.sbatch` with `--array=0-11 --time=03:00:00`, `NUM_TASKS=12`, `OUT_ROOT=$SCRATCH/perovskite_phonon/mlip_phonons_mixed_noise_check_mp`.
- New `scripts/analysis/sqs_ensemble_average.py` computes manifest-weighted per-composition mean, std and sem for every descriptor, plus an averaged vDOS quantile function.
- **Notebook:** noise section added as cells 35–38. It computes the seed spread, along-series SNR, the R²(series) noise ceiling, and models re-scored against the ensemble mean. It skips itself until `data/mixed_halides_noise_check_mp/analysis/design_descriptors.csv` exists.
- Tested on the old CsPb noise check; the test CSV was removed afterwards.

**Correction about failed tasks.** The "FAILED" production mixed tasks were not memory failures; peak memory was 7–9 GB of 32 GB. Each task finished nearly all of its structures, but the script exits 1 if any single run fails. There were 7 such structures in all:
- 5 had MLIP relaxations that didn't reach fmax = 0.001 in 1000 steps.
- 2 failed Niggli reduction.

### State as of 2026-11-16 (checked at the start of the next session)

- The noise-check MLIP sweep has run: 528 of 529 runs have a `meta.json` under `mnt/mlip_phonons_mixed_noise_check_mp/`.
- **Post-processing not yet done:** `data/mixed_halides_noise_check_mp/analysis/` doesn't exist.
- `scripts/analysis/sqs_ensemble_average.py` and `scripts/dataset/select_noise_check_series.py` were modified on 2026-11-11 after this session wrote them. Not reviewed here; read them before relying on them.
- Nothing from this session is committed.

### Next

1. Post-process the noise check (the three steps in the `sqs_ensemble_average.py` docstring):
   - select with `--group-by run`;
   - extract descriptors over `mnt/`;
   - average.

   Then re-run the notebook; its noise section turns on by itself. **Done 2026-11-18** (see that entry). The notebook is `descriptor_selection.ipynb`.
2. Depending on the result:
   - If the width and shape targets turn out to be disorder-limited, switch production to ensemble averages for those targets.
   - Otherwise, look at end-member polymorph mismatch.

### Open threads (not started)

- Modelling:
  - a joint multi-output model;
  - hyperparameter tuning;
  - a two-stage model (composition → geometry → phonons);
  - stoichiometry-weighted site averages for MP.
- ~~Regenerate `chem_cluster`.~~ Done 2026-11-19 (`cluster_compositions.py --features-csv`, `select_stable_polymorphs.py --reattach-clusters`).
- ~~Mixing energies.~~ Done 2026-11-19: `scripts/analysis/mixing_energies.py`.
- The failed and still-imaginary mixed structures.
- ~~The DOS memory fix in Sherlock's `run_mlip_phonons.py`.~~ Done: ported as `--mesh-length` / `_dos_mesh` in the 2026-11-18 merge.
- ~~Merge the Sherlock code back into the local tree.~~ Done 2026-11-18.
- ~~Update `descriptor_selection.md`.~~ Done 2026-11-19 (Sections 7–10, current numbers).
- ~~Commit the new work.~~ Done 2026-11-18/19.

---

## Goals and key evidence (keep last; rewrite on every update)

*Rewritten 2026-12-04 (afternoon).*

**Goals.**
- **Inverse design of perovskite phonons:** choose a design target on the phonon side and determine which compositions yield it.
  - The targets are about five learnable descriptors (`descriptor_selection.md` §6): frequency scale, A-site rattling, B–X stretching separation, B-sublattice weight and lattice instability.
  - The candidates are ABX₃ and double perovskites, including mixed halides and the widened chemistry (zwitterions).
- **Redundancy:** find the distinct chemistries that reach the same target (`cluster_targets.py`).
- **Feasibility:** the proposed compositions must actually form. That means dynamically stable and, for mixtures, not phase-separating (`mixing_energies.py`).
- Later: electron–phonon coupling.

**The two pieces of information most likely to settle it:**

1. **Whether the forward model is accurate where the inverse search will query it**, i.e. for compositions outside the training set.
   - Within anion families this is shown (R²w 0.75–0.96).
   - Along mixed-halide series, scored against the 5-cell SQS mean (§9b):
     - single-cell-trained models partly predict each cell's disorder noise;
     - a GP trained on averaged labels and averaged geometry learns the real trend: ω_log 0.95, centroids 0.81–0.84, log_k_A 0.62;
     - widths and shape_pc1 stay weak (0.12–0.27, ceilings around 0.9), and unseen-pair widths still fail.
   - So mixed-halide queries need an ensemble-trained GP with averaged geometry inputs (several SQS relaxations per candidate).
   - **A-site fix applied (2026-12-04 afternoon):** 48 more sweep rows pass the site cuts and the mis-assigned ones are corrected. The notebook scorecard moved little except rel_centroid_A (R²w 0.93 → 0.88). The GP numbers above are pre-fix.
   - **Running (refits on the fixed data):** Sherlock arrays **54741636**, **54741644**, **54741652** (summaries 54741641/46/56); local tmux `perovskite:refits` (`gp_try.py`, then the tree-only configs).
2. **Prospective (inverse) validation:** 48 model proposals plus 17 controls from the MP pool (`data/proposals/mp_pool_v1/`), checked against MLIP phonons. This is the only end-to-end evidence so far; the retrospective check gave 5× enrichment, but about zero for the held-out halide clusters (§12).
   - **Interim (29/65 computed, after the A-site fix, shape axis = log-W2, targets re-read from their medoids):** at ±2/±3/±5, 5/9/15 of 19 proposals hit their target against 0/0/1 of 18 control–target pairs; all hits oxides. rel_centroid_B sets most misses. The forward model holds on the new compositions (predicted vs measured correlation 0.81–0.99, calibrated σ). 7 halides stay dynamically unstable.
   - **Running:** `mlip-proposals` array **54580898** (36 structures to go; tasks 0, 5, 6 requeued after preemption; 7–12 pending).
   - After it: the full evaluation, then DFPT on the best few, to check MLIP fidelity on tilted cells.
