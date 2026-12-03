# Claude session log

Progress record for Claude Code sessions on this repo (CLAUDE.md points new sessions here).

**Conventions**
- One entry per session, newest first. Each entry has: date range, what was done, where the outputs are, current state, open threads.
- Write facts verified in the session; mark anything not checked as such.
- Keep standing constraints (Sherlock policy, workflow rules) in the section below, not in entries.
- At the end of a session, add an entry or update the current one before stopping.
- The last section is always "## Goals and key evidence (keep last; rewrite on every update)

*Rewritten 2026-12-03.*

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
     - ω_log (0.94–0.95) and the A/B centroids (about 0.6–0.68) hold, also for noise-free tree refits;
     - log_k_A, the widths and shape_pc1 are ≤ 0 for every model tried so far, against ceilings of 0.79–0.93.
   - **Running:** GP refits on averaged labels and geometry, arrays **54580879** (C+G) and **54580885** (C tier), summaries 54580881 and 54580891.
2. **Prospective (inverse) validation:** 48 model proposals plus 17 controls from the MP pool (`data/proposals/mp_pool_v1/`), checked against MLIP phonons. This is the only end-to-end evidence so far; the retrospective check gave 5× enrichment, but about zero for the held-out halide clusters (§12).
   - **Running:** `mlip-proposals` array **54580898** (`+nod3`, output `$SCRATCH/perovskite_phonon/mlip_phonons_proposals`).
   - After it: DFPT on the best few, to check MLIP fidelity on tilted cells.
