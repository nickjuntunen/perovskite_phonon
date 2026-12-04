#!/bin/bash
# Local refits after the 2026-12-04 A-site fix (claude_log.md), run in tmux:
#   1. gp_try.py over the 23 targets of the previous gp_all.csv (descriptor_selection.md §8)
#   2. the four tree-only gp_disorder.py configs (§9b), 9 targets each, then their summaries
# The GP gp_disorder.py runs go on Sherlock (arrays 54741636/44/52).
# Log: gp_vs_tree/run_asite_refits.log; a line "ALL DONE" at the end.
set -uo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "[$(date '+%F %T')] $*"; }

TRY_TARGETS=log_omega_log,log_omega_max,log_k_A,log_k_B,log_k_X,rel_centroid_A,rel_width_A,rel_centroid_B,rel_width_B,rel_centroid_X,rel_width_X,low_enrich_A,low_enrich_X,high_enrich_B,log_msd_A,log_msd_B,log_msd_X,cv_300K,s_300K,shape_pc1,shape_pc2,shape_pc3,shape_pc4

log "gp_try.py start"
uv run python3 gp_vs_tree/gp_try.py gp_vs_tree/gp_setup.py "$TRY_TARGETS" gp_vs_tree/gp_all.csv \
    > gp_vs_tree/run.log 2>&1
log "gp_try.py exit $?"

for cfg in "--labels ensemble" \
           "--labels ensemble --geometry ensemble --variants base dis_delta" \
           "--tier C" \
           "--tier C --labels ensemble"; do
    [[ $cfg == *--variants* ]] || cfg="$cfg --variants base"
    for i in $(seq 0 8); do
        log "gp_disorder.py --no-gp $cfg --task-index $i"
        # shellcheck disable=SC2086
        uv run python3 -u gp_vs_tree/gp_disorder.py --no-gp $cfg --task-index "$i" --jobs 12 || log "  FAILED ($?)"
    done
    # shellcheck disable=SC2086
    uv run python3 gp_vs_tree/gp_disorder.py --no-gp $cfg --summarize || log "  summary FAILED ($?)"
done
log "ALL DONE"
