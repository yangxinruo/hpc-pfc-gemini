#!/bin/bash
# Laptop side of the Hoffman2 runs (transfers start from the laptop, as Hoffman2 asks). rsync over ssh.
#
#   scripts/hoffman2/sync.sh code   <branch>          bundle <branch> and copy it to ~/hpc_pfc.bundle on Hoffman2
#                                                      (instead of pushing to GitHub; clone or fetch from it there)
#   scripts/hoffman2/sync.sh inputs <run dir> ...     copy source runs (run_meta.json, final_eval.json, history.json,
#                                                      checkpoints/final.pt) to the same place under the remote runs
#   scripts/hoffman2/sync.sh pull   <glob>            copy finished or running runs back, without the kept
#                                                      step<N>.pt checkpoints (add --with-steps to include them)
#
# Set: HOFFMAN2_USER (your Hoffman2 user name); optional HOFFMAN2_HOST (default dtn.hoffman2.idre.ucla.edu, the data
# transfer node; check it serves the cluster you run on), HOFFMAN2_RUNS (default runs/hpc_pfc, relative to the
# remote home), HPC_PFC_RUNS (default ~/Dev/runs/hpc_pfc). Paths are relative to $HPC_PFC_RUNS on both sides.

set -euo pipefail
USER_=${HOFFMAN2_USER:?set HOFFMAN2_USER}
HOST=${HOFFMAN2_HOST:-dtn.hoffman2.idre.ucla.edu}
REMOTE_RUNS=${HOFFMAN2_RUNS:-runs/hpc_pfc}
LOCAL_RUNS=${HPC_PFC_RUNS:-$HOME/Dev/runs/hpc_pfc}
cmd=${1:?code | inputs | pull}
shift

case "$cmd" in
code)
    branch=${1:?branch}
    tmp=$(mktemp -d)/hpc_pfc.bundle
    git bundle create "$tmp" "$branch" main
    rsync -av "$tmp" "$USER_@$HOST:hpc_pfc.bundle"
    echo "on Hoffman2: git clone -b $branch ~/hpc_pfc.bundle ~/hpc_pfc   (first time)"
    echo "         or: git -C ~/hpc_pfc fetch ~/hpc_pfc.bundle $branch && git -C ~/hpc_pfc checkout FETCH_HEAD"
    ;;
inputs)
    for d in "$@"; do
        rel=${d#"$LOCAL_RUNS"/}
        ssh "$USER_@$HOST" "mkdir -p $REMOTE_RUNS/$rel/checkpoints"
        rsync -av "$LOCAL_RUNS/$rel/run_meta.json" "$LOCAL_RUNS/$rel/final_eval.json" "$LOCAL_RUNS/$rel/history.json" \
            "$USER_@$HOST:$REMOTE_RUNS/$rel/"
        rsync -av "$LOCAL_RUNS/$rel/checkpoints/final.pt" "$USER_@$HOST:$REMOTE_RUNS/$rel/checkpoints/"
    done
    ;;
pull)
    pattern=${1:?glob relative to the runs root, e.g. 'lab/*_v11_m2e_train_s*'}
    extra=(--exclude 'checkpoints/step*.pt')
    [[ "${2:-}" == "--with-steps" ]] && extra=()
    rsync -av "${extra[@]}" "$USER_@$HOST:$REMOTE_RUNS/$pattern" "$LOCAL_RUNS/$(dirname "$pattern")/"
    ;;
*)
    echo "unknown command $cmd"; exit 1 ;;
esac
