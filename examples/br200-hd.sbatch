#!/bin/bash
#SBATCH --job-name=hd_inline
#SBATCH --partition=general
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=240G
#SBATCH --time=08:00:00
#SBATCH --output=hd-%j.log
# From the repository root, use --check with bash or submit the ZIP with sbatch.
set -eo pipefail
umask 077
if [[ $1 == --check ]]; then
    check=1
    shift
    nodes=16
    per=48
    memory=240
    if [[ $1 == --layout ]]; then
        if [[ ! $2 =~ ^[1-9][0-9]*$ || ! $3 =~ ^[1-9][0-9]*$ || ! $4 =~ ^[1-9][0-9]*$ ]]; then
            echo 'Use --check --layout NODES RANKS_PER_NODE GIB_PER_NODE followed by the usual inputs.' >&2
            exit 2
        fi
        nodes=$2
        per=$3
        memory=$4
        shift 4
    fi
elif [[ -n ${SLURM_JOB_ID:-} ]]; then
    check=0
    cd "$SLURM_SUBMIT_DIR"
    nodes=${SLURM_JOB_NUM_NODES:?}
    per=${SLURM_NTASKS_PER_NODE:?}
    memory=$(( ${SLURM_MEM_PER_NODE:?} / 1024 ))
else
    echo 'Use bash examples/br200-hd.sbatch --check FILE.zip or sbatch -A ACCOUNT examples/br200-hd.sbatch FILE.zip' >&2
    exit 2
fi
contact=()
if [[ $# == 3 && $2 == --support-background-cm-inv ]]; then
    contact=("$2" "$3")
elif [[ $# != 1 ]]; then
    echo 'Supply one experiment ZIP, optionally followed by --support-background-cm-inv MU.' >&2
    exit 2
fi
[[ -f acquisition.py && -f $1 ]] || { echo 'Run from the Engine checkout with a readable experiment ZIP.' >&2; exit 2; }
module load python
module load cray-mpich-ucx/8.1.32
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
git diff --quiet HEAD -- || { echo 'Tracked files changed. Use a clean checkout.' >&2; exit 1; }
commit=$(git rev-parse HEAD)
echo "Engine commit $commit"
python3 -V
if ((check)); then
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    python3 build.py --verify
else
    mkdir -p runs
    work=$PWD/runs/$SLURM_JOB_ID
    mkdir "$work"
    echo "Saving results under $work"
fi
f=$work/inputs
python3 -m miphys.bundle "$1" "$f"
shopt -s nullglob
recipes=("$f"/recon-??.json)
args=(--nodes "$nodes" --ranks-per-node "$per" --memory-gib "$memory" --strategy onfly
      --scanner "$f/scanner.json" --scene "$f/scene.json" --source "$f/source.json"
      --settings "$f/acquisition.json" --output "$work/acq" "${contact[@]}")
for recipe in "${recipes[@]}"; do args+=(--recon "$recipe"); done
if ((check)); then
    python3 acquisition.py --check "${args[@]}"
    exit
fi
MPI_CC=cc CXX=g++ python3 build.py
srun --mpi=cray_shasta -N"$nodes" -n"$((nodes*per))" -c1 --ntasks-per-node="$per" \
    --distribution=block:block --cpu-bind=cores --kill-on-bad-exit=1 \
    python3 -u acquisition.py --mpi "${args[@]}"
python3 - "$work" "$commit" <<'PY'
import json
from pathlib import Path
import sys
folder = Path(sys.argv[1])
def read(path):
    return json.loads((folder/path).read_bytes())
status = read('acq/ab6/batch-status.json')
doc = read('inputs/experiment.json')
print(json.dumps(status, indent=2))
if (status['stage'] != 'complete' or status['done'] != len(doc['reconstructions']) + 1
        or status['engineCommit'] != sys.argv[2] or status['engineVersion'] != '0.8.2'):
    raise SystemExit('Check completion or build identity')
for i, name in enumerate(doc['reconstructions'], 1):
    s = read(f'acq/recon-{i:02d}/summary.json')
    r = read('inputs/' + name)
    if (not s['complete'] or s['readoutSha'] != status['readoutSha256']
            or s['completedUpdates'] != r['iterations'] * r['subsets']
            or s['empiricalDetectorCorrection'] != r['corrections']['empiricalDetector']):
        raise SystemExit(f'Check readout and reconstruction {i}')
    print(f"PASS {name}, {s['completedUpdates']} updates, same readout, #12 {s['empiricalDetectorCorrection']}")
print('PASS', status['done'], 'stages')
PY
