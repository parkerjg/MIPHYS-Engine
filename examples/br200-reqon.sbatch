#!/bin/bash
#SBATCH --job-name=hd_reqon
#SBATCH --partition=general
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=240G
#SBATCH --time=08:00:00
#SBATCH --output=reqon-%j.log
# Reconstruct one existing WEBWORLD HD acquisition. Run from the Engine checkout.
set -eo pipefail
umask 077
fail() { echo "$*" >&2; exit 2; }
resolve_source() {
    if [[ $1 =~ ^[0-9]+$ ]]; then
        local rows id state name path extra found=0 selected
        rows=$(sacct -n -P -X -j "$1" -u "$(id -un)" \
            --format=JobIDRaw,State,JobName,WorkDir) ||
            fail 'Slurm accounting unavailable. Use the original absolute acquisition directory.'
        while IFS='|' read -r id state name path extra; do
            [[ $id == "$1" ]] || continue
            [[ $state == COMPLETED ]] || fail "Job $id is $state. Select a completed acquisition."
            [[ $name == miphys_cached_acquisition && -z $extra ]] ||
                fail "Job $id is not a WEBWORLD cached acquisition. Check its original directory."
            selected=$path
            found=$((found+1))
        done <<< "$rows"
        [[ $found == 1 ]] || fail 'Could not uniquely resolve this job. Use its original absolute acquisition directory.'
    else
        local selected=$1
    fi
    [[ $selected == /* && -f "$selected/complete" && -r "$selected/ab6-measurement.json" ]] ||
        fail 'Supply the absolute, completed WEBWORLD acquisition folder containing ab6-measurement.json.'
    printf '%s\n' "$selected"
}
if [[ $# == 2 && $1 == --resolve ]]; then
    resolve_source "$2"
    exit
fi
if [[ $1 == --check ]]; then
    shift
    check=1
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
    fail 'Use bash examples/br200-reqon.sbatch --check INPUT RECIPE or sbatch -A ACCOUNT examples/br200-reqon.sbatch INPUT RECIPE'
fi
[[ $# -ge 2 && $# -le 3 && -f reqon.py && -r $2 ]] ||
    fail 'From the Engine checkout, supply a WEBWORLD job ID or absolute acquisition folder, recipe JSON, and optional strategy.'
acq=$(resolve_source "$1")
echo "Source acquisition $acq"
module load python
module load cray-mpich-ucx/8.1.32
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
git diff --quiet HEAD -- || fail 'Tracked files changed. Use a clean Engine checkout.'
commit=$(git rev-parse HEAD)
echo "Engine commit $commit"
out="$PWD/runs/reqon-${SLURM_JOB_ID:-check}"
args=(--input "$acq" --settings "$2" --output "$out" --strategy "${3:-onfly}"
      --nodes "$nodes" --ranks-per-node "$per" --memory-gib "$memory")
if ((check)); then
    python3 build.py --verify
    python3 reqon.py --check "${args[@]}"
    exit
fi
echo "Saving reconstruction under $out"
MPI_CC=cc CXX=g++ python3 build.py
srun --mpi=cray_shasta -N"$nodes" -n"$((nodes*per))" -c1 --ntasks-per-node="$per" \
    --distribution=block:block --cpu-bind=cores --kill-on-bad-exit=1 \
    python3 -u reqon.py --mpi "${args[@]}"
python3 - "$acq" "$out" "$2" "$commit" <<'PY'
import json
from pathlib import Path
import sys

def read(p):
    return json.loads(p.read_bytes())

source, out, recipe = map(Path, sys.argv[1:4])
seal = read(source/'ab6-measurement.json')
receipt = read(out/'reqon-readout.json')
batch = read(out/'batch-status.json')
result = read(out/'summary.json')
settings = read(recipe)
flags = settings['corrections']
print(json.dumps(receipt, indent=2))
if (batch['stage'] != 'complete' or batch['done'] != 1 or batch['engineVersion'] != '0.8.2'
        or batch['engineCommit'] != sys.argv[4] or receipt['action'] != 'reused'
        or receipt['acquisitionSeconds'] != 0 or receipt['readout'] != seal['readout']
        or not (result['readoutSha'] == receipt['readoutSha256'] == seal['readoutSha256'] == batch['readoutSha256'])
        or not result['complete'] or not (out/'complete').is_file() or not (out/'reconstruction.nii').is_file()
        or result['completedUpdates'] != settings['iterations'] * settings['subsets']
        or result['empiricalDetectorCorrection'] != flags['empiricalDetector']
        or result['attenuationCorrection'] != flags['attenuation']
        or bool((result.get('randoms') or {}).get('applied')) != flags['randoms']):
    raise SystemExit('Check Engine identity, readout reuse or reconstruction settings')
print(f"PASS ReQon reused original measurements, {result['completedUpdates']} updates, #12 {result['empiricalDetectorCorrection']}")
print(out/'reconstruction.nii')
PY
