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
# From the checkout use INPUT RECIPE [RECIPE ...] [STRATEGY]. For standalone
# acquisitions outside the BR200 run layout also supply --scanner FILE.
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
            [[ $path == /* && -z $extra ]] || fail "Invalid working directory for job $id."
            case $name in
                miphys_cached_acquisition) selected=$path ;;
                hd_inline|hm_inline) selected=$path/runs/$id/acq ;;
                *) fail "Unrecognized acquisition job $id. Supply the original absolute acquisition directory." ;;
            esac
            found=$((found+1))
        done <<< "$rows"
        [[ $found == 1 ]] || fail 'Could not uniquely resolve this job. Use its original absolute acquisition directory.'
    else
        local selected=$1
    fi
    [[ $selected == /* && -f "$selected/complete" && -r "$selected/ab6-measurement.json" ]] ||
        fail 'Supply a completed Engine or WEBWORLD HD acquisition directory containing ab6-measurement.json.'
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
input=
scanner=
recipes=()
strategy=onfly
while (( $# )); do
    case $1 in
        --scanner)
            [[ -z $scanner && -f $2 && -r $2 ]] || fail 'Supply one readable --scanner FILE.'
            scanner=$2
            shift ;;
        onfly|ultrafast|conventional|streaming)
            [[ $# == 1 ]] || fail 'Put the strategy last.'
            strategy=$1 ;;
        -*) fail "Unknown option $1" ;;
        *)
            if [[ -z $input ]]; then
                input=$1
            else
                [[ -f $1 && -r $1 ]] || fail "Cannot read recipe $1"
                recipes+=("$1")
            fi ;;
    esac
    shift
done
[[ -n $input && ${#recipes[@]} -gt 0 && -f reqon.py ]] ||
    fail 'From the Engine checkout, supply a job ID or absolute acquisition folder and one or more recipe files.'
acq=$(resolve_source "$input")
echo "Source acquisition $acq"
# The standalone readout is named "readout". WEBWORLD has its own
# detector-readout-* directory and the Engine loads its sealed scanner.
if [[ -z $scanner && -d "$acq/readout" ]]; then
    scanner="$acq/../inputs/scanner.json"
    [[ -r $scanner ]] || fail 'Supply --scanner FILE for this standalone acquisition.'
fi
module load python
module load cray-mpich-ucx/8.1.32
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
git diff --quiet HEAD -- || fail 'Tracked files changed. Use a clean Engine checkout.'
commit=$(git rev-parse HEAD)
echo "Engine commit $commit"
out="$PWD/runs/reqon-${SLURM_JOB_ID:-check}"
args=(--input "$acq" --output "$out" --strategy "$strategy"
      --nodes "$nodes" --ranks-per-node "$per" --memory-gib "$memory")
if [[ -n $scanner ]]; then args+=(--scanner "$scanner"); fi
for recipe in "${recipes[@]}"; do args+=(--settings "$recipe"); done
if ((check)); then
    python3 build.py --verify
    python3 reqon.py --check "${args[@]}"
    exit
fi
echo "Saving ${#recipes[@]} reconstruction(s) under $out"
MPI_CC=cc CXX=g++ python3 build.py
srun --mpi=cray_shasta -N"$nodes" -n"$((nodes*per))" -c1 --ntasks-per-node="$per" \
    --distribution=block:block --cpu-bind=cores --kill-on-bad-exit=1 \
    python3 -u reqon.py --mpi "${args[@]}"
python3 examples/br200_results.py reqon "$commit" "$out" "$acq" "${recipes[@]}"
