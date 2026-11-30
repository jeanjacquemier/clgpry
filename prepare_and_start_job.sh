#!/usr/bin/bash
# Create a timestamped run directory, copy the input files into it and submit
# launch_job.sh from there.
#
# Usage: prepare_ans_start_job.sh [-l likelihood_file.py] [-p priors_file.ini]
#                                 [-s sampler_file.ini] [-j launch_job.sh]
#                                 [-d sacc_file]
# Any file not given is taken from the current directory (or ./data for the
# input files if it is not found there).
set -euo pipefail

likelihood="likelihood_file.py"
priors="priors_file.ini"
sampler="sampler_file.ini"
job="launch_job.sh"
sacc="clusters_sacc_file_cov.sacc"

usage() { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while getopts "l:p:s:j:d:h" opt; do
    case "$opt" in
        l) likelihood="$OPTARG" ;;
        p) priors="$OPTARG" ;;
        s) sampler="$OPTARG" ;;
        j) job="$OPTARG" ;;
        d) sacc="$OPTARG" ;;
        h) usage 0 ;;
        *) usage 1 ;;
    esac
done

# Resolve a file: as given, else in ./data
resolve() {
    if [[ -f "$1" ]]; then realpath "$1"
    elif [[ -f "data/$1" ]]; then realpath "data/$1"
    else echo "ERROR: file not found: $1" >&2; exit 1
    fi
}

likelihood=$(resolve "$likelihood")
priors=$(resolve "$priors")
sampler=$(resolve "$sampler")
job=$(resolve "$job")
sacc=$(resolve "$sacc")

run_dir="$(pwd)/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run_dir/data"

# launch_job.sh refers to ./data/<file>, so keep that layout in the run dir
cp "$likelihood" "$priors" "$sampler" "$sacc" "$run_dir/data/"
cp "$job" "$run_dir/"

echo "Run directory: $run_dir"
cd "$run_dir"
sbatch "$(basename "$job")"
