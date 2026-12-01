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
cp "$sacc"       "$run_dir/data/input.sacc"
cp "$likelihood" "$run_dir/likelihood_file.py"
cp "$priors"     "$run_dir/priors_file.ini"
cp "$sampler"    "$run_dir/sampler_file.ini"
cp "$job"        "$run_dir"

# Ask for the SBATCH settings; defaults are the values currently in the job script
default_of() { sed -n "s/^#SBATCH --$1=\([^ #]*\).*/\1/p" "$job" | head -n1; }
ask() {
    local reply
    read -r -p "$1 [$2]: " reply
    echo "${reply:-$2}"
}
job_name=$(ask "job-name" "$(default_of job-name)")
time_limit=$(ask "time" "$(default_of time)")
ntasks=$(ask "ntasks" "$(default_of ntasks)")
mem_per_cpu=$(ask "mem-per-cpu (MB)" "$(default_of mem-per-cpu)")

# Rewrite the #SBATCH directives in the copy placed in the run directory
job_copy="$run_dir/$(basename "$job")"
sed -i \
    -e "s|^#SBATCH --job-name=[^ #]*|#SBATCH --job-name=$job_name|" \
    -e "s|^#SBATCH --time=[^ #]*|#SBATCH --time=$time_limit|" \
    -e "s|^#SBATCH --ntasks=[^ #]*|#SBATCH --ntasks=$ntasks|" \
    -e "s|^#SBATCH --mem-per-cpu=[^ #]*|#SBATCH --mem-per-cpu=$mem_per_cpu|" \
    "$job_copy"

echo "Run directory: $run_dir"
cd "$run_dir"

launch_flag=$(ask "Job ready. Do you want to launch the job now? y/n" "n")

case "$launch_flag" in
    [yY]|[yY][eE][sS])
        echo "Launching job..."
        # Put your next commands here
        ;;
    *)
        echo "Exiting script."
        exit 0
        ;;
esac


job_id=$(sbatch --parsable "$(basename "$job")")
job_date=`date`
echo "Submitted job $job_id" > "$run_dir/job_id.txt" 
echo "Submitted time $job_date" >> "$run_dir/job_id.txt" 
