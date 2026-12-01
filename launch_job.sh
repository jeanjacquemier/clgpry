#!/usr/bin/bash
#SBATCH --job-name=1_gpry
#SBATCH --time=02:00:00
#SBATCH --ntasks=3
#SBATCH --partition=lsst
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1000      # ~80 Go au total ; ajustez selon vos besoins
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -eo pipefail

echo "---> conda activate firecrown_clp"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate firecrown_clp

# un seul thread par processus MPI
export HDF5_DO_MPI_FILE_SYNC=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "---> Allocation : ${SLURM_NTASKS} tâches, nœuds : ${SLURM_JOB_NODELIST}"

PRIOR_PATH="priors_file.ini"
SAMPLER_PATH="sampler_file.ini"
LIKE_PATH="likelihood_file.py"
DATA_SACC_PATH="./data/clusters_sacc_file_cov.sacc"
STDPATH="/sps/lsst/users/jacquem/miniforge3/envs/firecrown_clp/cosmosis-standard-library"

FILES=("$PRIOR_PATH" "$SAMPLER_PATH" "$LIKE_PATH" "$DATA_SACC_PATH")

for f in "${FILES[@]}"; do
    if [[ ! -f "$f" ]]; then
        echo "File does not exist: $f"
        exit 1
    fi
done

if [[! -d "$STDPATH" ]]; then
    echo "Directory does not exist: $DIR"
    exit 1
fi

#srun -n "${SLURM_NTASKS}" bash -c 'echo "$(hostname) : $(lscpu | grep "Model name" | cut -d: -f2 | xargs)"' | sort | uniq -c
mpirun --bind-to none -n ${SLURM_NTASKS}   python -m mpi4py \
    "$(which clgpry-run)"  --priors-path ${PRIOR_PATH} \
     --std-path  ${STDPATH} \
    --likelihood-source ${LIKE_PATH} \
    --data-sacc-path ${DATA_SACC_PATH} \
    --sampler-ini ${SAMPLER_PATH}

