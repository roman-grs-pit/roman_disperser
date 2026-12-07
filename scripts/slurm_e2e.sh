#!/usr/bin/env bash
# End-to-end Roman slitless simulation on a Slurm cluster (see docs/e2e_pipeline.md).
#
#   catalog (metadata.parquet + seds.zarr; make_catalog.py builds one from a
#   source table + spectra)
#     -> stage 1, GPU: build_dispersed_image.py -> per-SCA MODEL (e/s) + ISIM FITS
#     -> stage 2, CPU: wrap_with_romanisim.py (romanisim, MODEL injected as a source:
#        sky, QE/flat, Poisson, dark, IPC (romanisim >= 0.16.0), CRs, non-linearity,
#        read noise, ramp fit)
#        -> per-SCA L1 or L2 ASDF
#
# Usage:
#   scripts/slurm_e2e.sh CONFIG.yaml POINTINGS.ecsv [L2_OUT_DIR]
#
# Environment:
#   DISP_ACTIVATE      shell to enter the JAX env (required), e.g.
#                      "module load miniconda; conda activate roman_disperser"
#   WRAP_ACTIVATE      shell to enter the romanisim env (required), e.g. "conda activate romanisim"
#   ROMAN_DISPERSER_DATA  data dir from hydrate (exported to both stages; needed unless
#                      the repo's data/ is hydrated)
#   SLURM_ACCOUNT      account (optional; passed as --account when set)
#   GPU_PARTITION, CPU_PARTITION  partitions (optional; Slurm's default when unset)
#   GPU_GRES           GPU request, --gpus (1); an L40S is the fastest we measured
#   DISP_CPUS, DISP_MEM  CPUs and memory of the stage-1 job (8, 64G)
#   ROMANISIM_SRC      romanisim checkout to put first on PYTHONPATH (optional; unset = the
#                      env's romanisim)
#   WRAP_LEVEL         1 or 2                           (2)
#   WRAP_WORKERS       CPU jobs for stage 2 (array)     (6)
#   WRAP_CPUS          CPUs per stage-2 job             (8)
#   WRAP_THREADS       concurrent SCAs per job (8); the job asks for 12 GB RAM per
#                      concurrent SCA (peak ~9 GB). Stock romanisim runs one SCA on one
#                      core (~260-300 s per SCA), so the default runs one SCA per CPU.
#                      A romanisim build that threads the apportioning and ramp fit reads
#                      ROMANISIM_NTHREADS (set to WRAP_CPUS/WRAP_THREADS); with one, fewer
#                      SCAs with more threads each are faster (docs/e2e_pipeline.md).
#                      Each worker gets ceil(n_SCA / WRAP_WORKERS) SCAs, which caps the
#                      concurrency too.
#   CRDS_MODE          local when CRDS_PATH is set (complete cache; saves 10-50 s/SCA)
set -euo pipefail
CFG=$(readlink -f "$1"); PTS=$(readlink -f "$2")
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(python3 -c "import yaml,sys;print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$CFG" 2>/dev/null \
      || grep -E '^output_dir:' "$CFG" | awk '{print $2}')
L2=${3:-${OUT%/}_l${WRAP_LEVEL:-2}}
DISP=${DISP_ACTIVATE:?set DISP_ACTIVATE to the shell that enters the JAX env}
WRAP=${WRAP_ACTIVATE:?set WRAP_ACTIVATE to the shell that enters the romanisim env}
ACCOPT=${SLURM_ACCOUNT:+--account=$SLURM_ACCOUNT}
GPART=${GPU_PARTITION:+--partition=$GPU_PARTITION}
CPART=${CPU_PARTITION:+--partition=$CPU_PARTITION}
RSRC=${ROMANISIM_SRC:-}
PYLINE=""; [ -n "$RSRC" ] && PYLINE="export PYTHONPATH=$RSRC\${PYTHONPATH:+:\$PYTHONPATH}"
NW=${WRAP_WORKERS:-6}; NT=${WRAP_THREADS:-8}; NC=${WRAP_CPUS:-8}; LEVEL=${WRAP_LEVEL:-2}
RT=$(( NC / NT > 0 ? NC / NT : 1 ))
CMODE=${CRDS_MODE:-${CRDS_PATH:+local}}
mkdir -p "$OUT" "$L2"

J1=$(sbatch --parsable $ACCOPT $GPART --gpus=${GPU_GRES:-1} --nodes=1 \
  --cpus-per-task=${DISP_CPUS:-8} --mem=${DISP_MEM:-64G} --time=12:00:00 --job-name=e2e-disperse \
  --output="$OUT/e2e-disperse-%j.log" <<EOS
#!/usr/bin/env bash
set -eo pipefail
$DISP
export PYTHONPATH=$(dirname "$HERE")/src\${PYTHONPATH:+:\$PYTHONPATH}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
nvidia-smi --query-gpu=name --format=csv,noheader
python "$HERE/build_dispersed_image.py" --config "$CFG" --pointings "$PTS"
EOS
)
J2=$(sbatch --parsable $ACCOPT $CPART --dependency=afterok:$J1 \
  --array=0-$((NW - 1)) --cpus-per-task=$NC --mem=$((NT * 12))G --time=12:00:00 \
  --job-name=e2e-wrap --output="$L2/e2e-wrap-%A_%a.log" <<EOS
#!/usr/bin/env bash
set -eo pipefail
$WRAP
$PYLINE
export ROMANISIM_NTHREADS=$RT
${CMODE:+export CRDS_MODE=$CMODE}
python -c "import romanisim; print('romanisim', romanisim.__version__, romanisim.__file__)"
python "$HERE/wrap_with_romanisim.py" --input-dir "$OUT" --output-dir "$L2" --level $LEVEL \
  --num-threads $NT --worker-index \$SLURM_ARRAY_TASK_ID --num-workers $NW
EOS
)
echo "stage 1 (disperse, GPU): job $J1 -> $OUT"
echo "stage 2 (romanisim L$LEVEL, CPU array x$NW): job $J2 -> $L2"
