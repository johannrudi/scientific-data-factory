#!/bin/bash
# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

# MCMC sampling at every representative point of a subset of a generated data
# set, with several independent runs at the same time.
#
# The script works for any factory: the factory comes from the record of the
# data set, and the base config is the config of that factory, with one
# single-line true_sampled_params whose values are replaced per point.
#
# - read the factory from the data set and sampler.n_processes from the base
#   config, both through mcmc_representative_samples.py
# - prepare the runs with mcmc_representative_samples.py: one config per
#   point, the list of configs, and the index
# - check every point with a dry run, in parallel; if any point is rejected,
#   no sampling starts
# - sample the points, N_CONCURRENT_RUNS = n_cpus / n_processes at a time, where
#   n_processes is sampler.n_processes of the base config; a point whose chain
#   sidecar exists is skipped, so a rerun resumes where the last one stopped
# - every run writes <save-dir>/<factory>/logs/<run>.log, and <run>.status with
#   its exit code when it ends
# - collect the runs into the index and the summary
#   <save-dir>/<factory>/<factory>_mcmc_<run-prefix>_summary.txt
#
# The python environment must be in sync already (uv sync), since every python
# call uses uv run --no-sync. The script can be called from any directory;
# relative paths are relative to the calling directory.
#
# Usage:
#
#   bash examples/mcmc_representative_samples_run.sh \
#       --base-config examples/mcmc_fhn_config.toml \
#       --data-dir generated_data/fhn \
#       --save-dir runs \
#       [--subset test] [--run-prefix rep] [--n-cpus N] [--allow-dirty]

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY_SCRIPT=$REPO_ROOT/examples/mcmc_representative_samples.py

# usage prints the usage block of the header comment of this script.
#
# Usage: usage
usage() {
  sed -n '/^# Usage:$/,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# parse the options
SUBSET=test
RUN_PREFIX=rep
N_CPUS=$(nproc)
ALLOW_DIRTY=false
BASE_CONFIG=
DATA_DIR=
SAVE_DIR=
while (( $# > 0 )); do
  case $1 in
    --base-config) BASE_CONFIG=${2:?"$1 needs a value"}; shift 2 ;;
    --data-dir)    DATA_DIR=${2:?"$1 needs a value"}; shift 2 ;;
    --save-dir)    SAVE_DIR=${2:?"$1 needs a value"}; shift 2 ;;
    --subset)      SUBSET=${2:?"$1 needs a value"}; shift 2 ;;
    --run-prefix)  RUN_PREFIX=${2:?"$1 needs a value"}; shift 2 ;;
    --n-cpus)      N_CPUS=${2:?"$1 needs a value"}; shift 2 ;;
    --allow-dirty) ALLOW_DIRTY=true; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done
if [[ -z $BASE_CONFIG || -z $DATA_DIR || -z $SAVE_DIR ]]; then
  echo "--base-config, --data-dir, and --save-dir are required" >&2
  usage >&2
  exit 2
fi

# py runs the python of the project with the given arguments. It works from
# any directory, since it finds the project from REPO_ROOT.
#
# Usage: py <args>...
py() {
  uv run --no-sync --project "$REPO_ROOT" python "$@"
}

# read the factory of the data set and the processes of one run
FACTORY=$(py "$PY_SCRIPT" --data-dir "$DATA_DIR" --print factory)
N_PROCESSES=$(py "$PY_SCRIPT" --base-config "$BASE_CONFIG" --print n_processes)
RUN_DIR=$SAVE_DIR/$FACTORY
LOG_DIR=$RUN_DIR/logs
CONFIG_LIST=$RUN_DIR/configs/${RUN_PREFIX}_list.txt

# mcmc runs one data-factory mcmc command of FACTORY with the config file and
# SAVE_DIR. It adds --allow-dirty if ALLOW_DIRTY is true, and passes the flags
# on to the command.
#
# Usage: mcmc <config> [flags]
mcmc() {
  local flags=()
  if [[ $ALLOW_DIRTY == true ]]; then
    flags+=(--allow-dirty)
  fi
  uv run --no-sync --project "$REPO_ROOT" data-factory "$FACTORY" mcmc \
    --config "$1" --save-dir "$SAVE_DIR" "${flags[@]}" "${@:2}"
}

# dry_run_one checks the point of the config file with a dry run, which writes
# its output to LOG_DIR/<run>.dryrun.log. It returns 1 if the point is
# rejected.
#
# Usage: dry_run_one <config>
dry_run_one() {
  local name
  name=$(basename "$1" .toml)
  if mcmc "$1" --dry-run > "$LOG_DIR/$name.dryrun.log" 2>&1; then
    echo "dry run $name: ok"
  else
    echo "dry run $name: rejected, see $LOG_DIR/$name.dryrun.log"
    return 1
  fi
}

# sample_one samples the point of the config file, unless the chain sidecar of
# its run exists. It writes the output of the run to LOG_DIR/<run>.log and the
# exit code to LOG_DIR/<run>.status when the run ends. It returns 1 if the run
# fails.
#
# Usage: sample_one <config>
sample_one() {
  local name status=0
  name=$(basename "$1" .toml)
  if [[ -e $RUN_DIR/${FACTORY}_mcmc_${name}_chain.json ]]; then
    echo "skip $name: complete"
    return 0
  fi
  # remove the status of an earlier attempt, so the run shows as interrupted
  # until it ends
  rm -f "$LOG_DIR/$name.status"
  echo "start $name"
  mcmc "$1" > "$LOG_DIR/$name.log" 2>&1 || status=$?
  echo "$status" > "$LOG_DIR/$name.status"
  echo "end $name: exit $status"
  # return 1, not the exit code, since xargs stops on an exit code of 255
  (( status == 0 )) || return 1
}

# export the functions and their variables to the shells that xargs starts
export REPO_ROOT FACTORY SAVE_DIR ALLOW_DIRTY RUN_DIR LOG_DIR
export -f mcmc dry_run_one sample_one

# fit the runs into the cpus, from the processes of one run
N_CONCURRENT_RUNS=$(( N_CPUS / N_PROCESSES ))
if (( N_CONCURRENT_RUNS < 1 )); then
  echo "n_processes = $N_PROCESSES of $BASE_CONFIG exceeds --n-cpus $N_CPUS" >&2
  exit 2
fi
echo "$N_CPUS cpus, $N_PROCESSES processes per run: $N_CONCURRENT_RUNS concurrent runs"

# stop on a dirty git tree before anything runs, unless allowed
if [[ $ALLOW_DIRTY != true ]] \
    && [[ -n $(git -C "$REPO_ROOT" status --porcelain --untracked-files=no) ]]; then
  echo "the git tree of $REPO_ROOT is dirty; commit, or pass --allow-dirty" >&2
  exit 2
fi

# prepare the configs, the list of configs, and the index
py "$PY_SCRIPT" \
  --base-config "$BASE_CONFIG" \
  --data-dir "$DATA_DIR" \
  --save-dir "$SAVE_DIR" \
  --subset "$SUBSET" \
  --run-prefix "$RUN_PREFIX"
mkdir -p "$LOG_DIR"

# check every point with a dry run before any sampling starts
if ! xargs -d '\n' -n 1 -P "$N_CONCURRENT_RUNS" bash -c 'dry_run_one "$1"' _ \
    < "$CONFIG_LIST"; then
  echo "dry run rejected some points: no sampling" >&2
  exit 1
fi

# sample the points, continuing after a failed run
sampling_status=0
xargs -d '\n' -n 1 -P "$N_CONCURRENT_RUNS" bash -c 'sample_one "$1"' _ \
  < "$CONFIG_LIST" || sampling_status=$?

# collect the runs into the index and the summary
py "$PY_SCRIPT" \
  --data-dir "$DATA_DIR" \
  --save-dir "$SAVE_DIR" \
  --run-prefix "$RUN_PREFIX" \
  --collect
if (( sampling_status != 0 )); then
  echo "some runs failed; see the summary and $LOG_DIR" >&2
  exit 1
fi
