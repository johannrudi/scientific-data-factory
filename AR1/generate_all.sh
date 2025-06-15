#!/bin/bash

run_and_show() {
  echo "> $@"
  "$@"
  echo ""
}

echo "----------------------------------------"

run_and_show python3 generate_1_parameters.py --n_samples 2000  --n_repeat 1 --fileSubStr="Ntest"
run_and_show python3 generate_1_parameters.py --n_samples 20000 --n_repeat 1 --fileSubStr="Ntrain"

echo "----------------------------------------"

run_and_show python3 generate_2_states.py --n_samples 2000  --n_repeat 1 --n_vars 2 --Nt 2000 --dt 0.2 --fileSubStr="Ntest"
run_and_show python3 generate_2_states.py --n_samples 20000 --n_repeat 1 --n_vars 2 --Nt 2000 --dt 0.2 --fileSubStr="Ntrain"

echo "----------------------------------------"
