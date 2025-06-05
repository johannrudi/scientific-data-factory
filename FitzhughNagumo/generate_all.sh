#!/bin/bash

run_and_show() {
  echo "> $@"
  "$@"
  echo ""
}

echo "----------------------------------------"

run_and_show python3 generate_1_parameters.py --n_samples 2000 --fileSubStr="Ntest"
run_and_show python3 generate_1_parameters.py --n_samples 20000 --fileSubStr="Ntrain"

echo "----------------------------------------"

run_and_show python3 generate_2_states.py --n_samples 2000 --fileSubStr="Ntest"
run_and_show python3 generate_2_states.py --n_samples 20000 --fileSubStr="Ntrain"

echo "----------------------------------------"

run_and_show python3 generate_3_state_statistics.py --n_samples 2000 --fileSubStr="Ntest"
run_and_show python3 generate_3_state_statistics.py --n_samples 20000 --fileSubStr="Ntrain"

echo "----------------------------------------"
