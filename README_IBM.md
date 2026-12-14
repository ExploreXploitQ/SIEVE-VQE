# SIEVE on IBM Quantum

Use a project's `run_ibm.sh` to optimize a protein on a QPU. Use the repository's
`run_hardware.py` to evaluate a saved GPU solution once. Both use Qiskit IBM
Runtime SamplerV2 and can run without CUDA-Q. The GPU launchers remain available
as `run.sh`.

## Install and compile offline

Run these commands from the repository root with Python 3.11. Both projects
use the same IBM dependencies.

```bash
fixed=VQE_Docking_cudaq_tensornet-mps_sieve-vqe
adapt=VQE_Docking_cudaq_tensornet-mps_sieve-adapt-vqe
python3.11 -m venv .venv_ibm
export VQE_IBM_PYTHON="$PWD/.venv_ibm/bin/python"
"$VQE_IBM_PYTHON" -m pip install -r "$fixed/requirements-ibm.txt"
"$fixed/run_ibm.sh" --mode fake --dry-run --sequence DGPHGM --protein-id 1e2k
"$adapt/run_ibm.sh" --mode fake --dry-run --sequence DGPHGM --protein-id 1e2k
```

These commands compile on FakeMarrakesh. Remove `--dry-run` and keep
`--mode fake` for local noisy simulation. To check the configuration,
partitioning, measurement order, budgets, and end-to-end execution offline, run

```bash
(cd "$fixed/VQE_Docking" && "$VQE_IBM_PYTHON" validate_ibm_config.py &&
 "$VQE_IBM_PYTHON" validate_ibm_batch.py && "$VQE_IBM_PYTHON" validate_ibm_hardware.py)
(cd "$adapt/VQE_Docking" && "$VQE_IBM_PYTHON" validate_ibm_config.py &&
 "$VQE_IBM_PYTHON" validate_ibm_hardware.py)
```

## Configure a real backend

Create a private config from the template. Keep credentials out of the example file.
Use an existing saved account name under `[ibm]`, or set the token and instance
in the private file. You can also set `IBM_BACKEND`, `IBM_ACCOUNT`,
`IBM_QUANTUM_TOKEN`, and `IBM_QUANTUM_INSTANCE` in the environment.

```bash
export VQE_IBM_CONFIG="$PWD/$fixed/ibm_config.toml"
if [ ! -e "$VQE_IBM_CONFIG" ]; then
  install -m 600 "$fixed/ibm_config.example.toml" "$VQE_IBM_CONFIG"
fi
```

Set `backend` to the name of an accessible device. To save a named account
locally, run `configure_ibm.py` in either project with `--instance YOUR_INSTANCE_CRN`
and `--name YOUR_ALIAS`. The script prompts for the API key. A saved account
takes precedence over a token. To compile against the configured device without
submitting any jobs, use

```bash
"$fixed/run_ibm.sh" --mode hardware --dry-run --sequence DGPHGM --protein-id 1e2k
```

## Optimize on hardware

**The following commands consume QPU time.** The shell launchers default to
hardware mode. COBYLA runs separately for each block. ADAPT also evaluates
operator gradients. The examples bound objective calls per solve and total
job submissions. Hitting the job limit stops the run and preserves job records.

```bash
"$fixed/run_ibm.sh" --mode hardware --sequence DGPHGM --protein-id 1e2k \
  --shots 1000 --max-evals 10 --max-jobs 30
"$adapt/run_ibm.sh" --mode hardware --sequence DGPHGM --protein-id 1e2k \
  --shots 1000 --adapt-steps 1 --max-evals 10 --max-jobs 30
```

The fixed launcher uses linear entanglement. Without `--sequence` it runs
the enabled entries of `ibm_proteins.py` in order. Run `monitor_ibm.sh` in that
project to view progress. The adaptive launcher uses the supplied sequence
and selects operators from the ADAPT pool.

Each launcher builds the full folding Hamiltonian and partitions it into
connected components. It rejects components wider than the backend. The
constant term is counted once. Protein energies require one Z basis per
block. Gradient measurements use twice the energy shots per measurement basis.

The default output is under the project's `VQE_Docking/Result/ibm_runtime/`.
In the pattern directory, `summary.json` gives the sum of the retained block
estimates in `optimization_energy` and a fresh measurement in
`final_readout_energy`. Use `jobs.jsonl` to inspect IBM job IDs and counts
before restarting an interrupted optimization.

## Evaluate saved GPU parameters

Pass the case directory containing `job.json` and `Result/process_data/`.
Repeat `--case` to combine fixed and adaptive cases in one hardware job.
Use an absolute path or a path relative to the repository root.

```bash
case_dir="$fixed/results/1000shots/lbfgs/linear/1e2k"
"$VQE_IBM_PYTHON" run_hardware.py --fake --case "$case_dir"
```

The default action compiles only. Add `--submit` with `--fake` for a local test.
For a **real QPU evaluation**, use

```bash
"$VQE_IBM_PYTHON" run_hardware.py --config "$VQE_IBM_CONFIG" \
  --case "$case_dir" --shots 1000 --submit
```

Replay checks the saved Hamiltonian checksum and parameters, restores the saved
block circuits and ADAPT operators, then combines measured Z moments with the
original Hamiltonian. Each case in `hardware_runs/<timestamp>/run.json`
contains the checkpoint estimate, the measured `hardware_energy`, and raw counts.
Check the `fake` flag before using results. With `--no-wait`, collect the job
later using `run_hardware.py --config "$VQE_IBM_CONFIG" --collect PATH_TO_RUN_JSON`.
Keep the original GPU case unchanged until collection.
