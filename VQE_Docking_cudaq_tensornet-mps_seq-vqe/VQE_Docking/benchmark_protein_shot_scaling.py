#!/usr/bin/env python3
"""Full-protein, fixed-shot GPU scaling. Launch with ../run.sh (no arguments).

One full Hamiltonian/circuit at a time; one logical QPU; backend shot sharding.
Exactly ten fixed-parameter evaluations per case, without an optimizer. The
controller is CPU-only; CUDA-Q is initialized exclusively in child workers.
"""
from __future__ import annotations
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

CORE_APP = Path(__file__).resolve().parent
PROFILE = os.environ.get("VQE_FIXED_SCALING_PROFILE", "seq-vqe")
if PROFILE not in {"seq-vqe", "sieve-vqe", "sieve-adapt-vqe"}:
    raise ValueError("Unknown fixed energy benchmark profile")
APP = CORE_APP.parent.parent / f"VQE_Docking_cudaq_tensornet-mps_{PROFILE}" / "VQE_Docking"
PROJECT = APP.parent
CATALOG = CORE_APP / "protein_scaling_catalog.json"
TARGET = "tensornet-mps-mqpu-shots"
SHOTS = int(os.environ.get("VQE_SEQ_SCALING_SHOTS", "1000000"))
if SHOTS not in (1_000_000, 2_000_000, 4_000_000, 8_000_000):
    raise ValueError("VQE_SEQ_SCALING_SHOTS must be 1000000, 2000000, 4000000, or 8000000")
EVALUATIONS, WARMUPS, REPS = 10, 3, 4
GPU_COUNTS = (1, 2, 4, 8)
SCHEMA = f"{PROFILE}-fixed-protein-energy-v2"
SCHEDULE_SEED = 20260906
DEFAULT_OUTPUT = f"GPU_scaling_{PROFILE.replace('-', '_')}_{SHOTS}shots_10fixed"
import fixed_partition_energy as partition

def now():
    return datetime.now(timezone.utc).isoformat()

def digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)

def read_json(path):
    return json.loads(Path(path).read_text())

def canonicalize(terms):
    combined = {}
    for label, coefficient in terms:
        coefficient = complex(coefficient)
        if not math.isfinite(coefficient.real) or coefficient.imag != 0:
            raise ValueError("Expected a finite real Hamiltonian")
        if set(label) - {"I", "Z"}:
            raise ValueError("The shared-shot benchmark requires I/Z terms")
        combined[label] = combined.get(label, 0.0) + coefficient.real
    return sorted((label, coefficient) for label, coefficient in combined.items()
                  if coefficient != 0.0)

def shot_counts(shots, gpus):
    return [shots // gpus + int(i < shots % gpus) for i in range(gpus)]

def gpu_query(fields):
    response = subprocess.run(["nvidia-smi", "--query-gpu="+",".join(fields),
                               "--format=csv,noheader,nounits"],
                              check=True, text=True, capture_output=True, timeout=15)
    return [dict(zip(fields, [value.strip() for value in row]))
            for row in csv.reader(response.stdout.splitlines()) if row]

def snapshot(pool):
    selected = {row["uuid"] for row in pool}
    return [row for row in gpu_query(
        ["uuid", "utilization.gpu", "memory.used", "temperature.gpu",
         "power.draw", "clocks.sm", "clocks.mem"]) if row["uuid"] in selected]

def backend_trace(log, gpus, shots, term_count):
    if gpus == 1:
        # Native single-GPU fast path returns before printing the shard trace.
        return dict(evidence="one visible GPU and loaded-plugin verification",
                    workers=[{"device": 0, "shots": shots}])
    header = re.search(r"shared diagonal sampling: (\d+) terms, (\d+) total shots, "
                       r"(\d+) physical GPU shot shards", log)
    if not header or tuple(map(int, header.groups())) != (term_count, shots, gpus):
        raise ValueError("Native trace does not confirm the requested shot sharding")
    workers = re.findall(r"worker (\d+): CUDA device (\d+), (\d+) shots, (\d+) shared terms", log)
    observed = sorted({tuple(map(int, values)) for values in workers})
    expected = [(i, i, count, term_count) for i, count in enumerate(shot_counts(shots, gpus))]
    if observed != expected:
        raise ValueError(f"Native GPU/shot allocation mismatch: {observed} != {expected}")
    return dict(evidence="native shared diagonal sampling trace",
                workers=[dict(worker=i, device=device, shots=count, terms=terms)
                         for i, device, count, terms in observed])

def write_tsv(path, rows, fields):
    temporary = path.with_name(path.name+".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def selection():
    proteins = read_json(CATALOG)["proteins"]
    if len(proteins) != 55 or len({p["protein_id"] for p in proteins}) != 55:
        raise ValueError("Expected the complete 55-protein catalog")
    requested = os.environ.get("VQE_SEQ_SCALING_PROTEINS", "").strip()
    if requested:
        ids = requested.split(",")
        known = {p["protein_id"]: p for p in proteins}
        if len(set(ids)) != len(ids) or any(p not in known for p in ids):
            raise ValueError("Unknown or duplicate VQE_SEQ_SCALING_PROTEINS")
        proteins = [known[p] for p in ids]
    raw = os.environ.get("VQE_SEQ_SCALING_GPU_COUNTS", ",".join(map(str, GPU_COUNTS)))
    gpus = [int(x) for x in raw.split(",")]
    if len(set(gpus)) != len(gpus) or not set(gpus) <= set(GPU_COUNTS) or 1 not in gpus:
        raise ValueError("GPU counts must be distinct values from 1, 2, 4, 8, including baseline 1")
    return proteins, sorted(gpus)


def contract(proteins, gpus):
    return dict(schema=SCHEMA, profile=PROFILE, proteins=proteins, gpu_counts=gpus,
                shots=SHOTS, target=TARGET, entanglement="product" if PROFILE == "sieve-adapt-vqe" else "linear",
                reps=1 if PROFILE == "sieve-adapt-vqe" else REPS,
                su2_gates=["ry"] if PROFILE == "sieve-adapt-vqe" else ["ry", "rz"], skip_unentangled_qubits=False,
                timed_evaluations=EVALUATIONS, warmup_evaluations=WARMUPS,
                independent_repeats=1, optimizer=None, partitioning=PROFILE != "seq-vqe",
                evaluation_unit="complete protein energy; sum all partition energies at matching parameters",
                circuit_policy="fixed ADAPT-pool H+Ry circuit; no adaptive selection" if PROFILE == "sieve-adapt-vqe" else "fixed EfficientSU2",
                logical_qpus=1 if PROFILE == "seq-vqe" else "one per physical GPU; block primaries used",
                backend_mode="copy", gate_noise=False,
                measurement_seed=0, parameter_seed=0, scheduling_seed=SCHEDULE_SEED,
                max_bond=(1 if PROFILE == "sieve-adapt-vqe" else
                          16 if PROFILE == "sieve-vqe" else "min(16, 2**(qubits//2))"), abs_cutoff=1e-12,
                relative_cutoff=1e-12,
                primary_metric="sum of synchronous energy-call durations / 10",
                timing_scope="observe through expectation extraction; excludes warmups, "
                             "construction, validation, logging and process startup/shutdown")


def provenance():
    install = Path(os.environ["CUDAQ_LOCAL"]).resolve()
    backend = Path(os.environ["CUDAQ_CUSTOM_BACKEND"]).resolve()
    files = dict(launcher=PROJECT / "run.sh", benchmark=Path(__file__), catalog=CATALOG,
                 partition_benchmark=CORE_APP / "fixed_partition_energy.py",
                 shared_launcher=CORE_APP.parent / "run.sh",
                 shots_plugin=install / "cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so",
                 backend_source=backend / "simulator_mps_dist.cu",
                 mps_source=backend / "sharded_mps.cuh")
    if os.environ.get("VQE_SEQ_SCALING_SWEEP_LAUNCHER"):
        files["shot_sweep_launcher"] = Path(os.environ["VQE_SEQ_SCALING_SWEEP_LAUNCHER"])
    for folder in ("Protein_Folding", "Qiskit_VQE"):
        for pattern in ("*.py", "*.txt", "*.csv"):
            for path in sorted((APP / folder).rglob(pattern)):
                files[str(path.relative_to(APP))] = path
    versions = {}
    for package in ("numpy", "scipy", "qiskit", "cuda-quantum", "cudaq", "matplotlib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return dict(files={k: dict(path=str(p.resolve()), sha256=file_digest(p))
                       for k, p in files.items()}, python=sys.version,
                executable=sys.executable, packages=versions, platform=platform.platform(),
                hostname=platform.node(), cpu_count=os.cpu_count(),
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                threads={k: os.environ.get(k) for k in
                         ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})


def prepare(root, identity):
    """Build full Hamiltonians on CPU; verify against the original protein catalog."""
    path = root / "workloads.json"
    if path.exists():
        saved = read_json(path)
        if saved["identity_sha256"] != digest(identity):
            raise ValueError("Configuration/source changed; use a new VQE_SEQ_SCALING_ROOT")
        if saved["workloads_sha256"] != digest(saved["workloads"]):
            raise ValueError("Cached workloads failed their content hash")
        return saved
    import numpy as np
    from Protein_Folding import Peptide, ProteinFoldingProblem, PenaltyParameters
    from Protein_Folding.interactions.miyazawa_jernigan_interaction import MiyazawaJerniganInteraction
    workloads = {}
    for item in identity["configuration"]["proteins"]:
        started = time.perf_counter()
        seq = item["sequence"]
        ham = ProteinFoldingProblem(Peptide(seq, [""] * len(seq)),
                                   MiyazawaJerniganInteraction(),
                                   PenaltyParameters(10, 10, 10)).qubit_op().simplify()
        catalog_hash = hashlib.sha256()
        for label, coefficient in ham.to_list():
            catalog_hash.update(label.encode("ascii"))
            catalog_hash.update(float(complex(coefficient).real).hex().encode("ascii"))
        terms = canonicalize(ham.to_list())
        n = ham.num_qubits
        if (n != item["qubits"] or len(terms) != item["canonical_terms"]
                or catalog_hash.hexdigest() != item["hamiltonian_sha256"]):
            raise ValueError(f"Full Hamiltonian differs from catalog for {item['protein_id']}")
        params = np.random.default_rng(0).uniform(-np.pi, np.pi, (EVALUATIONS, 10*n)).tolist()
        workload = dict(protein_id=item["protein_id"], sequence=seq, residues=len(seq),
                        num_qubits=n, terms=terms, term_count=len(terms),
                        nonidentity_terms=sum("Z" in label for label, _ in terms),
                        hamiltonian_sha256=digest(terms), parameters=params,
                        parameters_sha256=digest(params), parameter_count=10*n,
                        one_qubit_gates=10*n, two_qubit_gates=REPS*(n-1),
                        max_bond=min(16, 1 << (n//2)), partitioning=False,
                        ground_energy=item["ground_energy"],
                        hamiltonian_preparation_wall_s=time.perf_counter()-started)
        if PROFILE != "seq-vqe":
            workload = partition.prepare_workload(workload, PROFILE, EVALUATIONS, digest)
        workloads[item["protein_id"]] = workload
        print(f"Prepared {item['protein_id']}: {n} qubits, {len(terms)} terms, "
              f"{EVALUATIONS} parameter vectors, full Hamiltonian verified", flush=True)
    saved = dict(identity_sha256=digest(identity), workloads=workloads,
                 workloads_sha256=digest(workloads), created_at=now())
    write_json(path, saved)
    return saved


def gpu_pool_tokens(required):
    raw = os.environ.get("VQE_VISIBLE_GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES") or "0,1,2,3,4,5,6,7"
    tokens = [x.strip() for x in raw.split(",")]
    if (len(tokens) < required or len(set(tokens)) != len(tokens)
            or any(not t or t == "-1" for t in tokens)):
        raise ValueError(f"Need at least {required} distinct visible GPUs; the matrix is never silently reduced")
    # Preserve the same primary GPU for all nested masks, starting at the high end.
    return list(reversed(tokens))[:required]


def hardware_inventory(required):
    rows = gpu_query(["index", "uuid", "name", "pci.bus_id", "memory.total", "driver_version"])
    lookup = {k: row for row in rows for k in (row["index"], row["uuid"])}
    try:
        pool = [lookup[t] for t in gpu_pool_tokens(required)]
    except KeyError as error:
        raise ValueError(f"Requested GPU not found: {error}") from error
    if len({r["uuid"] for r in pool}) != required:
        raise ValueError("GPU aliases resolve to duplicate devices")
    if len({(r["name"], r["memory.total"]) for r in pool}) != 1:
        raise ValueError("Scaling requires GPUs with matching model and memory")
    return pool


def child_environment(uuids, workload):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("CUDAQ_MPS_", "CUDAQ_MQPU_")):
            del env[key]
    env.update(CUDA_VISIBLE_DEVICES=",".join(uuids), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDAQ_MQPU_NGPUS="1", CUDAQ_MPS_NUM_GPUS="1",
               CUDAQ_MPS_HBATCH_NGPUS=str(len(uuids)),
               CUDAQ_MPS_HBATCH_GROUPS=",".join(map(str, range(len(uuids)))),
               CUDAQ_MPS_HBATCH_MODE="copy", CUDAQ_MPS_HBATCH_TRACE="1",
               CUDAQ_MPS_MAX_BOND=str(workload["max_bond"]), CUDAQ_MPS_ABS_CUTOFF="1e-12",
               CUDAQ_MPS_RELATIVE_CUTOFF="1e-12", CUDAQ_MPS_EXPECT_HOST="0",
               VQE_CUDAQ_TARGET=TARGET, VQE_SEQ_SCALING_SHOTS=str(SHOTS),
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    if workload.get("partitioning"):
        env.update(partition.environment(workload, len(uuids)))
    return env


def schedule(proteins, gpus):
    cases = [(p["protein_id"], g) for p in proteins for g in gpus]
    random.Random(SCHEDULE_SEED).shuffle(cases)
    return cases


def make_job(root, saved, experiment, protein, gpus, kind="sample"):
    directory = root / ("references" if kind == "reference" else "cases") / protein
    if kind == "sample":
        directory = directory / f"{gpus}gpu"
    job = dict(schema=SCHEMA, protein_id=protein, gpus=gpus, kind=kind,
               shots=SHOTS if kind == "sample" else -1, measurement_seed=0,
               identity_sha256=experiment["identity_sha256"],
               workloads_path=str(root / "workloads.json"),
               workloads_sha256=saved["workloads_sha256"],
               gpu_uuids=[r["uuid"] for r in experiment["hardware"][:gpus]],
               plugin_sha256=experiment["identity"]["provenance"]["files"]["shots_plugin"]["sha256"],
               worker_result_path=str(directory / "worker_result.json"))
    if kind == "sample":
        job["reference_path"] = str(root / "references" / protein / "result.json")
        job["reference_sha256"] = file_digest(job["reference_path"])
    return directory, job


def run_worker(job_path):
    started = time.perf_counter()
    job = read_json(job_path)
    if job["shots"] != (SHOTS if job["kind"] == "sample" else -1):
        raise ValueError("Worker shot setting differs from the saved job")
    saved = read_json(job["workloads_path"])
    if (digest(saved["workloads"]) != job["workloads_sha256"]
            or saved["identity_sha256"] != job["identity_sha256"]):
        raise ValueError("Worker workload/configuration hash mismatch")
    w = saved["workloads"][job["protein_id"]]
    if w.get("partitioning"):
        return partition.run_worker(job, w, sys.modules[__name__])
    print(f"Worker {job['kind']}: {job['protein_id']}, full {w['num_qubits']}-qubit "
          f"circuit, {job['gpus']} GPUs, {job['shots']} shots", flush=True)
    import cudaq
    from qiskit.quantum_info import SparsePauliOp
    from Qiskit_VQE.cudaq import qiskit_sparsepauliop_to_cudaq_spin
    from Qiskit_VQE.efficientsu2 import efficient_su2_cudaq
    cudaq.set_target(TARGET)
    cudaq.set_random_seed(job["measurement_seed"])
    target = cudaq.get_target()
    name = target.name() if callable(target.name) else target.name
    if name != TARGET or target.num_qpus() != 1:
        raise RuntimeError("Expected the shots backend with exactly one logical QPU")
    if int(cudaq.num_available_gpus()) != job["gpus"]:
        raise RuntimeError("Visible physical GPU count differs from requested count")
    hamiltonian = qiskit_sparsepauliop_to_cudaq_spin(
        SparsePauliOp.from_list([tuple(t) for t in w["terms"]]), reverse_qubit_order=True)
    kernel, order, _ = efficient_su2_cudaq(
        num_qubits=w["num_qubits"], reps=REPS, su2_gates=("ry", "rz"),
        entanglement="linear", skip_unentangled_qubits=False)
    if len(order) != w["parameter_count"]:
        raise RuntimeError("Unexpected circuit parameter count")
    # Retain the actual circuit IR for gate/layout review; outside every timed call.
    Path(job["worker_result_path"]).with_name("circuit.mlir").write_text(str(kernel))

    def evaluate(parameters):
        options = {} if job["kind"] == "reference" else {"shots_count": SHOTS}
        value = float(cudaq.observe(kernel, hamiltonian, *parameters, **options).expectation())
        if not math.isfinite(value):
            raise RuntimeError("Non-finite energy")
        return value

    setup_wall = time.perf_counter()-started
    warmup_started = time.perf_counter()
    warmup_energies = [evaluate(w["parameters"][i]) for i in range(WARMUPS)]
    warmup_wall = time.perf_counter()-warmup_started
    print(f"Warmups complete: {warmup_wall:.9f}s; starting {EVALUATIONS} timed evaluations", flush=True)
    phase_started_at = now()
    starts, elapsed, energies = [], [], []
    phase_start = time.perf_counter()
    for parameters in w["parameters"]:
        call_start = time.perf_counter()
        energy = evaluate(parameters)
        call_end = time.perf_counter()
        starts.append(call_start-phase_start)
        elapsed.append(call_end-call_start)
        energies.append(energy)
    phase_wall = time.perf_counter()-phase_start
    phase_finished_at = now()
    # Printing after the phase keeps log I/O out of both timing metrics.
    for i, (energy, dt) in enumerate(zip(energies, elapsed), 1):
        print(f"EVALUATION {i}/{EVALUATIONS}: energy={energy:.12g} time_s={dt:.9f}", flush=True)
    plugin = Path(os.environ["CUDAQ_LOCAL"]) / "cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so"
    if str(plugin.resolve()) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("Expected shots plugin absent from process mappings")
    result = dict(job_sha256=digest(job), kind=job["kind"], protein_id=job["protein_id"],
                  target=name, logical_qpus=int(target.num_qpus()), physical_gpus=job["gpus"],
                  visible_gpu_uuids=os.environ["CUDA_VISIBLE_DEVICES"].split(","),
                  num_qubits=w["num_qubits"], shots=job["shots"], measurement_seed=0,
                  partitioning=False, optimizer=None, gate_noise=False,
                  parameter_count=len(order), parameters_sha256=w["parameters_sha256"],
                  hamiltonian_sha256=w["hamiltonian_sha256"],
                  actual_evaluations=len(energies), warmup_evaluations=WARMUPS,
                  worker_setup_wall_s=setup_wall, warmup_wall_s=warmup_wall,
                  warmup_energies=warmup_energies, evaluation_phase_wall_s=phase_wall,
                  energy_evaluation_total_s=sum(elapsed),
                  average_energy_evaluation_time_s=statistics.mean(elapsed),
                  phase_seconds_per_evaluation=phase_wall/EVALUATIONS,
                  evaluation_start_offsets_s=starts, evaluation_times_s=elapsed, energies=energies,
                  evaluation_phase_started_at=phase_started_at,
                  evaluation_phase_finished_at=phase_finished_at,
                  cudaq_module=str(Path(cudaq.__file__).resolve()),
                  loaded_plugin=str(plugin.resolve()), loaded_plugin_sha256=file_digest(plugin),
                  backend_environment={k: v for k, v in os.environ.items()
                                       if k.startswith(("CUDAQ_MPS_", "CUDAQ_MQPU_"))}, created_at=now())
    if job["kind"] == "sample":
        if file_digest(job["reference_path"]) != job["reference_sha256"]:
            raise ValueError("Analytic reference changed")
        reference = read_json(job["reference_path"])["energies"]
        errors = [a-b for a, b in zip(energies, reference)]
        result.update(parallel_mode="backend_shot_sharding", shots_per_gpu=shot_counts(SHOTS, job["gpus"]),
                      aggregate_shots=SHOTS, reference_energies=reference, energy_errors=errors,
                      energy_rmse=math.sqrt(statistics.mean(e*e for e in errors)),
                      mean_energy_error=statistics.mean(errors))
    write_json(job["worker_result_path"], result)
    # No MPI calls: this is a single process with backend worker threads.


def validate_worker(r, job, w):
    if w.get("partitioning"):
        return partition.validate_worker(r, job, w, sys.modules[__name__])
    expected = dict(job_sha256=digest(job), kind=job["kind"], protein_id=job["protein_id"],
                    target=TARGET, logical_qpus=1, physical_gpus=job["gpus"],
                    visible_gpu_uuids=job["gpu_uuids"], num_qubits=w["num_qubits"],
                    shots=job["shots"], measurement_seed=0, partitioning=False, optimizer=None,
                    gate_noise=False, parameter_count=w["parameter_count"],
                    parameters_sha256=w["parameters_sha256"], hamiltonian_sha256=w["hamiltonian_sha256"],
                    actual_evaluations=EVALUATIONS, warmup_evaluations=WARMUPS,
                    loaded_plugin_sha256=job["plugin_sha256"])
    for key, value in expected.items():
        if r[key] != value:
            raise ValueError(f"Worker result mismatch: {key}")
    for key in ("energies", "evaluation_times_s", "evaluation_start_offsets_s"):
        if len(r[key]) != EVALUATIONS or not all(math.isfinite(x) for x in r[key]):
            raise ValueError(f"Invalid worker {key}")
    for key in ("worker_setup_wall_s", "warmup_wall_s"):
        if not math.isfinite(r[key]) or r[key] < 0:
            raise ValueError(f"Invalid worker {key}")
    if len(r["warmup_energies"]) != WARMUPS or not all(math.isfinite(x) for x in r["warmup_energies"]):
        raise ValueError("Invalid warmup energies")
    wall, total = r["evaluation_phase_wall_s"], sum(r["evaluation_times_s"])
    if (not math.isfinite(wall) or wall <= 0 or total > wall*(1+1e-9)
            or any(t <= 0 for t in r["evaluation_times_s"])
            or not math.isclose(total, r["energy_evaluation_total_s"], rel_tol=1e-12)
            or not math.isclose(total/EVALUATIONS, r["average_energy_evaluation_time_s"], rel_tol=1e-12)
            or not math.isclose(wall/EVALUATIONS, r["phase_seconds_per_evaluation"], rel_tol=1e-12)):
        raise ValueError("Invalid evaluation time/count normalization")
    for i, (start, duration) in enumerate(zip(r["evaluation_start_offsets_s"], r["evaluation_times_s"])):
        if start < 0 or start+duration > wall*(1+1e-9):
            raise ValueError("Evaluation outside phase")
        if i and start < r["evaluation_start_offsets_s"][i-1]+r["evaluation_times_s"][i-1]-1e-9:
            raise ValueError("Evaluations overlap")
    expected_env = {k: v for k, v in child_environment(job["gpu_uuids"], w).items()
                    if k.startswith(("CUDAQ_MPS_", "CUDAQ_MQPU_"))}
    if r["backend_environment"] != expected_env:
        raise ValueError("Worker backend controls differ from experiment")
    if job["kind"] == "sample":
        if file_digest(job["reference_path"]) != job["reference_sha256"]:
            raise ValueError("Analytic reference file changed")
        if (r["shots_per_gpu"] != shot_counts(SHOTS, job["gpus"])
                or r["aggregate_shots"] != SHOTS or r["parallel_mode"] != "backend_shot_sharding"):
            raise ValueError("Invalid statistical shot budget")
        reference = read_json(job["reference_path"])["energies"]
        if r["reference_energies"] != reference:
            raise ValueError("Recorded reference energies differ from analytic reference")
        errors = [a-b for a, b in zip(r["energies"], reference)]
        if (r["energy_errors"] != errors or not math.isclose(r["energy_rmse"],
                math.sqrt(statistics.mean(e*e for e in errors)), rel_tol=1e-12, abs_tol=1e-15)
                or not math.isclose(r["mean_energy_error"], statistics.mean(errors), rel_tol=1e-12, abs_tol=1e-15)):
            raise ValueError("Inconsistent energy error statistics")


def worker_backend_trace(log, gpus, w, result):
    if w.get("partitioning"):
        return partition.backend_trace(log, gpus, w, result)
    return backend_trace(log, gpus, SHOTS, w["term_count"])

def completed(directory, job, w):
    try:
        r = read_json(directory / "result.json")
        if r["payload_sha256"] != digest({k: v for k, v in r.items() if k != "payload_sha256"}):
            return None
        validate_worker(r, job, w)
        driver = r["driver"]
        if driver["returncode"] != 0 or driver["process_wall_s"] <= r["evaluation_phase_wall_s"]:
            return None
        for name, key in [("run.log", "log_sha256"), ("telemetry.jsonl", "telemetry_sha256"),
                          ("circuit.mlir", "circuit_sha256")]:
            if file_digest(directory / name) != driver[key]:
                return None
        if job["kind"] == "sample":
            evidence = worker_backend_trace((directory / "run.log").read_text(), job["gpus"], w, r)
            if r["backend_evidence"] != evidence:
                return None
        return r
    except (OSError, ValueError, KeyError, TypeError):
        return None


def telemetry(pool, own_pid=None):
    record = dict(at=now(), host_load_average=list(os.getloadavg()))
    try:
        record["gpus"] = snapshot(pool)
        response = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
             "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=15)
        selected = {r["uuid"] for r in pool}
        apps = [dict(zip(("gpu_uuid", "pid", "process_name", "used_gpu_memory"),
                         (s.strip() for s in row))) for row in csv.reader(response.stdout.splitlines()) if row]
        record["compute_processes"] = [r for r in apps if r["gpu_uuid"] in selected]
        record["foreign_compute_processes"] = [r for r in record["compute_processes"]
                                                if r["pid"] != str(own_pid)]
    except (OSError, subprocess.SubprocessError) as error:
        record["telemetry_error"] = str(error)
    return record


def execute_trial(root, directory, job, w, pool):
    retained = completed(directory, job, w)
    if retained is not None:
        print(f"Validated existing result: {directory}", flush=True)
        return retained
    if directory.exists():
        archive = root / "archived" / ("_".join(directory.relative_to(root).parts) + "_" + str(time.time_ns()))
        archive.parent.mkdir(parents=True, exist_ok=True)
        directory.rename(archive)
    directory.mkdir(parents=True)
    write_json(directory / "job.json", job)
    selected = [r for r in pool if r["uuid"] in job["gpu_uuids"]]
    records = [telemetry(selected)]
    if records[0].get("foreign_compute_processes"):
        print("GPU contention observed; continuing and recording it in this case.", flush=True)
    stop = threading.Event()
    failure = None
    started_at, started = now(), time.perf_counter()
    with (directory / "run.log").open("w") as log, (directory / "telemetry.jsonl").open("w") as activity:
        activity.write(json.dumps(records[0])+"\n")
        activity.flush()
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker", str(directory / "job.json")],
            env=child_environment(job["gpu_uuids"], w), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1)

        def copy_output():
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)

        def monitor():
            while not stop.wait(1):
                record = telemetry(selected, process.pid)
                records.append(record)
                activity.write(json.dumps(record)+"\n")
                activity.flush()

        reader = threading.Thread(target=copy_output, daemon=True)
        sampler = threading.Thread(target=monitor, daemon=True)
        reader.start()
        sampler.start()
        try:
            process.wait(timeout=1800)
        except BaseException as error:
            failure = error
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        finally:
            process_wall = time.perf_counter()-started
            finished_at = now()
            stop.set()
            reader.join()
            sampler.join()
            process.stdout.close()
            records.append(telemetry(selected, process.pid))
            activity.write(json.dumps(records[-1])+"\n")
    driver = dict(started_at=started_at, finished_at=finished_at,
                  process_wall_s=process_wall, returncode=process.returncode,
                  gpu_before=records[0], gpu_after=records[-1],
                  foreign_compute_processes_observed=any(r.get("foreign_compute_processes") for r in records),
                  telemetry_errors=sum("telemetry_error" in r for r in records),
                  log_sha256=file_digest(directory / "run.log"),
                  telemetry_sha256=file_digest(directory / "telemetry.jsonl"))
    write_json(directory / "driver.json", driver)
    try:
        if failure is not None:
            raise failure
        if process.returncode:
            raise RuntimeError(f"Worker exited with status {process.returncode}: {directory / 'run.log'}")
        r = read_json(directory / "worker_result.json")
        validate_worker(r, job, w)
        if job["kind"] == "sample":
            r["backend_evidence"] = worker_backend_trace((directory / "run.log").read_text(),
                                                       job["gpus"], w, r)
        driver["circuit_sha256"] = file_digest(directory / "circuit.mlir")
        write_json(directory / "driver.json", driver)
        r["driver"] = driver
        r["payload_sha256"] = digest(r)
        write_json(directory / "result.json", r)
        return r
    except BaseException as error:
        write_json(directory / "FAILED.json", dict(at=now(), error=str(error), type=type(error).__name__))
        raise


def scaling_rows(rows):
    baselines = {r["protein_id"]: r for r in rows if r["gpus"] == 1}
    for r in rows:
        b = baselines.get(r["protein_id"])
        r.update(energy_evaluation_speedup=None, phase_speedup=None, process_speedup=None,
                 strong_efficiency=None, baseline_1gpu_s=None)
        if b:
            r["baseline_1gpu_s"] = b["average_energy_evaluation_time_s"]
            r["energy_evaluation_speedup"] = b["average_energy_evaluation_time_s"] / r["average_energy_evaluation_time_s"]
            r["phase_speedup"] = b["evaluation_phase_wall_s"] / r["evaluation_phase_wall_s"]
            r["process_speedup"] = b["process_wall_s"] / r["process_wall_s"]
            r["strong_efficiency"] = r["energy_evaluation_speedup"] / r["gpus"]
    return rows


def summarize(root, saved, experiment, plots=False):
    if (experiment["identity_sha256"] != digest(experiment["identity"])
            or saved["identity_sha256"] != experiment["identity_sha256"]):
        raise ValueError("Recorded experiment/workload identity mismatch")
    rows, evaluations, statuses, block_evaluations = [], [], [], []
    config = experiment["identity"]["configuration"]
    if config["shots"] != SHOTS:
        raise ValueError("Set VQE_SEQ_SCALING_SHOTS to the recorded shot budget before summarizing")
    for protein in config["proteins"]:
        pid = protein["protein_id"]
        w = saved["workloads"][pid]
        for g in config["gpu_counts"]:
            directory = root / "cases" / pid / f"{g}gpu"
            try:
                _, job = make_job(root, saved, experiment, pid, g)
                result = completed(directory, job, w)
            except (OSError, ValueError, KeyError, TypeError):
                result = None
            statuses.append(dict(protein_id=pid, qubits=w["num_qubits"], gpus=g,
                                 status="complete" if result else (
                                     "failed" if (directory / "FAILED.json").exists() else "pending_or_invalid")))
            if result is None:
                continue
            r = result
            row = dict(protein_id=pid, sequence=w["sequence"], residues=w["residues"],
                       qubits=w["num_qubits"], gpus=g, shots=SHOTS, target=TARGET,
                       entanglement=config["entanglement"], reps=config["reps"], max_bond=w["max_bond"],
                       parameter_count=w["parameter_count"], one_qubit_gates=w["one_qubit_gates"],
                       two_qubit_gates=w["two_qubit_gates"], canonical_terms=w["term_count"],
                       nonidentity_terms=w["nonidentity_terms"], actual_evaluations=EVALUATIONS,
                       independent_repeats=1, warmup_evaluations=WARMUPS,
                       average_energy_evaluation_time_s=r["average_energy_evaluation_time_s"],
                       energy_evaluation_total_s=r["energy_evaluation_total_s"],
                       evaluation_phase_wall_s=r["evaluation_phase_wall_s"],
                       phase_seconds_per_evaluation=r["phase_seconds_per_evaluation"],
                       within_case_median_evaluation_s=statistics.median(r["evaluation_times_s"]),
                       within_case_stddev_evaluation_s=statistics.stdev(r["evaluation_times_s"]),
                       worker_setup_wall_s=r["worker_setup_wall_s"], warmup_wall_s=r["warmup_wall_s"],
                       process_wall_s=r["driver"]["process_wall_s"],
                       process_seconds_per_evaluation=r["driver"]["process_wall_s"]/EVALUATIONS,
                       aggregate_shots_per_protein_energy=SHOTS*len(w.get("blocks", [w])),
                       shots_per_second=SHOTS*len(w.get("blocks", [w]))/r["average_energy_evaluation_time_s"],
                       gpu_seconds=g*r["evaluation_phase_wall_s"],
                       energy_rmse=r["energy_rmse"], mean_energy_error=r["mean_energy_error"],
                       logical_qpus=r["logical_qpus"], shots_per_gpu=json.dumps(r["shots_per_gpu"]),
                       partitioning=w.get("partitioning", False), num_blocks=len(w.get("blocks", [w])),
                       block_energy_evaluation_count=sum(len(x) for x in r.get("block_records", [])) or EVALUATIONS,
                       gpu_uuids=json.dumps(r["visible_gpu_uuids"]),
                       hamiltonian_sha256=w["hamiltonian_sha256"], parameters_sha256=w["parameters_sha256"],
                       foreign_compute_processes_observed=r["driver"]["foreign_compute_processes_observed"],
                       telemetry_errors=r["driver"]["telemetry_errors"],
                       started_at=r["driver"]["started_at"], finished_at=r["driver"]["finished_at"],
                       result_directory=str(directory))
            rows.append(row)
            for i, records in enumerate(r.get("block_records", []), 1):
                for record in records:
                    block_evaluations.append(dict(protein_id=pid, gpus=g, evaluation=i,
                                                  qubits=w["blocks"][record["block"]]["num_qubits"],
                                                  shots=SHOTS, **record))
            for i, (dt, energy, exact) in enumerate(zip(r["evaluation_times_s"], r["energies"], r["reference_energies"]), 1):
                evaluations.append(dict(protein_id=pid, qubits=w["num_qubits"], gpus=g,
                                        shots=SHOTS, evaluation=i, elapsed_s=dt, energy=energy,
                                        analytic_energy=exact, energy_error=energy-exact,
                                        parameter_vector_sha256=digest(w["parameters"][i-1]),
                                        phase_start_offset_s=r["evaluation_start_offsets_s"][i-1]))
    scaling_rows(rows)
    write_tsv(root / "scaling_summary.tsv", rows, list(rows[0]) if rows else
              ["protein_id", "qubits", "gpus", "actual_evaluations", "average_energy_evaluation_time_s"])
    write_tsv(root / "energy_evaluations.tsv", evaluations, list(evaluations[0]) if evaluations else
              ["protein_id", "gpus", "evaluation", "elapsed_s", "energy"])
    write_tsv(root / "case_status.tsv", statuses, ["protein_id", "qubits", "gpus", "status"])
    if config.get("partitioning"):
        write_tsv(root / "block_energy_evaluations.tsv", block_evaluations,
                  list(block_evaluations[0]) if block_evaluations else ["protein_id", "gpus", "evaluation", "block", "elapsed_s"])
    grouped = []
    for q in sorted({r["qubits"] for r in rows}):
        for g in config["gpu_counts"]:
            members = [r for r in rows if r["qubits"] == q and r["gpus"] == g
                       and r["energy_evaluation_speedup"] is not None]
            if members:
                unique = {}
                for r in members:
                    unique.setdefault((r["hamiltonian_sha256"], r["parameters_sha256"]), []).append(r)
                grouped.append(dict(qubits=q, gpus=g, protein_ids=len(members),
                                    unique_workloads=len(unique),
                                    median_speedup=statistics.median(r["energy_evaluation_speedup"] for r in members),
                                    geometric_mean_speedup=statistics.geometric_mean(r["energy_evaluation_speedup"] for r in members),
                                    median_unique_workload_speedup=statistics.median(
                                        statistics.median(r["energy_evaluation_speedup"] for r in rs) for rs in unique.values()),
                                    median_process_speedup=statistics.median(r["process_speedup"] for r in members)))
    write_tsv(root / "qubit_scaling_summary.tsv", grouped, list(grouped[0]) if grouped else
              ["qubits", "gpus", "protein_ids", "median_speedup"])
    write_json(root / "summary.json", dict(configuration=config, rows=rows, status=statuses,
                                           complete_cases=len(rows), expected_cases=len(statuses), updated_at=now()))
    (root / "REPORT.md").write_text(
        f"# Full-protein fixed-shot GPU scaling\n\nComplete cases: {len(rows)}/{len(statuses)}.\n\n"
        f"{SHOTS} shots per block (or per full circuit for SEQ); ten complete protein energies. "
        f"Profile: {config['profile']}; {config['circuit_policy']}. "
        "Partitioned profiles run independent blocks concurrently and share each block's shot budget "
        "within its assigned GPU group. SEQ uses one full circuit with shot sharing.\n\n"
        "Each case has exactly 10 fixed-parameter timed evaluations, three excluded warmups, and "
        "one independent run. Analytic reference workers are separate. No optimizer or early stopping.\n\n"
        "Primary time: sum of the 10 synchronous energy-call durations / 10. The 10-evaluation "
        "phase wall time and complete worker-process time are also recorded. Setup, warmups and "
        "logging are excluded from the primary time. Within-case variation is across different "
        "parameter vectors; it is not a confidence interval across independent repeats.\n\n"
        "Strong speedup: one-GPU time / P-GPU time for the same protein. Efficiency: speedup/P. "
        "Missing or invalid baselines produce empty speedup fields. The qubit tables compare "
        "these speedups across problem sizes; no automatic weak-scaling claim is made. A weak "
        "comparison needs a separately justified workload-to-GPU mapping.\n\n"
        "GPU activity and foreign compute processes are recorded before, during and after each "
        "worker. Occupied GPUs do not block execution. Consult contention flags before drawing "
        "performance conclusions. Monitoring cannot prove exclusive access.\n\n"
        "Energy RMSE compares finite-shot energies with analytic MPS expectations at the same "
        "parameters; these are not optimized or ground-state energies. All timings, including "
        "slowdowns, are retained. Duplicate sequences/Hamiltonians remain identifiable.\n")
    if plots and rows:
        plot_results(root, rows, grouped)
    return len(rows)


def plot_results(root, rows, grouped):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for q in sorted({r["qubits"] for r in grouped}):
        rs = [r for r in grouped if r["qubits"] == q]
        axes[0].plot([r["gpus"] for r in rs], [r["median_speedup"] for r in rs], "o-", label=f"{q}q")
    axes[0].axhline(1, color="black", linestyle="--")
    scope = "total shots; full circuits" if PROFILE == "seq-vqe" else "shots per block"
    axes[0].set(xlabel="GPUs", ylabel="Median same-protein speedup", title=f"{SHOTS:,} {scope}")
    axes[0].legend(fontsize=7, ncol=2)
    for g in sorted({r["gpus"] for r in grouped}):
        if g == 1:
            continue
        rs = [r for r in grouped if r["gpus"] == g]
        axes[1].plot([r["qubits"] for r in rs], [r["median_speedup"] for r in rs], "o-", label=f"{g} GPUs")
    axes[1].set(xlabel="Full-circuit qubits", ylabel="Median same-protein speedup", title="Dependence on problem size")
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=.25)
    for ext in ("png", "pdf"):
        fig.savefig(root / f"scaling_overview.{ext}", dpi=180)
    plt.close(fig)


def main():
    mode = os.environ.get("VQE_SEQ_SCALING_MODE", "run")
    if mode not in {"run", "dry-run", "prepare", "summary"}:
        raise ValueError("VQE_SEQ_SCALING_MODE must be run, dry-run, prepare, or summary")
    root = Path(os.environ.get("VQE_SEQ_SCALING_ROOT", PROJECT / DEFAULT_OUTPUT)).resolve()
    proteins, gpus = selection()
    config = contract(proteins, gpus)
    expected = len(proteins)*len(gpus)
    if mode == "dry-run":
        tokens = gpu_pool_tokens(max(gpus))
        print(json.dumps(dict(configuration=config, cases=expected,
                              timed_evaluations=expected*EVALUATIONS, output=str(root),
                              masks={g: tokens[:g] for g in gpus}), indent=2))
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".controller.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another benchmark controller owns this result directory") from error
        if mode == "summary":
            saved, experiment = read_json(root / "workloads.json"), read_json(root / "experiment.json")
            if saved["workloads_sha256"] != digest(saved["workloads"]):
                raise ValueError("Saved workload hash mismatch")
            count = summarize(root, saved, experiment, plots=True)
            print(f"Summary: {count}/{len(experiment['schedule'])} complete cases", flush=True)
            return
        identity = dict(configuration=config, provenance=provenance())
        saved = prepare(root, identity)
        if mode == "prepare":
            print(f"CPU preparation complete: {len(saved['workloads'])} full-protein Hamiltonians", flush=True)
            return
        pool = hardware_inventory(max(gpus))
        experiment = dict(identity=identity, identity_sha256=digest(identity), hardware=pool,
                          schedule=[list(c) for c in schedule(proteins, gpus)])
        path = root / "experiment.json"
        if path.exists() and read_json(path) != experiment:
            raise ValueError("Experiment/hardware changed; use a new VQE_SEQ_SCALING_ROOT")
        write_json(path, experiment)
        (root / "COMPLETED.json").unlink(missing_ok=True)
        summarize(root, saved, experiment)
        for name, command in [("nvidia_smi_initial.txt", ["nvidia-smi", "-q"]),
                              ("gpu_topology.txt", ["nvidia-smi", "topo", "-m"])]:
            if not (root / name).exists():
                r = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
                (root / name).write_text(r.stdout)
        print(f"Benchmark: {expected} cases, {expected*EVALUATIONS} timed energy evaluations; output: {root}", flush=True)
        try:
            for item in proteins:
                pid = item["protein_id"]
                directory, job = make_job(root, saved, experiment, pid, 1, "reference")
                execute_trial(root, directory, job, saved["workloads"][pid], pool)
            for index, (pid, g) in enumerate(experiment["schedule"], 1):
                print(f"[{index}/{expected}] protein={pid} qubits={saved['workloads'][pid]['num_qubits']} "
                      f"GPUs={g} shots={SHOTS} evaluations={EVALUATIONS}", flush=True)
                directory, job = make_job(root, saved, experiment, pid, g)
                r = execute_trial(root, directory, job, saved["workloads"][pid], pool)
                print(f"METRIC {pid} GPUs={g}: average_energy_evaluation_time_s="
                      f"{r['average_energy_evaluation_time_s']:.9f}; "
                      f"10_evaluation_phase_s={r['evaluation_phase_wall_s']:.9f}", flush=True)
                summarize(root, saved, experiment)
        finally:
            count = summarize(root, saved, experiment, plots=True)
            print(f"Results: {root}; {count}/{expected} complete cases", flush=True)
        if count != expected:
            raise RuntimeError("Benchmark incomplete; rerun ./run.sh to resume")
        write_json(root / "COMPLETED.json", dict(at=now(), cases=count,
                                                timed_evaluations=count*EVALUATIONS,
                                                identity_sha256=experiment["identity_sha256"]))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        run_worker(Path(sys.argv[2]))
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit("Use ../run.sh without arguments")
