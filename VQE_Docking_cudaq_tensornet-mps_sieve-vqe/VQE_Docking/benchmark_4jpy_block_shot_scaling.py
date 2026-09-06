#!/usr/bin/env python3
"""Fixed-work single-block shot scaling; use the no-argument shell launcher.

The controller imports no CUDA-Q modules. Every trial runs in a fresh process,
with one logical QPU spanning its assigned physical GPUs. There is no optimizer:
each trial evaluates the same 10 parameter vectors, without early stopping.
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
import time
from datetime import datetime, timezone

APP = Path(__file__).resolve().parent
PROJECT = APP.parent
TARGET = "tensornet-mps-mqpu-shots"
SEQUENCE = "DYLEAYGKGGVKAK"
SIZES = [25, 36, 36]
GPU_COUNTS = (1, 2, 4, 8)
SHOT_COUNTS = (1_000_000, 2_000_000, 4_000_000, 8_000_000)
WEAK_BASE_SHOTS = 1_000_000
EVALUATIONS, WARMUPS, REPEATS = 10, 3, 1
CONFIGURATION_COUNT = len(SIZES) * len(SHOT_COUNTS) * len(GPU_COUNTS)
TRIAL_COUNT = CONFIGURATION_COUNT * REPEATS
SCHEMA = "4jpy-block-shot-matrix-v2"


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


def contract():
    return dict(schema=SCHEMA, protein="4jpy", sequence=SEQUENCE, block_sizes=SIZES,
                gpu_counts=list(GPU_COUNTS), shot_counts=list(SHOT_COUNTS),
                weak_scaling_base_shots=WEAK_BASE_SHOTS,
                target=TARGET, ansatz="EfficientSU2", entanglement="linear",
                reps=4, su2_gates=["ry", "rz"], max_bond=16,
                abs_cutoff=1e-12, relative_cutoff=1e-12,
                parameter_seeds=[0, 1, 2], measurement_seeds=list(range(REPEATS)),
                timed_evaluations=EVALUATIONS, warmups=WARMUPS, repeats=REPEATS,
                backend_mode="copy", optimizer=None, gate_noise=False,
                scheduling_seed=20260904,
                metric=f"completed evaluation-phase wall seconds / {EVALUATIONS}",
                timing_scope="full observe and expectation extraction; excludes "
                             "Hamiltonian construction, warmup, validation and file I/O")


def provenance():
    install = Path(os.environ["CUDAQ_LOCAL"]).resolve()
    backend = Path(os.environ["CUDAQ_CUSTOM_BACKEND"]).resolve()
    files = {
        "launcher": PROJECT / "run_4jpy_block_shot_scaling.sh",
        "benchmark": Path(__file__),
        "shots_plugin": install / "cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so",
        "backend_source": backend / "simulator_mps_dist.cu",
        "mps_source": backend / "sharded_mps.cuh",
        "hamiltonian_builder": APP / "ground_truth_energy.py",
        "ansatz": APP / "Qiskit_VQE/efficientsu2.py",
        "spin_conversion": APP / "Qiskit_VQE/cudaq.py",
    }
    for pattern in ("*.py", "*.txt", "*.csv"):
        for path in sorted((APP / "Protein_Folding").rglob(pattern)):
            files[str(path.relative_to(APP))] = path
    versions = {}
    for package in ("numpy", "scipy", "qiskit", "cuda-quantum", "cudaq", "matplotlib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return dict(files={key: {"path": str(path.resolve()), "sha256": file_digest(path)}
                       for key, path in files.items()},
                python=sys.version, executable=sys.executable, packages=versions,
                platform=platform.platform(), hostname=platform.node(),
                cudaq_install=str(install),
                host_threads={key: os.environ.get(key) for key in
                              ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})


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


def exact_blocks(num_qubits, terms):
    """Find maximal independent components without size caps or graph cuts."""
    parent = list(range(num_qubits))

    def find(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    for label, _ in terms:
        if len(label) != num_qubits:
            raise ValueError("Incorrect Pauli label width")
        support = [num_qubits-1-i for i, symbol in enumerate(label) if symbol != "I"]
        for q in support[1:]:
            parent[find(q)] = find(support[0])
    components = {}
    for q in range(num_qubits):
        components.setdefault(find(q), []).append(q)
    groups = sorted(components.values(), key=lambda group: group[0])
    owner = {q: i for i, group in enumerate(groups) for q in group}
    local_terms, reconstructed = [[] for _ in groups], []
    for label, coefficient in terms:
        support = [num_qubits-1-i for i, symbol in enumerate(label) if symbol != "I"]
        owners = {owner[q] for q in support}
        if len(owners) > 1:
            raise ValueError("A term crosses components")
        index = next(iter(owners)) if owners else 0
        group = groups[index]
        local = "".join(label[num_qubits-1-q] for q in reversed(group))
        local_terms[index].append([local, coefficient])
        restored = ["I"] * num_qubits
        for position, q in enumerate(group):
            restored[num_qubits-1-q] = local[len(group)-1-position]
        reconstructed.append(("".join(restored), coefficient))
    if canonicalize(reconstructed) != terms:
        raise ValueError("Blocks do not reconstruct the original Hamiltonian")
    return groups, local_terms


def prepare(root, identity):
    """CPU-only construction, cached with scientific inputs and parameters."""
    path = root / "workload.json"
    if path.exists():
        saved = read_json(path)
        if saved["identity"] != identity:
            raise ValueError("Source/configuration changed. Choose a new VQE_BLOCK_SCALING_ROOT.")
        if saved["workload_sha256"] != digest(saved["workload"]):
            raise ValueError("Cached workload failed its content hash")
        return saved
    import numpy as np
    from ground_truth_energy import build_hamiltonian
    started = time.perf_counter()
    hamiltonian = build_hamiltonian(SEQUENCE)
    terms = canonicalize(hamiltonian.to_list())
    groups, local_terms = exact_blocks(hamiltonian.num_qubits, terms)
    if [len(group) for group in groups] != SIZES:
        raise ValueError(f"Unexpected 4jpy components: {[len(g) for g in groups]}")
    blocks = []
    for index, (group, local) in enumerate(zip(groups, local_terms)):
        parameters = np.random.default_rng(index).uniform(
            -np.pi, np.pi, (EVALUATIONS, 10 * len(group))).tolist()
        blocks.append(dict(index=index, qubits=group, num_qubits=len(group),
                           terms=local, term_count=len(local),
                           hamiltonian_sha256=digest(local),
                           parameter_count=10*len(group), parameters=parameters,
                           parameters_sha256=digest(parameters)))
    workload = dict(protein="4jpy", sequence=SEQUENCE, num_qubits=hamiltonian.num_qubits,
                    canonical_terms=len(terms), hamiltonian_sha256=digest(terms),
                    crossing_terms=0, reconstruction_verified=True,
                    identity_assignment="block 0 only", blocks=blocks)
    saved = dict(identity=identity, created_at=now(), workload=workload,
                 workload_sha256=digest(workload),
                 preparation_wall_s=time.perf_counter()-started)
    write_json(path, saved)
    return saved


def shot_counts(shots, gpus):
    return [shots // gpus + int(i < shots % gpus) for i in range(gpus)]


def trials():
    cases = [(b, s, p) for b in range(3) for s in SHOT_COUNTS for p in GPU_COUNTS]
    for repeat in range(REPEATS):
        order = list(cases)
        random.Random(20260904+repeat).shuffle(order)
        for block, shots, gpus in order:
            yield block, shots, gpus, repeat


def case_path(root, block, shots, gpus, repeat):
    return root / f"block_{block}_{SIZES[block]}q" / f"{shots}shots" / f"{gpus}gpu" / f"repeat_{repeat}"


def gpu_query(fields):
    response = subprocess.run(["nvidia-smi", "--query-gpu="+",".join(fields),
                               "--format=csv,noheader,nounits"],
                              check=True, text=True, capture_output=True)
    return [dict(zip(fields, [value.strip() for value in row]))
            for row in csv.reader(response.stdout.splitlines()) if row]


def gpu_pool_tokens():
    raw = os.environ.get("VQE_VISIBLE_GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES") or "0,1,2,3,4,5,6,7"
    tokens = [value.strip() for value in raw.split(",")]
    if len(tokens) != 8 or len(set(tokens)) != 8 or any(not value for value in tokens):
        raise ValueError("This matrix requires exactly 8 distinct GPUs in VQE_VISIBLE_GPUS")
    # Nested masks, keeping the same primary physical GPU throughout.
    return list(reversed(tokens))


def hardware_inventory():
    rows = gpu_query(["index", "uuid", "name", "pci.bus_id", "memory.total", "driver_version"])
    by_token = {key: row for row in rows for key in (row["index"], row["uuid"])}
    try:
        selected = [by_token[token] for token in gpu_pool_tokens()]
    except KeyError as error:
        raise ValueError(f"Requested GPU not found: {error}") from error
    if len({row["uuid"] for row in selected}) != 8:
        raise ValueError("GPU aliases resolve to duplicate physical devices")
    if len({(row["name"], row["memory.total"]) for row in selected}) != 1:
        raise ValueError("This comparison requires eight GPUs of the same model/memory")
    return selected


def require_idle(pool):
    selected = {row["uuid"] for row in pool}
    # Utilization is a rolling sample and may briefly reflect our previous
    # child after it exits. Let that sample clear, never an active compute PID.
    for attempt in range(6):
        response = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            check=True, text=True, capture_output=True)
        busy = [row for row in csv.reader(response.stdout.splitlines())
                if row and row[0].strip() in selected]
        if busy:
            break
        active = [row for row in gpu_query(["uuid", "utilization.gpu", "memory.used"])
                  if row["uuid"] in selected
                  and (int(row["utilization.gpu"]) > 0 or int(row["memory.used"]) > 256)]
        if not active:
            return
        if attempt < 5:
            time.sleep(1)
    raise RuntimeError("Selected GPUs are busy. No benchmark was launched; rerun when idle.")


def snapshot(pool):
    selected = {row["uuid"] for row in pool}
    return [row for row in gpu_query(
        ["uuid", "utilization.gpu", "memory.used", "temperature.gpu",
         "power.draw", "clocks.sm", "clocks.mem"]) if row["uuid"] in selected]


def child_environment(uuids):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("CUDAQ_MPS_", "CUDAQ_MQPU_")):
            del env[key]
    env.update(CUDA_VISIBLE_DEVICES=",".join(uuids), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDAQ_MQPU_NGPUS="1", CUDAQ_MPS_NUM_GPUS="1",
               CUDAQ_MPS_HBATCH_NGPUS=str(len(uuids)),
               CUDAQ_MPS_HBATCH_GROUPS=",".join(map(str, range(len(uuids)))),
               CUDAQ_MPS_HBATCH_MODE="copy", CUDAQ_MPS_HBATCH_TRACE="1",
               CUDAQ_MPS_MAX_BOND="16", CUDAQ_MPS_ABS_CUTOFF="1e-12",
               CUDAQ_MPS_RELATIVE_CUTOFF="1e-12", CUDAQ_MPS_EXPECT_HOST="0",
               VQE_CUDAQ_TARGET=TARGET)
    return env


def run_worker(job_path):
    """The only code that initializes CUDA-Q; always in a fresh subprocess."""
    job = read_json(job_path)
    saved = read_json(job["workload_path"])
    if digest(saved["workload"]) != job["workload_sha256"]:
        raise ValueError("Worker workload hash mismatch")
    block = saved["workload"]["blocks"][job["block"]]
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
        raise RuntimeError("Visible GPU count differs from the requested group")
    hamiltonian = qiskit_sparsepauliop_to_cudaq_spin(
        SparsePauliOp.from_list([tuple(term) for term in block["terms"]]),
        reverse_qubit_order=True)
    kernel, order, _ = efficient_su2_cudaq(
        num_qubits=block["num_qubits"], reps=4, su2_gates=("ry", "rz"),
        entanglement="linear", skip_unentangled_qubits=False)
    if len(order) != block["parameter_count"]:
        raise RuntimeError("Unexpected circuit parameter count")

    def evaluate(parameters):
        options = {} if job["kind"] == "reference" else {"shots_count": job["shots"]}
        value = float(cudaq.observe(kernel, hamiltonian, *parameters, **options).expectation())
        if not math.isfinite(value):
            raise RuntimeError("Non-finite energy")
        return value

    started = time.perf_counter()
    for index in range(WARMUPS):
        evaluate(block["parameters"][index])
    warmup_wall = time.perf_counter()-started
    elapsed, energies = [], []
    started = time.perf_counter()
    for parameters in block["parameters"]:
        evaluation_start = time.perf_counter()
        energy = evaluate(parameters)
        elapsed.append(time.perf_counter()-evaluation_start)
        energies.append(energy)
    phase_wall = time.perf_counter()-started
    plugin = Path(os.environ["CUDAQ_LOCAL"]) / "cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so"
    if str(plugin.resolve()) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("Expected shots plugin was not found in process mappings")
    result = dict(job_sha256=digest(job), kind=job["kind"], target=name,
                  logical_qpus=int(target.num_qpus()), physical_gpus=job["gpus"],
                  visible_gpu_uuids=os.environ["CUDA_VISIBLE_DEVICES"].split(","),
                  backend_group=os.environ["CUDAQ_MPS_HBATCH_GROUPS"],
                  block=job["block"], shots=job["shots"], repeat=job["repeat"],
                  measurement_seed=job["measurement_seed"], gate_noise=False,
                  parameter_count=len(order), parameters_sha256=block["parameters_sha256"],
                  hamiltonian_sha256=block["hamiltonian_sha256"],
                  actual_evaluations=len(energies), warmup_evaluations=WARMUPS,
                  warmup_wall_s=warmup_wall, evaluation_phase_wall_s=phase_wall,
                  seconds_per_energy_evaluation=phase_wall/len(energies),
                  evaluation_times_s=elapsed, energies=energies,
                  cudaq_module=str(Path(cudaq.__file__).resolve()),
                  loaded_plugin=str(plugin.resolve()), loaded_plugin_sha256=file_digest(plugin),
                  backend_environment={key: value for key, value in os.environ.items()
                                       if key.startswith(("CUDAQ_MPS_", "CUDAQ_MQPU_"))},
                  created_at=now())
    if job["kind"] == "sample":
        if file_digest(job["reference_path"]) != job["reference_sha256"]:
            raise ValueError("Analytic reference changed")
        reference = read_json(job["reference_path"])["energies"]
        errors = [actual-exact for actual, exact in zip(energies, reference)]
        counts = shot_counts(job["shots"], job["gpus"])
        result.update(parallel_mode="backend_shot_sharding", shots_per_gpu=counts,
                      shot_budget_split=job["gpus"] > 1, aggregate_shots=sum(counts),
                      terms_per_gpu=[block["term_count"]]*job["gpus"],
                      reference_energies=reference, energy_errors=errors,
                      energy_rmse=math.sqrt(statistics.mean(e*e for e in errors)),
                      mean_energy_error=statistics.mean(errors))
    write_json(job["worker_result_path"], result)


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


def validate_worker(result, job, block):
    if result["job_sha256"] != digest(job):
        raise ValueError("Result belongs to a different trial")
    for key, value in (("target", TARGET), ("physical_gpus", job["gpus"]),
                       ("logical_qpus", 1), ("actual_evaluations", EVALUATIONS),
                       ("kind", job["kind"]), ("block", job["block"]),
                       ("shots", job["shots"]), ("repeat", job["repeat"]),
                       ("measurement_seed", job["measurement_seed"]),
                       ("warmup_evaluations", WARMUPS), ("gate_noise", False),
                       ("parameter_count", block["parameter_count"]),
                       ("loaded_plugin_sha256", job["plugin_sha256"]),
                       ("parameters_sha256", block["parameters_sha256"]),
                       ("hamiltonian_sha256", block["hamiltonian_sha256"]),
                       ("visible_gpu_uuids", job["gpu_uuids"])):
        if result[key] != value:
            raise ValueError(f"Result mismatch: {key}")
    for key in ("energies", "evaluation_times_s"):
        if len(result[key]) != EVALUATIONS or not all(math.isfinite(x) for x in result[key]):
            raise ValueError(f"Invalid {key}")
    wall = result["evaluation_phase_wall_s"]
    if (not math.isfinite(wall) or wall <= 0 or any(t <= 0 for t in result["evaluation_times_s"])
            or sum(result["evaluation_times_s"]) > wall * (1 + 1e-9)
            or not math.isclose(result["seconds_per_energy_evaluation"],
                                wall/EVALUATIONS, rel_tol=1e-12)):
        raise ValueError("Invalid elapsed-time normalization")
    expected_env = {key: value for key, value in child_environment(job["gpu_uuids"]).items()
                    if key.startswith(("CUDAQ_MPS_", "CUDAQ_MQPU_"))}
    if result["backend_environment"] != expected_env:
        raise ValueError("Worker backend controls differ from the experiment")
    if job["kind"] == "sample":
        if (result["shots_per_gpu"] != shot_counts(job["shots"], job["gpus"])
                or result["aggregate_shots"] != job["shots"]
                or result["terms_per_gpu"] != [block["term_count"]]*job["gpus"]
                or result["parallel_mode"] != "backend_shot_sharding"
                or result["shot_budget_split"] != (job["gpus"] > 1)):
            raise ValueError("Invalid statistical budget/measurement mode")
        for key in ("reference_energies", "energy_errors"):
            if len(result[key]) != EVALUATIONS or not all(math.isfinite(x) for x in result[key]):
                raise ValueError(f"Invalid {key}")
        errors = [actual-exact for actual, exact in
                  zip(result["energies"], result["reference_energies"])]
        if errors != result["energy_errors"] or not math.isclose(
                result["energy_rmse"], math.sqrt(statistics.mean(e*e for e in errors)),
                rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError("Energy error statistics are inconsistent")


def make_job(root, saved, identity_sha, pool, block, shots, gpus, repeat, kind="sample"):
    directory = (root / "references" / f"block_{block}" if kind == "reference"
                 else case_path(root, block, shots, gpus, repeat))
    job = dict(kind=kind, identity_sha256=identity_sha,
               workload_path=str(root / "workload.json"),
               workload_sha256=saved["workload_sha256"], block=block,
               shots=shots, gpus=gpus, repeat=repeat, measurement_seed=repeat,
               plugin_sha256=saved["identity"]["provenance"]["files"]["shots_plugin"]["sha256"],
               gpu_uuids=[row["uuid"] for row in pool[:gpus]],
               worker_result_path=str(directory / "worker_result.json"))
    if kind == "sample":
        job["reference_path"] = str(root / "references" / f"block_{block}" / "result.json")
        job["reference_sha256"] = file_digest(job["reference_path"])
    return directory, job


def completed(directory, job, block):
    try:
        result = read_json(directory / "result.json")
        payload = {key: value for key, value in result.items() if key != "payload_sha256"}
        if result["payload_sha256"] != digest(payload):
            return None
        validate_worker(result, job, block)
        if result["driver"]["returncode"] != 0:
            return None
        if file_digest(directory / "run.log") != result["driver"]["log_sha256"]:
            return None
        if job["kind"] == "sample":
            evidence = backend_trace((directory / "run.log").read_text(),
                                     job["gpus"], job["shots"], block["term_count"])
            if result["backend_evidence"] != evidence:
                return None
        return result
    except (OSError, ValueError, KeyError, TypeError):
        return None


def execute_trial(root, directory, job, block, pool):
    retained = completed(directory, job, block)
    if retained is not None:
        return retained
    require_idle(pool)
    if directory.exists():
        archive = root / "archived" / (str(directory.relative_to(root)).replace("/", "_")
                                      + "_" + str(time.time_ns()))
        archive.parent.mkdir(parents=True, exist_ok=True)
        directory.rename(archive)
    directory.mkdir(parents=True)
    write_json(directory / "job.json", job)
    before = snapshot(pool)
    started_at, started = now(), time.perf_counter()
    with (directory / "run.log").open("w") as log:
        process = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", str(directory / "job.json")],
            env=child_environment(job["gpu_uuids"]), stdout=log, stderr=subprocess.STDOUT)
    driver = dict(started_at=started_at, finished_at=now(),
                  process_wall_s=time.perf_counter()-started, returncode=process.returncode,
                  gpu_before=before, gpu_after=snapshot(pool),
                  log_sha256=file_digest(directory / "run.log"))
    write_json(directory / "driver.json", driver)
    if process.returncode:
        raise RuntimeError(f"Worker failed; see {directory / 'run.log'}")
    result = read_json(directory / "worker_result.json")
    validate_worker(result, job, block)
    expected_plugin = read_json(root / "experiment.json")["identity"]["provenance"]["files"]["shots_plugin"]["sha256"]
    if result["loaded_plugin_sha256"] != expected_plugin:
        raise ValueError("Worker loaded a different plugin binary")
    if job["kind"] == "sample":
        result["backend_evidence"] = backend_trace(
            (directory / "run.log").read_text(), job["gpus"], job["shots"], block["term_count"])
    result["driver"] = driver
    result["payload_sha256"] = digest(result)
    write_json(directory / "result.json", result)
    return result


def timing_statistics(values):
    mean = statistics.mean(values)
    deviation = statistics.stdev(values) if len(values) > 1 else None
    # One independent run cannot estimate run-to-run timing uncertainty.
    # Retain nullable columns so downstream readers keep the same field names.
    return dict(mean_s_per_eval=mean, median_s_per_eval=statistics.median(values),
                repeat_stddev_s=deviation,
                ci95_low_s=None, ci95_high_s=None)


def scaling_metrics(rows):
    """Incomplete configurations cannot supply scaling baselines."""
    lookup = {(r["block"], r["shots"], r["gpus"]): r for r in rows
              if r["completed_repeats"] == REPEATS}
    for row in rows:
        row.update(same_shot_speedup=None, strong_efficiency=None,
                   weak_efficiency=None, scaled_shot_throughput_gain=None)
        row["shots_per_second"] = row["shots"]/row["mean_s_per_eval"]
        if row["completed_repeats"] != REPEATS:
            continue
        baseline = lookup.get((row["block"], row["shots"], 1))
        if baseline:
            speedup = baseline["mean_s_per_eval"]/row["mean_s_per_eval"]
            row.update(same_shot_speedup=speedup, strong_efficiency=speedup/row["gpus"])
        if row["shots"] == WEAK_BASE_SHOTS*row["gpus"]:
            baseline = lookup.get((row["block"], WEAK_BASE_SHOTS, 1))
            if baseline:
                efficiency = baseline["mean_s_per_eval"]/row["mean_s_per_eval"]
                row.update(weak_efficiency=efficiency,
                           scaled_shot_throughput_gain=row["gpus"]*efficiency)
    return rows


def write_tsv(path, rows, fields):
    temporary = path.with_name(path.name+".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(root, saved, experiment, plots=False):
    rows, status, trial_rows = [], [], []
    pool = experiment["hardware"]
    for block in range(3):
        for shots in SHOT_COUNTS:
            for gpus in GPU_COUNTS:
                results = []
                for repeat in range(REPEATS):
                    try:
                        directory, job = make_job(root, saved, experiment["identity_sha256"],
                                                  pool, block, shots, gpus, repeat)
                        result = completed(directory, job, saved["workload"]["blocks"][block])
                    except OSError:
                        result = None
                    status.append(dict(block=block, shots=shots, gpus=gpus, repeat=repeat,
                                       status="complete" if result else "pending_or_invalid"))
                    if result:
                        results.append(result)
                        trial_rows.append(dict(block=block, block_qubits=SIZES[block],
                            shots=shots, gpus=gpus, repeat=repeat,
                            actual_evaluations=result["actual_evaluations"],
                            evaluation_phase_wall_s=result["evaluation_phase_wall_s"],
                            seconds_per_energy_evaluation=result["seconds_per_energy_evaluation"],
                            warmup_wall_s=result["warmup_wall_s"],
                            process_wall_s=result["driver"]["process_wall_s"],
                            energy_rmse=result["energy_rmse"],
                            shots_per_gpu=json.dumps(result["shots_per_gpu"])))
                if results:
                    row = dict(block=block, block_qubits=SIZES[block], shots=shots, gpus=gpus,
                        completed_repeats=len(results), evaluations_per_repeat=EVALUATIONS,
                        energy_rmse=math.sqrt(statistics.mean(
                            error*error for r in results for error in r["energy_errors"])))
                    row.update(timing_statistics([r["seconds_per_energy_evaluation"] for r in results]))
                    rows.append(row)
    scaling_metrics(rows)
    fields = ["block", "block_qubits", "shots", "gpus", "completed_repeats",
              "evaluations_per_repeat", "mean_s_per_eval", "median_s_per_eval",
              "repeat_stddev_s", "ci95_low_s", "ci95_high_s", "shots_per_second",
              "same_shot_speedup", "strong_efficiency", "weak_efficiency",
              "scaled_shot_throughput_gain", "energy_rmse"]
    write_tsv(root / "matrix_summary.tsv", rows, fields)
    write_tsv(root / "weak_scaling_summary.tsv",
              [r for r in rows if r["shots"] == WEAK_BASE_SHOTS*r["gpus"]], fields)
    write_tsv(root / "trial_summary.tsv", trial_rows,
              ["block", "block_qubits", "shots", "gpus", "repeat", "actual_evaluations",
               "evaluation_phase_wall_s", "seconds_per_energy_evaluation", "warmup_wall_s",
               "process_wall_s", "energy_rmse", "shots_per_gpu"])
    write_tsv(root / "case_status.tsv", status, ["block", "shots", "gpus", "repeat", "status"])
    write_json(root / "summary.json", dict(rows=rows, status=status, updated_at=now()))
    complete = sum(r["completed_repeats"] == REPEATS for r in rows)
    (root / "REPORT.md").write_text(
        "# 4jpy block shot scaling\n\n"
        f"Complete configurations: {complete}/{CONFIGURATION_COUNT}; "
        f"one run of {EVALUATIONS} timed evaluations per configuration; no repeats.\n\n"
        "Unit: evaluation-phase wall seconds / completed energy evaluations. Timing includes "
        "full observe execution and result reduction, after three warm-ups per process. "
        "Hamiltonian preparation, analytic references, validation and file I/O are excluded.\n\n"
        "Complete I/Z block Hamiltonians; linear EfficientSU2, four repetitions, bond cap 16; "
        "identical parameter sequences across the matrix. These are fixed evaluation workloads, "
        "not optimizer convergence experiments.\n\n"
        f"At fixed shots S: speedup = t(1,S)/t(P,S). On the S={WEAK_BASE_SHOTS}P diagonal: "
        f"weak efficiency = t(1,{WEAK_BASE_SHOTS})/t(P,{WEAK_BASE_SHOTS}P). "
        "Shots/second = S/t(P,S). P times weak efficiency is a scaled-work "
        "throughput gain, not fixed-work speedup. With the selected shot counts, "
        f"both weak-scaling points and fixed-shot comparisons use GPUs {', '.join(map(str, GPU_COUNTS))}.\n\n"
        "A flat weak curve alone can reflect fixed overhead when sampling is cheap. Check "
        "same-shot speedup before claiming GPU acceleration. This is single-block shot scaling, "
        "not full SIEVE epoch scaling.\n\n"
        "One independent run per configuration: no repeat-based error bars or confidence intervals. "
        "Energy RMSE is relative to analytic expectations at the same parameter vectors.\n")
    if plots:
        plot_results(root, rows)
    return complete


def plot_results(root, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    complete = [r for r in rows if r["completed_repeats"] == REPEATS]
    for metric, filename, ylabel in [
        ("mean_s_per_eval", "seconds_per_evaluation", "Seconds / energy evaluation"),
        ("same_shot_speedup", "strong_speedup", "Speedup at the same total shots"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
        for block, ax in enumerate(axes):
            for shots in SHOT_COUNTS:
                points = sorted([r for r in complete if r["block"] == block and r["shots"] == shots
                                 and r[metric] is not None], key=lambda r: r["gpus"])
                ax.plot([r["gpus"] for r in points], [r[metric] for r in points], "o-",
                        label=f"{shots} shots")
            if metric == "same_shot_speedup":
                ax.plot(GPU_COUNTS, GPU_COUNTS, "k--", label="Ideal")
            ax.set(title=f"Block {block}: {SIZES[block]} qubits", xlabel="GPUs", ylabel=ylabel,
                   xticks=GPU_COUNTS)
            ax.grid(alpha=.25)
        axes[-1].legend(fontsize=7)
        for extension in ("png", "pdf"):
            fig.savefig(root / f"{filename}.{extension}", dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for block in range(3):
        points = sorted([r for r in complete if r["block"] == block and r["shots"] == WEAK_BASE_SHOTS*r["gpus"]],
                        key=lambda r: r["gpus"])
        axes[0].plot([r["gpus"] for r in points], [r["mean_s_per_eval"] for r in points],
                     "o-", label=f"Block {block} ({SIZES[block]}q)")
        efficient = [r for r in points if r["weak_efficiency"] is not None]
        axes[1].plot([r["gpus"] for r in efficient], [100*r["weak_efficiency"] for r in efficient],
                     "o-", label=f"Block {block} ({SIZES[block]}q)")
    axes[0].set_ylabel("Seconds / energy evaluation (one run)")
    axes[1].set_ylabel("Weak efficiency (%)")
    axes[1].axhline(100, color="black", linestyle="--")
    for ax in axes:
        ax.set(xlabel=f"GPUs; total shots = {WEAK_BASE_SHOTS:,} × GPUs", xticks=GPU_COUNTS)
        ax.grid(alpha=.25)
        ax.legend()
    for extension in ("png", "pdf"):
        fig.savefig(root / f"weak_scaling.{extension}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    shot_index = {shots: index for index, shots in enumerate(SHOT_COUNTS)}
    gpu_index = {gpus: index for index, gpus in enumerate(GPU_COUNTS)}
    for block, ax in enumerate(axes):
        grid = np.full((len(SHOT_COUNTS), len(GPU_COUNTS)), np.nan)
        for row in complete:
            if row["block"] == block:
                grid[shot_index[row["shots"]], gpu_index[row["gpus"]]] = row["mean_s_per_eval"]
        im = ax.imshow(grid, origin="lower", aspect="auto")
        ax.set(xticks=range(len(GPU_COUNTS)), xticklabels=GPU_COUNTS,
               yticks=range(len(SHOT_COUNTS)), yticklabels=SHOT_COUNTS,
               xlabel="GPUs", ylabel="Total shots", title=f"Block {block}: {SIZES[block]}q")
        fig.colorbar(im, ax=ax, label="Seconds / energy evaluation")
    fig.savefig(root / "timing_matrix.png", dpi=180)
    plt.close(fig)


def main():
    mode = os.environ.get("VQE_BLOCK_SCALING_MODE", "run")
    if mode not in {"run", "dry-run", "prepare", "summary"}:
        raise ValueError("VQE_BLOCK_SCALING_MODE must be run, dry-run, prepare, or summary")
    root = Path(os.environ.get("VQE_BLOCK_SCALING_ROOT",
                               PROJECT / "GPU_scaling_4jpy_block_shots_linear_1000000_to_8000000_single_run")).resolve()
    pool_tokens = gpu_pool_tokens()
    if mode == "dry-run":
        print(json.dumps(dict(output=str(root), configuration=contract(), configurations=CONFIGURATION_COUNT,
            trial_processes=TRIAL_COUNT, timed_sample_evaluations=TRIAL_COUNT*EVALUATIONS,
            physical_gpu_order=pool_tokens, masks={p: pool_tokens[:p] for p in GPU_COUNTS}), indent=2))
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".controller.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another controller is using this output directory") from error
        identity = dict(configuration=contract(), provenance=provenance())
        if mode == "run":
            pool = hardware_inventory()
            require_idle(pool)
        print(f"Preparing/validating exact 4jpy workload: {root}", flush=True)
        saved = prepare(root, identity)
        if mode == "prepare":
            print("CPU validation passed: 25/36/36 qubits; zero crossing/dropped terms; "
                  f"{EVALUATIONS} parameter vectors per block.")
            return
        if mode == "summary":
            experiment = read_json(root / "experiment.json")
            if experiment["identity"] != identity:
                raise ValueError("Provenance changed; summaries must use the original sources")
            complete = summarize(root, saved, experiment, plots=True)
            print(f"Summaries refreshed: {complete}/{CONFIGURATION_COUNT} complete configurations")
            return
        experiment = dict(identity=identity, identity_sha256=digest(identity), hardware=pool)
        path = root / "experiment.json"
        if path.exists() and read_json(path) != experiment:
            raise ValueError("Experiment/hardware changed. Choose a new VQE_BLOCK_SCALING_ROOT.")
        write_json(path, experiment)
        try:
            for block in range(3):
                directory, job = make_job(root, saved, experiment["identity_sha256"],
                                          pool, block, -1, 1, 0, kind="reference")
                print(f"Analytic reference: block {block} ({SIZES[block]}q)", flush=True)
                execute_trial(root, directory, job, saved["workload"]["blocks"][block], pool)
            for index, (block, shots, gpus, repeat) in enumerate(trials(), 1):
                directory, job = make_job(root, saved, experiment["identity_sha256"],
                                          pool, block, shots, gpus, repeat)
                print(f"[{index}/{TRIAL_COUNT}] block={block} ({SIZES[block]}q) shots={shots} "
                      f"GPUs={gpus}: one run, {EVALUATIONS} timed evaluations", flush=True)
                result = execute_trial(root, directory, job, saved["workload"]["blocks"][block], pool)
                print(f"  {result['seconds_per_energy_evaluation']:.9f} s/evaluation", flush=True)
                if index % 16 == 0:
                    summarize(root, saved, experiment)
        finally:
            complete = summarize(root, saved, experiment, plots=True)
            print(f"Results: {root}; complete configurations: {complete}/{CONFIGURATION_COUNT}", flush=True)
        if complete != CONFIGURATION_COUNT:
            raise RuntimeError("Experiment incomplete; rerun the launcher to resume")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        run_worker(Path(sys.argv[2]))
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit("Use run_4jpy_block_shot_scaling.sh without arguments")
