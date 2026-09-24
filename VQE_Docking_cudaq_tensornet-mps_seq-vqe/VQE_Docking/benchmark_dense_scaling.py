#!/usr/bin/env python3
"""No-argument entry point for SEQ/SIEVE dense-state energy scaling.

The controller never imports CUDA. Every case owns a subprocess with its GPU
mask fixed before simulator import. Existing MPS launchers/results are untouched.
"""
from __future__ import annotations

import fcntl
import importlib.metadata
import math
import os
from pathlib import Path
import platform
import queue
import statistics
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from dense_scaling_common import *

CORE = Path(__file__).resolve().parent


def configuration():
    profile = os.environ.get("VQE_FIXED_SCALING_PROFILE", "seq-vqe")
    backend = os.environ.get("VQE_DENSE_BACKEND", "statevector")
    precision = os.environ.get("VQE_DENSE_PRECISION", "fp64")
    if profile not in ("seq-vqe", "sieve-vqe") or backend not in ("statevector", "density_matrix"):
        raise ValueError("Expected seq-vqe/sieve-vqe and statevector/density_matrix")
    if precision not in ("fp32", "fp64"):
        raise ValueError("Precision must be fp32 or fp64")
    catalog = read_json(CORE / "protein_scaling_catalog.json")["proteins"]
    requested = os.environ.get("VQE_DENSE_PROTEINS", "").strip()
    if requested:
        ids = requested.split(",")
        lookup = {p["protein_id"]: p for p in catalog}
        if len(set(ids)) != len(ids) or not set(ids) <= lookup.keys():
            raise ValueError("Unknown/duplicate protein selection")
        catalog = [lookup[p] for p in ids]
    counts = [int(x) for x in os.environ.get("VQE_DENSE_GPU_COUNTS", "1,2,4,8").split(",")]
    if not set(counts) <= set(GPU_COUNTS) or len(set(counts)) != len(counts) or 1 not in counts:
        raise ValueError("GPU counts must be distinct from 1,2,4,8, including 1")
    shots = int(os.environ.get("VQE_DENSE_SHOTS", "0")) if backend == "statevector" else 1000
    if backend == "statevector" and shots not in (0, 1000):
        raise ValueError("Statevector expects analytic (0) or sampled (1000) shots")
    modes = (["shots"] if shots else ["hamiltonian"]) if backend == "statevector" else ["hamiltonian", "shots", "hybrid"]
    if os.environ.get("VQE_DENSE_PARALLEL_MODES"):
        selected = os.environ["VQE_DENSE_PARALLEL_MODES"].split(",")
        if not set(selected) <= set(modes) or len(set(selected)) != len(selected):
            raise ValueError("Unsupported/duplicate parallel modes")
        modes = selected
    return dict(schema=SCHEMA, profile=profile, backend=backend, precision=precision,
        proteins=catalog, gpu_counts=sorted(counts), parallel_modes=modes,
        shots=shots, evaluations=EVALUATIONS,
        warmup_evaluations=WARMUPS, entanglement="linear", reps=REPS, gate_noise=False,
        optimizer=None, independent_repeats=1, scheduling="blocks first, then selected intra-block mode",
        shot_definition=("statevector: 1000 shared Z-basis samples per partition, divided across its GPUs"
                         if backend == "statevector" and shots else
                         "density: 1000 per nonidentity term, shared within each Hamiltonian batch; statevector: analytic, no shots"),
        timeout_s=int(os.environ.get("VQE_DENSE_TIMEOUT_S", "7200")))


def project_for(config):
    return CORE.parent.parent / ("VQE_Docking_cudaq_tensornet-mps_" + config["profile"])


def code_provenance(config):
    paths = [Path(__file__), CORE/"dense_scaling_common.py", CORE/"dense_scaling_backends.py", CORE/"dense_shot_summary.py",
             CORE/"fixed_partition_energy.py", CORE/"benchmark_protein_shot_scaling.py",
             CORE/"protein_scaling_catalog.json", CORE.parent/"run_dense_backend.sh",
             CORE.parent/"setup_density_matrix.sh",
             project_for(config)/f"run_{config['backend']}_scaling.sh"]
    if config["backend"] == "statevector" and config["shots"]:
        paths.extend([CORE/"statevector_shot_worker.py",
                      project_for(config)/"run_statevector_shots_scaling.sh"])
    install = os.environ.get("CUDAQ_LOCAL")
    if config["backend"] == "statevector" and install:
        paths.extend(sorted((Path(install)/"cudaq/lib").glob("libnvqir-*statevec-*.so")))
        paths.extend(sorted((Path(install)/"cudaq/lib").glob("libnvqir-cusvsim-*.so")))
    aer_path = os.environ.get("VQE_AER_PYTHONPATH")
    if config["backend"] == "density_matrix" and aer_path:
        paths.extend(sorted((Path(aer_path)/"qiskit_aer/backends").glob("controller_wrappers*.so")))
    app = project_for(config)/"VQE_Docking"
    # Python places the shared entry-point directory first on sys.path. Capture
    # both source locations so a change to the imported shared protein model
    # cannot go unnoticed in a SIEVE run.
    for source_app in {CORE, app}:
        for suffix in ("*.py", "*.txt", "*.csv"):
            paths.extend(sorted((source_app/"Protein_Folding").rglob(suffix)))
    packages = {}
    for name in ("numpy", "qiskit", "qiskit-aer-gpu", "cudaq", "cuda-quantum", "cuquantum-cu12",
                 "custatevec-cu12", "cutensornet-cu12", "nvidia-cuda-runtime-cu12"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(files={str(p): file_digest(p) for p in paths}, packages=packages,
        executable=sys.executable, python=sys.version, hostname=platform.node(),
        runtime_roots={key: os.environ.get(key) for key in ("CUDAQ_LOCAL", "VQE_AER_PYTHONPATH")})


def prepare_workloads(root, identity):
    # Reuse the exact full Hamiltonian verification and fixed parameter generator
    # used by the recent MPS experiments, including intact 7-qubit controls.
    import benchmark_protein_shot_scaling as original
    return original.prepare(root, identity)


def preflight_worker(job_path):
    from dense_scaling_backends import make_backend
    job = read_json(job_path)
    directory = Path(job_path).parent
    # Four CX layers leave |01> (q0=1); nonsymmetric Z weights detect reversed bits.
    parameters = [math.pi] + [0.0]*19
    block = dict(block=0, num_qubits=2, terms=[["II", 0.5], ["IZ", 1.0], ["ZI", 2.0]],
                 parameters=[parameters]*EVALUATIONS)
    adapter = make_backend([block], job, directory)
    try:
        tasks = [dict(qpu=i, term_indices=[1,2], shots=job["shots"]) for i in range(job["gpus"])]
        adapter.prepare(block, tasks)
        handles = [adapter.submit(block, parameters, t, 931+i) for i,t in enumerate(tasks)]
        values = [adapter.collect(handle)[0]+0.5 for handle in handles]
        if any(abs(value-1.5) > 1e-5 for value in values):
            raise ValueError(f"Backend/bit-order preflight failed: {values}")
        write_json(directory/"result.json", dict(energies=values, expected=1.5,
            evidence=adapter.finish_evidence(), job_sha256=digest(job)))
    finally:
        adapter.close()


def preflight(root, config, pool):
    directory = root/"preflight"
    job = dict(backend=config["backend"], precision=config["precision"], shots=config["shots"],
               gpus=len(pool), gpu_uuids=[g["uuid"] for g in pool], timeout_s=120)
    write_json(directory/"job.json", job)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("CUDAQ_MPS_", "CUDAQ_MQPU_")):
            del env[key]
    env.update(CUDA_VISIBLE_DEVICES=",".join(job["gpu_uuids"]), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDAQ_MAX_CPU_MEMORY_GB="0", VQE_DENSE_PREFLIGHT_JOB=str(directory/"job.json"))
    print(f"Checking backend and bit order on {len(pool)} GPUs; log={directory/'run.log'}", flush=True)
    with (directory/"run.log").open("w") as stream:
        p = subprocess.Popen([sys.executable, str(Path(__file__))], env=env,
                             stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            status = p.wait(timeout=180)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            import signal
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            raise
    if status:
        raise RuntimeError(f"Backend preflight failed; see {directory/'run.log'}. "
                           "For density matrices run ./setup_density_matrix.sh first.")


def exact_density_references(block_list):
    """Independent pure-state reference for noiseless density matrices (untimed)."""
    import numpy as np
    from qiskit.quantum_info import Statevector
    from dense_scaling_backends import aer_circuit
    references = {}
    for block in block_list:
        n = block["num_qubits"]
        circuit, params = aer_circuit(n, measured=False)
        basis = np.arange(1 << n, dtype=np.uint64)
        diagonal = np.zeros(1 << n, dtype=np.float64)
        for label, coefficient in block["terms"]:
            parity = np.zeros(1 << n, dtype=np.uint8)
            for q, c in enumerate(reversed(label)):
                if c == "Z":
                    parity ^= ((basis >> q) & 1).astype(np.uint8)
            diagonal += coefficient*(1.0 - 2.0*parity)
        values = []
        for vector in block["parameters"]:
            state = Statevector.from_instruction(circuit.assign_parameters(dict(zip(params, vector))))
            values.append(float(np.dot(state.probabilities(), diagonal)))
        references[block["block"]] = values
    return references


def worker(job_path):
    started = time.perf_counter()
    job_path = Path(job_path)
    directory = job_path.parent
    job = read_json(job_path)
    identity = read_json(Path(job["workloads_path"]).parent/"identity.json")
    if digest(identity) != job["identity_sha256"]:
        raise ValueError("Identity changed")
    for path, expected in identity["provenance"]["files"].items():
        if file_digest(path) != expected:
            raise ValueError(f"Code/backend changed during the run: {path}; use a new output directory")
    saved = read_json(job["workloads_path"])
    if digest(saved["workloads"]) != job["workloads_sha256"]:
        raise ValueError("Workload checksum failed")
    workload = saved["workloads"][job["protein_id"]]
    bs = blocks(workload)
    pool = [r for r in query_gpus(["uuid", "memory.free", "memory.total"])
            if r["uuid"] in job["gpu_uuids"]]
    if len(pool) != job["gpus"]:
        raise RuntimeError("GPU inventory changed")
    required = max(memory_requirement(b["num_qubits"], job["backend"], job["precision"])["required_bytes"] for b in bs)
    if min(int(float(g["memory.free"])*1024**2) for g in pool) < required:
        raise RuntimeError("Insufficient currently free GPU memory; case remains retryable")
    from dense_scaling_backends import make_backend
    references = exact_density_references(bs) if job["backend"] == "density_matrix" else None
    adapter = make_backend(bs, job, directory)
    groups = allocate_groups(workload, job["gpus"])
    available = queue.Queue()
    for group in groups:
        available.put(group)
    layouts = {}
    for block in bs:
        possible = [groups[block["block"]]] if len(groups) == len(bs) else groups
        for group in possible:
            layout = task_layout(block, group, job["parallel_mode"], job["shots"])
            layouts[(block["block"], tuple(group))] = layout
            adapter.prepare(block, layout[1])
    executor = ThreadPoolExecutor(max_workers=len(groups))

    def evaluate(index, seed_epoch):
        origin = time.perf_counter()

        def block_call(block):
            group = groups[block["block"]] if len(groups) == len(bs) else available.get()
            try:
                constant, tasks = layouts[(block["block"], tuple(group))]
                start = time.perf_counter()
                parameters = block["parameters"][index]
                # Distinct streams for independent term batches and shot shards;
                # stable across reruns, independent of process ordering.
                seeds = [int(digest([seed_epoch, index, block["block"], t["batch"], t["shot_shard"]])[:8], 16)
                         for t in tasks]
                handles = [adapter.submit(block, parameters, task, seed) for task, seed in zip(tasks, seeds)]
                collected = [adapter.collect(handle) for handle in handles]
                shard_energies = [x[0] for x in collected]
                energy = aggregate(constant, tasks, shard_energies)
                elapsed = time.perf_counter()-start
                if not math.isfinite(energy):
                    raise ValueError("Nonfinite energy")
                return dict(block=block["block"], num_qubits=block["num_qubits"], energy=energy,
                    elapsed_s=elapsed, start_offset_s=start-origin, gpu_group=group, tasks=tasks,
                    parameters_sha256=digest(parameters), shard_energies=shard_energies,
                    shard_details=[x[1] for x in collected], seeds=seeds,
                    physical_sample_draws=sum(t["shots"] for t in tasks),
                    logical_shots_per_term=job["shots"])
            finally:
                if len(groups) != len(bs):
                    available.put(group)

        futures = [executor.submit(block_call, block) for block in bs]
        rows = [f.result() for f in futures]
        energy = math.fsum(r["energy"] for r in rows)
        return energy, rows, time.perf_counter()-origin

    setup = time.perf_counter()-started
    try:
        warm_start = time.perf_counter()
        warmups = [evaluate(i, "warmup")[0] for i in range(WARMUPS)]
        warm_wall = time.perf_counter()-warm_start
        print(f"Warmups finished. {job['backend']} {job['parallel_mode']}: {EVALUATIONS} evaluations per block, "
              f"{len(bs)} blocks, GPUs={job['gpus']}, shots={job['shots']}", flush=True)
        records, energies, times, starts = [], [], [], []
        phase_start = time.perf_counter()
        for index in range(EVALUATIONS):
            starts.append(time.perf_counter()-phase_start)
            energy, rows, elapsed = evaluate(index, "measurement")
            energies.append(energy)
            records.append(rows)
            times.append(elapsed)
            print(f"EVALUATION {index+1}/10 energy={energy:.12g} whole_protein_s={elapsed:.9f} "
                  f"local_block_s={[round(r['elapsed_s'],9) for r in rows]}", flush=True)
        phase = time.perf_counter()-phase_start
        evidence = adapter.finish_evidence()
    finally:
        executor.shutdown(wait=True)
        adapter.close()
    result = dict(schema=SCHEMA, job_sha256=digest(job), protein_id=job["protein_id"],
        profile=job["profile"], backend=job["backend"], parallel_mode=job["parallel_mode"],
        precision=job["precision"], physical_gpus=job["gpus"], gpu_uuids=job["gpu_uuids"],
        num_qubits=workload["num_qubits"], block_qubits=[b["num_qubits"] for b in bs],
        hamiltonian_sha256=workload["hamiltonian_sha256"], parameters_sha256=workload["parameters_sha256"],
        shots=job["shots"], shots_definition="per nonidentity term; shared within each Hamiltonian batch",
        block_records=records, energies=energies, evaluation_start_offsets_s=starts,
        setup_wall_s=setup, warmup_wall_s=warm_wall, warmup_evaluations=WARMUPS,
        warmup_energies=warmups, simulator_evidence=evidence, gate_noise=False, optimizer=None,
        **timing_metrics(records, times, phase), created_at=now())
    if references:
        result["reference_energies"] = [math.fsum(references[b["block"]][i] for b in bs) for i in range(EVALUATIONS)]
        result["energy_errors"] = [a-b for a, b in zip(energies, result["reference_energies"])]
        result["energy_rmse"] = math.sqrt(statistics.mean(e*e for e in result["energy_errors"]))
        # A conservative per-energy statistical bound, using the full coefficient
        # L1 norm. This is a diagnostic, not an assertion that noise is a bug.
        result["reference_type"] = "Qiskit exact noiseless statevector, outside timers"
        result["validation_reference_evaluations"] = EVALUATIONS*len(bs)
    validate_result(result, job, workload)
    write_json(directory/"worker_result.json", result)


class Telemetry:
    def __init__(self, path, pool):
        self.path, self.pool = path, {r["uuid"] for r in pool}
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        import json
        with self.path.open("w") as stream:
            while not self.stop_event.is_set():
                try:
                    rows = query_gpus(["uuid", "memory.used", "utilization.gpu", "power.draw", "temperature.gpu", "clocks.sm"])
                    stream.write(json.dumps(dict(time=now(), gpus=[r for r in rows if r["uuid"] in self.pool]))+"\n")
                    stream.flush()
                except Exception as error:
                    stream.write(json.dumps(dict(time=now(), error=str(error)))+"\n")
                self.stop_event.wait(1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop_event.set()
        self.thread.join(timeout=25)


def run_case(directory, job, workload, pool):
    directory.mkdir(parents=True, exist_ok=True)
    existing = directory/"result.json"
    if existing.exists():
        result = read_json(existing)
        if result.get("payload_sha256") != digest({k:v for k,v in result.items() if k != "payload_sha256"}):
            raise ValueError(f"Modified result: {existing}")
        validate_result(result, job, workload)
        print(f"RESUME {job['protein_id']} {job['parallel_mode']} {job['gpus']}gpu", flush=True)
        return result
    write_json(directory/"job.json", job)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("CUDAQ_MPS_", "CUDAQ_MQPU_")):
            del env[key]
    env.update(CUDA_VISIBLE_DEVICES=",".join(job["gpu_uuids"]), CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDAQ_MAX_CPU_MEMORY_GB="0", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
        VQE_DENSE_WORKER_JOB=str(directory/"job.json"))
    # No kernel execution in controller; MPI API is never called.
    started = time.perf_counter()
    print(f"START {job['protein_id']} {job['parallel_mode']} {job['gpus']}gpu; log={directory/'run.log'}", flush=True)
    proc = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                           "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=20)
    (directory/"gpu_processes_before.csv").write_text(proc.stdout)
    other_processes = [line for line in proc.stdout.splitlines() if any(uuid in line for uuid in job["gpu_uuids"])]
    with (directory/"run.log").open("w") as stream, Telemetry(directory/"gpu_telemetry.jsonl", pool):
        process_start = time.perf_counter()
        process = subprocess.Popen([sys.executable, str(Path(__file__))], env=env,
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            status = process.wait(timeout=job["timeout_s"])
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            import signal
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
        process_wall = time.perf_counter()-process_start
    if status:
        raise RuntimeError(f"Case exited {status}; inspect {directory/'run.log'}")
    result = read_json(directory/"worker_result.json")
    validate_result(result, job, workload)
    if job["backend"] == "statevector" and job["shots"] == 0 and job["gpus"] > 1:
        baseline = read_json(directory.parent/"1gpu"/"result.json")
        delta = [a-b for a,b in zip(result["energies"], baseline["energies"])]
        scale = max(1, math.fsum(abs(c) for _,c in workload["terms"]))
        tolerance = scale*(1e-9 if job["precision"] == "fp64" else 2e-5)
        if max(map(abs, delta)) > tolerance:
            raise ValueError("Batched analytic energies differ from one-GPU reference")
        result.update(reference_energies=baseline["energies"], energy_errors=delta,
                      max_abs_energy_error=max(map(abs, delta)), energy_tolerance=tolerance)
    peak_memory = {}
    for line in (directory/"gpu_telemetry.jsonl").read_text().splitlines():
        import json
        for gpu in json.loads(line).get("gpus", []):
            try:
                peak_memory[gpu["uuid"]] = max(peak_memory.get(gpu["uuid"], 0), float(gpu["memory.used"]))
            except ValueError:
                pass
    result.update(process_wall_s=process_wall, case_controller_wall_s=time.perf_counter()-started,
                  sampled_peak_gpu_memory_mib=peak_memory, memory_sampling_period_s=1,
                  log_sha256=file_digest(directory/"run.log"),
                  other_gpu_processes_before=other_processes, gpu_process_query_status=proc.returncode,
                  status="complete", completed_at=now())
    result["payload_sha256"] = digest(result)
    write_json(existing, result)
    print(f"COMPLETE mean_local_evaluation_s={result['average_energy_evaluation_time_s']:.9f} "
          f"whole_protein_total_s={result['whole_protein_energy_evaluation_total_s']:.9f}", flush=True)
    return result


def summarize(root, statuses):
    fields = ["protein_id", "num_qubits", "block_qubits", "backend", "precision", "parallel_mode", "gpus", "shots",
        "status", "actual_evaluations", "block_energy_evaluation_count", "average_energy_evaluation_time_s",
        "whole_protein_average_energy_evaluation_time_s", "whole_protein_energy_evaluation_total_s",
        "block_energy_evaluation_total_s", "evaluation_phase_wall_s", "process_wall_s", "reason"]
    write_csv(root/"summary.csv", statuses, fields)
    write_json(root/"status.json", dict(updated_at=now(), cases=statuses,
        complete=sum(r["status"] == "complete" for r in statuses),
        skipped_memory=sum(r["status"] == "skipped_memory" for r in statuses),
        failed=sum(r["status"] == "failed" for r in statuses)))
    from dense_shot_summary import write_whole_protein_scaling
    write_whole_protein_scaling(root, statuses)
    evaluations = []
    for row in statuses:
        if row["status"] != "complete":
            continue
        result = read_json(Path(row["result_path"]))
        for i, local in enumerate(result["block_records"]):
            for b in local:
                evaluations.append(dict(protein_id=row["protein_id"], num_qubits=row["num_qubits"],
                    backend=row["backend"], parallel_mode=row["parallel_mode"], gpus=row["gpus"],
                    evaluation=i+1, block=b["block"], block_qubits=b["num_qubits"],
                    energy=b["energy"], evaluation_seconds=b["elapsed_s"],
                    whole_protein_seconds=result["evaluation_times_s"][i],
                    physical_sample_draws=b["physical_sample_draws"],
                    logical_shots_per_term=b["logical_shots_per_term"]))
    write_csv(root/"evaluation_times.csv", evaluations, ["protein_id", "num_qubits", "backend", "parallel_mode", "gpus",
        "evaluation", "block", "block_qubits", "energy", "evaluation_seconds", "whole_protein_seconds",
        "physical_sample_draws", "logical_shots_per_term"])
    groups = {}
    for row in statuses:
        if row["status"] == "complete":
            key = (row["backend"], row["precision"], row["parallel_mode"], row["gpus"], row["num_qubits"])
            groups.setdefault(key, []).append(row)
    means = []
    for key, rows in sorted(groups.items()):
        calls = sum(r["block_energy_evaluation_count"] for r in rows)
        means.append(dict(zip(("backend", "precision", "parallel_mode", "gpus", "num_qubits"), key),
            protein_count=len(rows), proteins=",".join(r["protein_id"] for r in rows),
            local_evaluations=calls,
            average_energy_evaluation_time_s=math.fsum(r["block_energy_evaluation_total_s"] for r in rows)/calls,
            whole_protein_average_energy_evaluation_time_s=statistics.mean(
                r["whole_protein_average_energy_evaluation_time_s"] for r in rows)))
    write_csv(root/"qubit_summary.csv", means, ["backend", "precision", "parallel_mode", "gpus", "num_qubits",
        "protein_count", "proteins", "local_evaluations", "average_energy_evaluation_time_s",
        "whole_protein_average_energy_evaluation_time_s"])


def controller():
    config = configuration()
    mode = os.environ.get("VQE_DENSE_MODE", "run")
    if mode not in ("run", "plan", "summary"):
        raise ValueError("VQE_DENSE_MODE must be run, plan, or summary")
    project = project_for(config)
    root = Path(os.environ.get("VQE_DENSE_ROOT", str(project/
        f"GPU_scaling_{config['profile'].replace('-', '_')}_{config['backend']}_{config['precision']}_{config['shots']}shots_10fixed"))).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root/"controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == "summary":
            summarize(root, read_json(root/"status.json")["cases"])
            return
        identity = dict(configuration=config, provenance=code_provenance(config))
        identity_path = root/"identity.json"
        if identity_path.exists() and read_json(identity_path) != identity:
            raise ValueError("Configuration/code/environment changed; choose a new VQE_DENSE_ROOT")
        write_json(identity_path, identity)
        if mode == "plan":
            # Reproducible offline H100 80 GB eligibility; no GPU calls.
            nominal = dict(uuid="offline-H100-80GB", name="H100 80 GB (estimate)",
                           **{"memory.total": str(80_000_000_000/1024**2)})
            pool = [nominal]*max(config["gpu_counts"])
        else:
            pool = hardware(max(config["gpu_counts"]))
            preflight(root, config, pool)
        saved = prepare_workloads(root, identity)
        write_json(root/"hardware.json", dict(gpus=pool, hostname=platform.node(), cpu_count=os.cpu_count(),
            affinity=sorted(os.sched_getaffinity(0)), threads={k:os.environ.get(k) for k in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}, recorded_at=now()))
        statuses, decisions = [], []
        for protein, workload in saved["workloads"].items():
            decision = memory_decision(workload, config["backend"], config["precision"], pool)
            decisions.append(dict(protein_id=protein, num_qubits=workload["num_qubits"], **decision))
        write_json(root/"memory_eligibility.json", decisions)
        if mode == "plan":
            print(f"Offline H100 80 GB plan: {sum(x['status']=='candidate' for x in decisions)}/{len(decisions)} "
                  f"protein candidates. Saved {root/'memory_eligibility.json'}")
            return
        for decision in decisions:
            protein = decision["protein_id"]
            workload = saved["workloads"][protein]
            for parallel_mode in config["parallel_modes"]:
                baseline_ok = False
                for count in config["gpu_counts"]:
                    directory = root/"cases"/protein/parallel_mode/f"{count}gpu"
                    row = dict(protein_id=protein, num_qubits=workload["num_qubits"],
                        block_qubits=[b["num_qubits"] for b in blocks(workload)], backend=config["backend"],
                        precision=config["precision"], parallel_mode=parallel_mode, gpus=count, shots=config["shots"])
                    if decision["status"] == "skipped_memory":
                        row.update(status="skipped_memory", reason=decision["reason"])
                        write_json(directory/"skipped.json", dict(row, memory=decision))
                    elif count > 1 and not baseline_ok:
                        row.update(status="failed", reason="One-GPU baseline failed; repair and resume")
                    else:
                        job = dict(schema=SCHEMA, protein_id=protein, profile=config["profile"],
                            backend=config["backend"], precision=config["precision"], gpus=count,
                            parallel_mode=parallel_mode, shots=config["shots"], timeout_s=config["timeout_s"],
                            identity_sha256=digest(identity), workloads_path=str(root/"workloads.json"),
                            workloads_sha256=saved["workloads_sha256"], gpu_uuids=[r["uuid"] for r in pool[:count]])
                        try:
                            result = run_case(directory, job, workload, pool[:count])
                            row.update({k:v for k,v in result.items() if k not in ("block_records", "energies", "simulator_evidence")})
                            row["result_path"] = str(directory/"result.json")
                            if count == 1:
                                baseline_ok = True
                        except Exception as error:
                            row.update(status="failed", reason=str(error))
                            write_json(directory/"failure.json", dict(row, traceback=traceback.format_exc()))
                            print(f"ERROR: {error}", flush=True)
                    statuses.append(row)
                    summarize(root, statuses)
        if any(r["status"] == "failed" for r in statuses):
            raise RuntimeError(f"Some cases failed; see {root/'status.json'}. Successful cases resume safely.")


if __name__ == "__main__":
    try:
        if os.environ.get("VQE_DENSE_PREFLIGHT_JOB"):
            preflight_worker(os.environ["VQE_DENSE_PREFLIGHT_JOB"])
        elif os.environ.get("VQE_DENSE_WORKER_JOB"):
            worker(os.environ["VQE_DENSE_WORKER_JOB"])
        else:
            controller()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
