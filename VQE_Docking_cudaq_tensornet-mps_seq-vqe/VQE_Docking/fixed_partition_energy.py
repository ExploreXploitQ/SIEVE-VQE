"""Fixed complete-protein energies with lossless partitions and block-first GPUs.

CUDA-Q is imported only by run_worker. ADAPT uses a declared fixed H+Ry
operator-pool circuit, not a learned circuit or an adaptive optimization run.
"""
import math
import os
from pathlib import Path
import queue
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def exact_blocks(n, terms):
    parent = list(range(n))
    def find(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q
    for label, _ in terms:
        support = [n-1-i for i, c in enumerate(label) if c != "I"]
        for q in support[1:]:
            parent[find(q)] = find(support[0])
    components = {}
    for q in range(n):
        components.setdefault(find(q), []).append(q)
    groups = sorted(components.values(), key=lambda g: g[0])
    owner = {q: i for i, group in enumerate(groups) for q in group}
    local, restored = [[] for _ in groups], []
    for label, coeff in terms:
        owners = {owner[n-1-i] for i, c in enumerate(label) if c != "I"}
        if len(owners) > 1:
            raise ValueError("Hamiltonian term crosses partitions")
        b = next(iter(owners)) if owners else 0
        short = "".join(label[n-1-q] for q in reversed(groups[b]))
        local[b].append([short, coeff])
        expanded = ["I"]*n
        for q, c in zip(reversed(groups[b]), short):
            expanded[n-1-q] = c
        restored.append(("".join(expanded), coeff))
    if sorted(restored) != sorted((s, c) for s, c in terms):
        raise ValueError("Partition reconstruction differs from full Hamiltonian")
    return groups, local


def prepare_workload(w, profile, evaluations, digest):
    import numpy as np
    groups, terms = exact_blocks(w["num_qubits"], w["terms"])
    adapt = profile == "sieve-adapt-vqe"
    blocks = []
    for i, (qubits, local) in enumerate(zip(groups, terms)):
        count = len(qubits) if adapt else 10*len(qubits)
        parameters = np.random.default_rng(i).uniform(-np.pi, np.pi, (evaluations, count)).tolist()
        blocks.append(dict(block=i, qubits=qubits, num_qubits=len(qubits), terms=local,
                           term_count=len(local), parameter_count=count, parameters=parameters,
                           parameters_sha256=digest(parameters), hamiltonian_sha256=digest(local),
                           operators=[["ry", q, None] for q in range(len(qubits))] if adapt else None))
    parameters = [sum((b["parameters"][i] for b in blocks), []) for i in range(evaluations)]
    w.update(partitioning=True, profile=profile, blocks=blocks,
             parameters=parameters, parameters_sha256=digest(parameters),
             parameter_count=sum(b["parameter_count"] for b in blocks),
             max_bond=1 if adapt else 16, reconstruction_verified=True, crossing_terms=0,
             one_qubit_gates=2*w["num_qubits"] if adapt else 10*w["num_qubits"],
             two_qubit_gates=0 if adapt else 4*sum(len(g)-1 for g in groups))
    return w


def gpu_groups(w, gpus):
    blocks = w["blocks"]
    if len(blocks) > gpus:
        return [[i] for i in range(gpus)]
    groups = [[i] for i in range(len(blocks))]
    # Same balanced-round, size/term tie-breaking policy as SIEVE's scheduler.
    for gpu in range(len(blocks), gpus):
        eligible = [i for i, b in enumerate(blocks) if len(groups[i]) < max(1, b["term_count"])]
        if not eligible:
            raise ValueError("Not enough block measurement work to use all requested GPUs")
        least = min(len(groups[i]) for i in eligible)
        eligible = [i for i in eligible if len(groups[i]) == least]
        selected = max(eligible, key=lambda i: (blocks[i]["num_qubits"]*blocks[i]["term_count"],
                                               blocks[i]["num_qubits"], blocks[i]["term_count"], -i))
        groups[selected].append(gpu)
    return groups


def environment(w, gpus):
    groups = gpu_groups(w, gpus)
    return dict(CUDAQ_MQPU_NGPUS=str(gpus),
                CUDAQ_MPS_HBATCH_GROUPS=";".join(",".join(map(str, group)) for group in groups))


def run_worker(job, w, b):
    setup_start = time.perf_counter()
    sys.path.insert(0, str(b.APP))
    import cudaq
    from qiskit.quantum_info import SparsePauliOp
    from Qiskit_VQE.cudaq import qiskit_sparsepauliop_to_cudaq_spin
    from Qiskit_VQE.efficientsu2 import efficient_su2_cudaq
    cudaq.set_target(b.TARGET)
    cudaq.set_random_seed(0)
    target = cudaq.get_target()
    name = target.name() if callable(target.name) else target.name
    if name != b.TARGET or target.num_qpus() != job["gpus"] or cudaq.num_available_gpus() != job["gpus"]:
        raise RuntimeError("Partition worker target/GPU count mismatch")
    groups = gpu_groups(w, job["gpus"])
    parameter_hashes = [[b.digest(vector) for vector in block["parameters"]]
                        for block in w["blocks"]]
    kernels, hamiltonians = [], []
    for block in w["blocks"]:
        if block["operators"] is None:
            kernel, order, _ = efficient_su2_cudaq(num_qubits=block["num_qubits"], reps=4,
                su2_gates=("ry", "rz"), entanglement="linear", skip_unentangled_qubits=False)
            count = len(order)
        else:
            from Qiskit_VQE.adapt_vqe import _make_adapt_kernel
            kernel, count = _make_adapt_kernel(block["num_qubits"], block["operators"])
        if count != block["parameter_count"]:
            raise ValueError("Fixed block kernel parameter count mismatch")
        kernels.append(kernel)
        hamiltonians.append(qiskit_sparsepauliop_to_cudaq_spin(
            SparsePauliOp.from_list([tuple(t) for t in block["terms"]]), reverse_qubit_order=True))
    Path(job["worker_result_path"]).with_name("circuit.mlir").write_text(
        "\n".join(f"// block {i}\n{kernel}" for i, kernel in enumerate(kernels)))
    available = queue.Queue()
    for primary in range(len(groups)):
        available.put(primary)
    pool = ThreadPoolExecutor(max_workers=len(groups))

    def evaluate(index):
        origin = time.perf_counter()
        def block_call(i):
            primary = i if len(groups) == len(kernels) else available.get()
            try:
                start = time.perf_counter()
                options = dict(qpu_id=primary)
                if job["kind"] == "sample":
                    options["shots_count"] = job["shots"]
                energy = float(cudaq.observe_async(kernels[i], hamiltonians[i],
                    *w["blocks"][i]["parameters"][index], **options).get().expectation())
                elapsed = time.perf_counter()-start
                if not math.isfinite(energy):
                    raise ValueError("Non-finite block energy")
                return dict(block=i, energy=energy, elapsed_s=elapsed,
                            start_offset_s=start-origin, gpu_group=groups[primary],
                            parameters_sha256=parameter_hashes[i][index])
            finally:
                if len(groups) != len(kernels):
                    available.put(primary)
        futures = [pool.submit(block_call, i) for i in range(len(kernels))]
        records = [f.result() for f in futures]
        return sum(r["energy"] for r in records), records

    setup_wall = time.perf_counter()-setup_start
    try:
        warm_start = time.perf_counter()
        warmup = [evaluate(i)[0] for i in range(b.WARMUPS)]
        warm_wall = time.perf_counter()-warm_start
        phase_started_at = b.now()
        origin = time.perf_counter()
        starts, times, energies, records = [], [], [], []
        for index in range(b.EVALUATIONS):
            start = time.perf_counter()
            energy, block_rows = evaluate(index)
            starts.append(start-origin)
            times.append(time.perf_counter()-start)
            energies.append(energy)
            records.append(block_rows)
        phase = time.perf_counter()-origin
        phase_finished_at = b.now()
    finally:
        pool.shutdown(wait=True)
    plugin = Path(os.environ["CUDAQ_LOCAL"])/"cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so"
    if str(plugin.resolve()) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("Custom shots backend is not loaded")
    result = dict(job_sha256=b.digest(job), kind=job["kind"], protein_id=job["protein_id"],
        target=name, logical_qpus=job["gpus"], physical_gpus=job["gpus"],
        visible_gpu_uuids=os.environ["CUDA_VISIBLE_DEVICES"].split(","),
        num_qubits=w["num_qubits"], shots=job["shots"], measurement_seed=0,
        partitioning=True, profile=w["profile"], optimizer=None, gate_noise=False,
        parameter_count=w["parameter_count"], parameters_sha256=w["parameters_sha256"],
        hamiltonian_sha256=w["hamiltonian_sha256"], actual_evaluations=b.EVALUATIONS,
        block_energy_evaluation_count=b.EVALUATIONS*len(kernels), block_records=records,
        warmup_evaluations=b.WARMUPS, warmup_energies=warmup,
        worker_setup_wall_s=setup_wall, warmup_wall_s=warm_wall,
        evaluation_phase_wall_s=phase, energy_evaluation_total_s=sum(times),
        average_energy_evaluation_time_s=statistics.mean(times),
        phase_seconds_per_evaluation=phase/b.EVALUATIONS,
        evaluation_start_offsets_s=starts, evaluation_times_s=times, energies=energies,
        evaluation_phase_started_at=phase_started_at, evaluation_phase_finished_at=phase_finished_at,
        cudaq_module=str(Path(cudaq.__file__).resolve()), loaded_plugin=str(plugin.resolve()),
        loaded_plugin_sha256=b.file_digest(plugin),
        backend_environment={k:v for k,v in os.environ.items() if k.startswith(("CUDAQ_MPS_", "CUDAQ_MQPU_"))})
    if job["kind"] == "sample":
        if b.file_digest(job["reference_path"]) != job["reference_sha256"]:
            raise ValueError("Reference changed")
        reference = b.read_json(job["reference_path"])["energies"]
        errors = [x-y for x,y in zip(energies, reference)]
        result.update(reference_energies=reference, energy_errors=errors,
            energy_rmse=math.sqrt(statistics.mean(e*e for e in errors)), mean_energy_error=statistics.mean(errors),
            shots_per_gpu=[[b.shot_counts(job["shots"], len(r["gpu_group"])) for r in row] for row in records],
            parallel_mode="blocks_then_backend_shots", aggregate_shots_per_block=job["shots"])
    for i, (energy, elapsed) in enumerate(zip(energies, times), 1):
        print(f"PROTEIN ENERGY {i}/{b.EVALUATIONS}: energy={energy:.12g} time_s={elapsed:.9f} blocks={len(kernels)}", flush=True)
    b.write_json(job["worker_result_path"], result)


def validate_worker(r, job, w, b):
    expected = dict(job_sha256=b.digest(job), kind=job["kind"], protein_id=job["protein_id"],
        target=b.TARGET, logical_qpus=job["gpus"], physical_gpus=job["gpus"],
        visible_gpu_uuids=job["gpu_uuids"], num_qubits=w["num_qubits"], shots=job["shots"],
        partitioning=True, profile=w["profile"], optimizer=None, gate_noise=False, measurement_seed=0,
        parameter_count=w["parameter_count"], parameters_sha256=w["parameters_sha256"],
        hamiltonian_sha256=w["hamiltonian_sha256"], actual_evaluations=b.EVALUATIONS,
        warmup_evaluations=b.WARMUPS, loaded_plugin_sha256=job["plugin_sha256"],
        block_energy_evaluation_count=b.EVALUATIONS*len(w["blocks"]))
    for key, value in expected.items():
        if r[key] != value:
            raise ValueError(f"Partition result mismatch: {key}")
    env = {k:v for k,v in b.child_environment(job["gpu_uuids"], w).items() if k.startswith(("CUDAQ_MPS_", "CUDAQ_MQPU_"))}
    if r["backend_environment"] != env:
        raise ValueError("Wrong partition backend controls")
    for key in ["energies", "evaluation_times_s", "evaluation_start_offsets_s", "block_records"]:
        if len(r[key]) != b.EVALUATIONS:
            raise ValueError("Incomplete full-protein evaluation bank")
    for key in ["worker_setup_wall_s", "warmup_wall_s"]:
        if not math.isfinite(r[key]) or r[key] < 0:
            raise ValueError("Invalid setup/warmup time")
    if len(r["warmup_energies"]) != b.WARMUPS or not all(math.isfinite(v) for v in r["warmup_energies"]):
        raise ValueError("Invalid warmup energies")
    times, phase = r["evaluation_times_s"], r["evaluation_phase_wall_s"]
    if not math.isfinite(phase) or phase <= 0 or any(not math.isfinite(t) or t <= 0 for t in times):
        raise ValueError("Invalid phase/call times")
    for key, value in [("energy_evaluation_total_s",sum(times)), ("average_energy_evaluation_time_s",statistics.mean(times)),
                       ("phase_seconds_per_evaluation",phase/b.EVALUATIONS)]:
        if not math.isclose(r[key], value, rel_tol=1e-10):
            raise ValueError("Timing normalization mismatch")
    if sum(times) > phase*(1+1e-9):
        raise ValueError("Calls exceed full phase")
    groups = gpu_groups(w, job["gpus"])
    previous_end = 0
    for index, rows in enumerate(r["block_records"]):
        start = r["evaluation_start_offsets_s"][index]
        if not math.isfinite(start) or start < previous_end-1e-9 or start+times[index] > phase*(1+1e-9):
            raise ValueError("Overlapping/out-of-phase protein evaluations")
        previous_end = start+times[index]
        if [x["block"] for x in rows] != list(range(len(w["blocks"]))):
            raise ValueError("Missing/duplicate partition in protein energy")
        if not math.isclose(sum(x["energy"] for x in rows), r["energies"][index], rel_tol=1e-12, abs_tol=1e-9):
            raise ValueError("Protein energy does not sum its partitions")
        for row in rows:
            if (row["gpu_group"] not in groups or not math.isfinite(row["energy"])
                    or (len(groups) == len(w["blocks"]) and row["gpu_group"] != groups[row["block"]])
                    or not math.isfinite(row["elapsed_s"]) or row["elapsed_s"] <= 0
                    or not math.isfinite(row["start_offset_s"]) or row["start_offset_s"] < 0
                    or row["start_offset_s"]+row["elapsed_s"] > times[index]*(1+1e-8)
                    or row["parameters_sha256"] != b.digest(w["blocks"][row["block"]]["parameters"][index])):
                raise ValueError("Invalid partition call/timing/parameters")
        for i, left in enumerate(rows):
            for right in rows[i+1:]:
                if set(left["gpu_group"]) & set(right["gpu_group"]):
                    if max(left["start_offset_s"],right["start_offset_s"]) < min(
                            left["start_offset_s"]+left["elapsed_s"],right["start_offset_s"]+right["elapsed_s"])-1e-9:
                        raise ValueError("Partition calls share a GPU concurrently")
    if job["kind"] == "sample":
        if b.file_digest(job["reference_path"]) != job["reference_sha256"]:
            raise ValueError("Reference content changed")
        reference = b.read_json(job["reference_path"])["energies"]
        errors = [x-y for x,y in zip(r["energies"],reference)]
        if (r["reference_energies"] != reference or r["energy_errors"] != errors
                or not math.isclose(r["energy_rmse"],math.sqrt(statistics.mean(e*e for e in errors)),rel_tol=1e-12,abs_tol=1e-12)
                or not math.isclose(r["mean_energy_error"],statistics.mean(errors),rel_tol=1e-12,abs_tol=1e-12)
                or r["shots_per_gpu"] != [[b.shot_counts(job["shots"],len(x["gpu_group"])) for x in row] for row in r["block_records"]]
                or r["aggregate_shots_per_block"] != job["shots"]
                or r["parallel_mode"] != "blocks_then_backend_shots"):
            raise ValueError("Incorrect partition shot budget or reference errors")


def backend_trace(log, gpus, w, result):
    expected = set()
    for rows in result["block_records"]:
        for r in rows:
            group = r["gpu_group"]
            if len(group) > 1:
                term_count = w["blocks"][r["block"]]["term_count"]
                counts = [result["shots"]//len(group)+int(i < result["shots"]%len(group)) for i in range(len(group))]
                expected.update((device, shots, term_count) for device, shots in zip(group, counts))
    observed = {tuple(map(int, match)) for match in re.findall(
        r"worker \d+: CUDA device (\d+), (\d+) shots, (\d+) shared terms", log)}
    if expected != observed:
        raise ValueError(f"Native partition shot allocation mismatch: {observed} != {expected}")
    return dict(evidence="native multi-GPU block shot traces; single-GPU groups verified by explicit QPU assignment",
                workers=[list(x) for x in sorted(observed)])
