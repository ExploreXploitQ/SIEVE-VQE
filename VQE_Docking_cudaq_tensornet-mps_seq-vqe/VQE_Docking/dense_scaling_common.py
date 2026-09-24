"""Contracts and scheduling for dense-state benchmarks; no simulator imports."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
from datetime import datetime, timezone

EVALUATIONS = 10
WARMUPS = 3
REPS = 4
GPU_COUNTS = (1, 2, 4, 8)
GIB = 1024 ** 3
SCHEMA = "dense-protein-scaling-v1"


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, rows, fields):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def query_gpus(fields):
    p = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(fields),
                        "--format=csv,noheader,nounits"], text=True,
                       capture_output=True, check=True, timeout=20)
    return [dict(zip(fields, (v.strip() for v in row)))
            for row in csv.reader(p.stdout.splitlines()) if row]


def hardware(required):
    rows = query_gpus(["index", "uuid", "name", "memory.total", "memory.free",
                       "driver_version", "pci.bus_id"])
    lookup = {key: row for row in rows for key in (row["index"], row["uuid"])}
    tokens = (os.environ.get("VQE_DENSE_GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES")
              or "0,1,2,3,4,5,6,7").split(",")
    pool = [lookup[t.strip()] for t in reversed(tokens)]
    if len(pool) < required or len({r["uuid"] for r in pool}) != len(pool):
        raise ValueError("Not enough distinct GPUs; requested matrix is never silently reduced")
    pool = pool[:required]
    if len({(r["name"], r["memory.total"]) for r in pool}) != 1:
        raise ValueError("Use matching GPUs for scaling comparisons")
    return pool


def blocks(workload):
    if workload.get("partitioning"):
        return workload["blocks"]
    return [dict(workload, block=0, qubits=list(range(workload["num_qubits"])))]


def state_bytes(qubits, backend, precision):
    elements = 1 << (qubits * (2 if backend == "density_matrix" else 1))
    return elements * (16 if precision == "fp64" else 8)


def memory_requirement(qubits, backend, precision):
    raw = state_bytes(qubits, backend, precision)
    # Lower bound plus explicit headroom, not a guarantee about backend peak use.
    reserve = max(GIB, raw // 4) if backend == "density_matrix" else min(8*GIB, max(GIB, raw//8))
    return dict(qubits=qubits, raw_state_bytes=raw, workspace_reserve_bytes=reserve,
                required_bytes=raw + reserve)


def memory_decision(workload, backend, precision, pool):
    requirements = [dict(block=b["block"], **memory_requirement(b["num_qubits"], backend, precision))
                    for b in blocks(workload)]
    total = min(int(float(g["memory.total"])*1024**2) for g in pool)
    required = max(b["required_bytes"] for b in requirements)
    return dict(status="candidate" if required <= total else "skipped_memory",
                reason="Each full state must fit one GPU; mqpu does not pool memory",
                required_bytes=required, device_total_bytes=total, blocks=requirements)


def allocate_groups(workload, gpus):
    from fixed_partition_energy import gpu_groups
    return gpu_groups(dict(workload, blocks=blocks(workload)), gpus)


def split_counts(total, count):
    return [total // count + int(i < total % count) for i in range(count)]


def task_layout(block, group, mode, shots):
    """Disjoint term batches x disjoint shot shards; identity is added once.

    Density matrix uses 1000 shots PER TERM. Shots are shared within a term
    batch. Different Hamiltonian batches are independent measurements; their
    physical shot counts are recorded instead of calling them 1000 total shots.
    """
    indices = [i for i, (label, _) in enumerate(block["terms"]) if set(label) != {"I"}]
    constant = math.fsum(c for label, c in block["terms"] if set(label) == {"I"})
    if not indices:
        return constant, []
    g = len(group)
    if mode == "hamiltonian":
        h = min(g, len(indices))
        replicas = [1]*h
    elif mode == "shots":
        h = 1
        replicas = [min(g, shots)]
    elif mode == "hybrid":
        # With three GPUs, use two term batches with 2+1 shot workers.
        # This lets a three-GPU SIEVE group combine both forms of parallelism.
        h = min(len(indices), max(2, int(math.sqrt(g)))) if g >= 3 else 1
        replicas = split_counts(g, h)
    else:
        raise ValueError("Unknown parallel mode")
    batches = [indices[i::h] for i in range(h)]
    tasks = []
    offset = 0
    for batch, terms in enumerate(batches):
        s = replicas[batch]
        counts = split_counts(shots, s) if shots else [0]
        for shard, count in enumerate(counts):
            tasks.append(dict(qpu=group[offset+shard], batch=batch, shot_shard=shard,
                              term_indices=terms, shots=count,
                              weight=count/shots if shots else 1.0,
                              hamiltonian_batches=h, shot_shards=s))
        offset += s
    return constant, tasks


def aggregate(constant, tasks, energies):
    if len(tasks) != len(energies):
        raise ValueError("Missing shard energy")
    return math.fsum([constant] + [t["weight"]*e for t, e in zip(tasks, energies)])


def timing_metrics(records, times, phase):
    local = [b["elapsed_s"] for row in records for b in row]
    return dict(actual_evaluations=len(times), block_energy_evaluation_count=len(local),
                average_energy_evaluation_time_s=statistics.mean(local),
                block_energy_evaluation_total_s=math.fsum(local),
                whole_protein_average_energy_evaluation_time_s=statistics.mean(times),
                whole_protein_energy_evaluation_total_s=math.fsum(times),
                evaluation_phase_wall_s=phase, evaluation_times_s=times,
                timing_definition="Primary mean: sum of complete local block-call durations / local call count; "
                "SEQ has one block (full circuit). Whole-protein timers include block scheduling and aggregation.")


def validate_result(result, job, workload):
    if result["job_sha256"] != digest(job):
        raise ValueError("Job signature mismatch")
    if result["actual_evaluations"] != EVALUATIONS:
        raise ValueError("Expected exactly ten timed whole-protein evaluations")
    for key in ("energies", "evaluation_times_s", "block_records", "evaluation_start_offsets_s"):
        if len(result[key]) != EVALUATIONS:
            raise ValueError(f"Incomplete {key}")
    bs = blocks(workload)
    for key, value in dict(profile=job["profile"], backend=job["backend"], precision=job["precision"],
                           physical_gpus=job["gpus"], gpu_uuids=job["gpu_uuids"], shots=job["shots"],
                           parallel_mode=job["parallel_mode"], gate_noise=False, optimizer=None).items():
        if result.get(key) != value:
            raise ValueError(f"Result contract mismatch: {key}")
    groups = allocate_groups(workload, job["gpus"])
    if result["block_energy_evaluation_count"] != EVALUATIONS*len(bs):
        raise ValueError("Expected ten timed evaluations per block")
    for index, row in enumerate(result["block_records"]):
        if [b["block"] for b in row] != [b["block"] for b in bs]:
            raise ValueError("Missing or duplicate blocks")
        if not math.isclose(math.fsum(b["energy"] for b in row), result["energies"][index], abs_tol=1e-8):
            raise ValueError("Full energy is not the block energy sum")
        for b, data in zip(bs, row):
            valid_groups = [groups[b["block"]]] if len(groups) == len(bs) else groups
            if data["gpu_group"] not in valid_groups:
                raise ValueError("Unexpected block GPU allocation")
            if data["parameters_sha256"] != digest(b["parameters"][index]):
                raise ValueError("Parameters changed")
            constant, tasks = task_layout(b, data["gpu_group"], job["parallel_mode"], job["shots"])
            if tasks != data["tasks"]:
                raise ValueError("Hamiltonian/shot allocation changed")
            if job["backend"] == "statevector" and job["shots"]:
                if job["parallel_mode"] != "shots":
                    raise ValueError("Sampled statevector must use partition-first shot parallelism")
                details = data.get("shard_details", [])
                if len(details) != len(tasks) or any(d.get("physical_shots") != t["shots"]
                                                    for d, t in zip(details, tasks)):
                    raise ValueError("Statevector sampler did not execute the assigned shots")
                if tasks and sum(t["shots"] for t in tasks) != job["shots"]:
                    raise ValueError("Shared sample budget must remain fixed per partition")
            if not math.isclose(data["energy"], aggregate(constant, tasks, data["shard_energies"]), abs_tol=1e-8):
                raise ValueError("Shard energy aggregation failed")
            if not math.isfinite(data["elapsed_s"]) or data["elapsed_s"] <= 0:
                raise ValueError("Invalid block timing")
            if data["start_offset_s"] < 0 or data["start_offset_s"] + data["elapsed_s"] > result["evaluation_times_s"][index] + 1e-7:
                raise ValueError("Block timer is outside whole-protein call")
        for qpu in range(job["gpus"]):
            intervals = sorted((r["start_offset_s"], r["start_offset_s"]+r["elapsed_s"])
                               for r in row if qpu in r["gpu_group"])
            if any(after[0] < before[1]-1e-7 for before, after in zip(intervals, intervals[1:])):
                raise ValueError("Different blocks overlap on one GPU")
    times = result["evaluation_times_s"]
    if any(not math.isfinite(t) or t <= 0 for t in times) or any(not math.isfinite(e) for e in result["energies"]):
        raise ValueError("Invalid timing/energy")
    if math.fsum(times) > result["evaluation_phase_wall_s"] + 1e-7:
        raise ValueError("Calls exceed phase timer")
    metrics = timing_metrics(result["block_records"], times, result["evaluation_phase_wall_s"])
    for key in ("average_energy_evaluation_time_s", "block_energy_evaluation_total_s",
                "whole_protein_average_energy_evaluation_time_s", "whole_protein_energy_evaluation_total_s"):
        if not math.isclose(result[key], metrics[key], rel_tol=1e-12):
            raise ValueError(f"Wrong normalization: {key}")
