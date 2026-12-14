"""Measured Pauli expectations through IBM Runtime SamplerV2.

Diagonal protein objectives need one computational-basis measurement circuit.
ADAPT gradients use additional X/Y measurement bases. All basis rotations and
logical measurements are attached BEFORE routing, preserving classical bit order.
"""
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from qiskit import qpy
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2


def json_write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def parity(word, label):
    return -1.0 if sum(bit == "1" and p != "I" for bit, p in zip(word, label)) % 2 else 1.0


def measurement_groups(labels):
    """Deterministic qubit-wise commuting groups; identity needs no shots."""
    groups = []
    for label in sorted(set(labels), key=lambda s: (-sum(p != "I" for p in s), s)):
        if set(label) <= {"I"}:
            continue
        for group in groups:
            if all(a == "I" or b == "I" or a == b for a, b in zip(group["basis"], label)):
                group["basis"] = "".join(b if a == "I" else a for a, b in zip(group["basis"], label))
                group["labels"].append(label)
                break
        else:
            groups.append(dict(basis=label, labels=[label]))
    return groups


class RuntimeMeasurements:
    def __init__(self, backend, directory, *, mode=None, shots=1000, seed=0,
                 max_jobs=None, max_pubs=32, optimization_level=2, sampler=None):
        self.backend = backend
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "circuits").mkdir(exist_ok=True)
        self.shots, self.seed = int(shots), int(seed)
        if self.shots <= 0 or max_pubs <= 0:
            raise ValueError("shots and max_pubs must be positive")
        self.max_jobs, self.max_pubs = max_jobs, max_pubs
        # Disable optional twirling/DD: shots are explicit per measurement basis.
        self.sampler = sampler or SamplerV2(mode=mode if mode is not None else backend,
            options={"default_shots": self.shots,
                     "twirling": {"enable_gates": False, "enable_measure": False},
                     "dynamical_decoupling": {"enable": False}})
        self.pm = generate_preset_pass_manager(backend=backend,
                    optimization_level=optimization_level, seed_transpiler=self.seed)
        self.jobs = 0
        self.submitted_shots = 0
        self.evaluations = 0
        self.evaluation_seconds = 0.0
        self._cache, self._references = {}, {}
        self._next_circuit_id = 0
        self.started = time.perf_counter()
        self._jobs_file = (self.directory / "jobs.jsonl").open("a", buffering=1)
        self._eval_file = (self.directory / "energy_evaluations.jsonl").open("a", buffering=1)
        self._iteration_file = (self.directory / "iterations.jsonl").open("a", buffering=1)

    def close(self):
        for handle in (self._jobs_file, self._eval_file, self._iteration_file):
            handle.close()

    def clear_cache(self):
        self._cache.clear()
        self._references.clear()

    def prepare(self, circuit, basis):
        if circuit.num_qubits > self.backend.num_qubits:
            raise ValueError("Circuit exceeds backend capacity")
        if len(basis) != circuit.num_qubits:
            raise ValueError("Measurement basis width mismatch")
        key = (id(circuit), basis)
        if key in self._cache:
            return self._cache[key]
        if id(circuit) not in self._references:
            self._next_circuit_id += 1
            self._references[id(circuit)] = (circuit, self._next_circuit_id)
            with (self.directory / "circuits" / f"logical_{self._next_circuit_id}.qpy").open("wb") as handle:
                qpy.dump(circuit, handle)
        identifier = self._references[id(circuit)][1]
        measured = circuit.copy()
        for q, axis in enumerate(basis[::-1]):
            if axis == "X":
                measured.h(q)
            elif axis == "Y":
                measured.sdg(q)
                measured.h(q)
        measured.measure_all()
        isa = self.pm.run(measured)
        positions = {param: i for i, param in enumerate(circuit.parameters)}
        parameter_indices = [positions[p] for p in isa.parameters]
        filename = f"circuits/isa_{identifier}_{basis}.qpy"
        with (self.directory / filename).open("wb") as handle:
            qpy.dump(isa, handle)
        entry = dict(circuit=isa, indices=parameter_indices, file=filename,
                     basis=basis, depth=isa.depth(), logical_qubits=circuit.num_qubits,
                     layout=isa.layout.final_index_layout(),
                     two_qubit_gates=sum(len(inst.qubits) == 2 for inst in isa.data))
        self._cache[key] = entry
        return entry

    def _sample(self, entries, params, *, shots, phase, block):
        output = []
        params = np.asarray(params, dtype=float)
        for offset in range(0, len(entries), self.max_pubs):
            if self.max_jobs is not None and self.jobs >= self.max_jobs:
                raise RuntimeError(f"Configured --max-jobs={self.max_jobs} reached; no further job submitted")
            batch = entries[offset:offset + self.max_pubs]
            pubs = [(e["circuit"], [float(params[i]) for i in e["indices"]])
                    if e["indices"] else e["circuit"] for e in batch]
            start = time.perf_counter()
            job = self.sampler.run(pubs, shots=shots)
            self.jobs += 1
            self.submitted_shots += shots * len(pubs)
            record = dict(job_id=job.job_id(), phase=phase, block=block,
                shots_per_basis=shots, pub_count=len(pubs), start_offset_s=start - self.started,
                circuits=[{k: v for k, v in e.items() if k not in ("circuit", "indices")} for e in batch],
                parameters=params.tolist(), status="submitted")
            self._jobs_file.write(json.dumps(record) + "\n")
            try:
                results = job.result()
                if len(results) != len(batch):
                    raise RuntimeError("Runtime returned the wrong number of PUB results")
                counts = []
                for result in results:
                    bits = result.data.meas.get_bitstrings()
                    if len(bits) != shots:
                        raise RuntimeError(f"Expected {shots} shots, received {len(bits)}")
                    output.append(bits)
                    counts.append(dict(Counter(bits)))
                record.update(status="completed", duration_s=time.perf_counter() - start,
                              counts=counts, metadata=[r.metadata for r in results])
                self._jobs_file.write(json.dumps(record, default=str) + "\n")
            except BaseException as exc:
                record.update(status="interrupted_or_failed", error_type=type(exc).__name__,
                              duration_s=time.perf_counter() - start)
                self._jobs_file.write(json.dumps(record, default=str) + "\n")
                raise
        return output

    def expectations(self, circuit, params, observables, *, phase="energy", block=None, shots=None):
        start, jobs_before = time.perf_counter(), self.jobs
        shots = self.shots if shots is None else int(shots)
        if shots <= 0 or len(params) != circuit.num_parameters:
            raise ValueError("Positive shots and one value per circuit parameter are required")
        terms = [h.simplify(atol=0, rtol=0).to_list() for h in observables]
        if any(h.num_qubits != circuit.num_qubits for h in observables):
            raise ValueError("Observable/circuit width mismatch")
        if any(abs(c.imag) > 1e-10 for t in terms for _, c in t):
            raise ValueError("Observable must be Hermitian")
        groups = measurement_groups([label for t in terms for label, c in t if c != 0])
        entries = [self.prepare(circuit, g["basis"]) for g in groups]
        samples = self._sample(entries, params, shots=shots, phase=phase, block=block)
        means = [sum(float(c.real) for label, c in t if set(label) <= {"I"}) for t in terms]
        variances = [0.0] * len(terms)
        for group, words in zip(groups, samples):
            labels = set(group["labels"])
            for i, t in enumerate(terms):
                selected = [(p, float(c.real)) for p, c in t if p in labels and c != 0]
                if not selected:
                    continue
                values = np.array([sum(c * parity(word, p) for p, c in selected) for word in words])
                means[i] += float(values.mean())
                # Retain within-basis covariance instead of treating terms as independent.
                variances[i] += float(values.var(ddof=1) / shots) if shots > 1 else float("nan")
        duration = time.perf_counter() - start
        self.evaluations += 1
        self.evaluation_seconds += duration
        self._eval_file.write(json.dumps(dict(evaluation=self.evaluations, phase=phase,
            block=block, values=means, standard_errors=np.sqrt(variances).tolist(),
            shots_per_basis=shots, measurement_bases=len(groups), jobs=self.jobs - jobs_before,
            duration_s=duration, parameters=np.asarray(params).tolist())) + "\n")
        return np.asarray(means, dtype=float)

    def readout(self, circuit, params, *, block):
        entry = self.prepare(circuit, "Z" * circuit.num_qubits)
        return self._sample([entry], params, shots=self.shots, phase="final_readout", block=block)[0]

    def iteration(self, **record):
        self._iteration_file.write(json.dumps(record, default=str) + "\n")
