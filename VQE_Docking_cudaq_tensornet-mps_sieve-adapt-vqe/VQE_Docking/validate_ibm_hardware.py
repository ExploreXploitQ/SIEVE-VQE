"""Offline tests only: ../.venv_ibm/bin/python validate_ibm_hardware.py."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

from ibm_hardware.circuits import (PATTERNS, adapt_ansatz, fixed_ansatz,
    gradient_observable, lossless_blocks, stitch_samples)
from ibm_hardware.runtime import RuntimeMeasurements, measurement_groups
from ibm_hardware.solver import optimize, solve_adapt
from ibm_hardware.cli import parser, run


def decomposition_checks():
    h = SparsePauliOp.from_list([("IIIII", 2), ("IIZIX", 0.3), ("IZIYI", -0.7), ("ZIIII", 1.1)])
    blocks, local = lossless_blocks(h, 156)
    assert blocks == [[0, 2], [1, 3], [4]]
    restored = []
    for block, local_h in zip(blocks, local):
        for label, coeff in local_h.to_list():
            full = ["I"] * 5
            for i, q in enumerate(block):
                full[4 - q] = label[-1 - i]
            restored.append(("".join(full), coeff))
    np.testing.assert_allclose(SparsePauliOp.from_list(restored).to_matrix(), h.to_matrix())
    try:
        lossless_blocks(SparsePauliOp.from_list([("ZZZ", 1)]), 2)
    except ValueError:
        pass
    else:
        raise AssertionError("Oversized connected component was silently split")
    assert stitch_samples(blocks, [["10"] * 10, ["01"] * 10, ["1"] * 10], 5) == ["10110"] * 10
    assert len(measurement_groups(["XI", "IX", "ZZ"])) == 2
    print("PASS lossless partition, noncontiguous sample assembly, capacity check")


def reference_fixed(n, reps, pattern, params):
    circuit = QuantumCircuit(n)
    i = 0
    for layer in range(reps + 1):
        for q in range(n):
            circuit.ry(float(params[i]), q)
            circuit.rz(float(params[i + 1]), q)
            i += 2
        if layer == reps or n < 2:
            continue
        links = [(q, q + 1) for q in range(n - 1)]
        if pattern == "reverse_linear":
            links = links[::-1]
        if pattern == "circular":
            links += [(n - 1, 0)]
        if pattern == "sca":
            shift = layer % n
            if shift % 2 == 0:
                links = ([(q, q + 1) for q in range(shift - 1, -1, -1)] + [(n - 1, 0)]
                         + [(q - 1, q) for q in range(n - 1, shift, -1)])
            else:
                links = ([(q + 1, q) for q in range(n - shift - 1, n - 1)] + [(0, n - 1)]
                         + [(q + 1, q) for q in range(n - shift - 1)])
        for a, b in links:
            circuit.cx(a, b)
    return circuit


def stopping_check(engine):
    records = []

    def measured(circuit, x, *args, **kwargs):
        return np.array([99.0 if x[0] == 2 else 100 - 10 * x[0]])

    def minimize(fun, x0, callback, **kwargs):
        fun(x0)
        for value in (1.0, 1.05):
            x = x0.copy(); x[0] = value
            energy = fun(x)
            rejected = x0.copy(); rejected[0] = 2
            fun(rejected)
            callback(SimpleNamespace(x=x, fun=energy))
        raise AssertionError("Missing immediate stop at improvement 0.5 < 1")

    with patch("ibm_hardware.solver.minimize", minimize), \
         patch.object(engine, "expectations", measured), \
         patch.object(engine, "iteration", lambda **record: records.append(record)):
        result = optimize(engine, fixed_ansatz(2, 0), SparsePauliOp("ZI"), np.zeros(4),
                          block=99, max_evals=100, energy_tol=1)
    assert result["energy"] == 89.5
    assert result["stop_reason"] == "energy_improvement_below_threshold"
    assert [r["status"] for r in records] == ["accepted", "early_stop"]
    print("PASS immediate stopping on accepted optimizer steps, with no patience/window")


def main():
    decomposition_checks()
    backend = FakeMarrakesh()
    assert backend.num_qubits == 156
    rng = np.random.default_rng(4)
    h = SparsePauliOp.from_list([("IZ", .7), ("ZX", -.4), ("YX", .2), ("II", 1.3)])
    with tempfile.TemporaryDirectory(prefix="ibm-hardware-tests-") as directory:
        sampler = SamplerV2(mode=AerSimulator(method="matrix_product_state", seed_simulator=23,
                                              max_parallel_threads=1))
        engine = RuntimeMeasurements(backend, Path(directory) / "measurements", sampler=sampler,
                                     shots=16000, max_pubs=2)
        try:
            stopping_check(engine)
            errors = []
            for pattern in PATTERNS:
                circuit = fixed_ansatz(2, 3, pattern)
                theta = rng.uniform(-2, 2, circuit.num_parameters)
                state = Statevector.from_instruction(circuit.assign_parameters(theta))
                reference = Statevector.from_instruction(reference_fixed(2, 3, pattern, theta))
                np.testing.assert_allclose(abs(state.inner(reference)), 1, atol=1e-12)
                result = engine.expectations(circuit, theta, [h], block=0)[0]
                expected = float(state.expectation_value(h).real)
                errors.append(abs(result - expected))
                assert abs(result - expected) < .04, (pattern, result, expected)
                entry = engine.prepare(circuit, "ZZ")
                assert entry["circuit"].num_clbits == 2
                assert entry["circuit"].num_qubits == 156
            # Exact known result after nontrivial physical layout/routing.
            logical = QuantumCircuit(3)
            logical.x(0)
            logical.x(2)
            assert set(engine.readout(logical, [], block=1)) == {"101"}
            ops = [("ry", 0, None), ("rzz", 0, 1), ("rz", 1, None)]
            theta = np.array([.3, -.7, .5])
            circuit = adapt_ansatz(2, ops)
            candidates = [("ry", 0, None), ("rz", 0, None), ("rzz", 0, 1)]
            observables = [gradient_observable(h, op) for op in candidates]
            gradients = engine.expectations(circuit, theta, observables, phase="adapt_gradients", block=0)
            for op, observable, measured in zip(candidates, observables, gradients):
                plus = Statevector.from_instruction(adapt_ansatz(2, ops + [op]).assign_parameters([*theta, 1e-5]))
                minus = Statevector.from_instruction(adapt_ansatz(2, ops + [op]).assign_parameters([*theta, -1e-5]))
                derivative = float((plus.expectation_value(h).real - minus.expectation_value(h).real) / 2e-5)
                exact = Statevector.from_instruction(circuit.assign_parameters(theta)).expectation_value(observable).real
                np.testing.assert_allclose(exact, derivative, atol=1e-8)
                assert abs(measured - derivative) < .05
            # Objective budgets are real call limits, even when COBYLA expands
            # its internal minimum budget to initialize the simplex.
            count = engine.evaluations
            optimized = optimize(engine, fixed_ansatz(2, 0), SparsePauliOp("ZI"), np.zeros(4),
                                 block=2, max_evals=3)
            assert engine.evaluations - count <= 3
            assert len(optimized["trace"]) <= 3
            adapt = solve_adapt(engine, SparsePauliOp.from_list([("IZ", -1), ("ZI", .3)]),
                                block=3, max_steps=1, max_evals=4)
            assert adapt["active_pool_size"] == 2
            assert adapt["ops"] and all(op[0] == "ry" for op in adapt["ops"])
            # A 97-qubit circuit can compile for Heron without simulating it.
            entry = engine.prepare(fixed_ansatz(97, 1, "linear"), "Z" * 97)
            assert entry["circuit"].num_clbits == 97
            assert max(entry["layout"]) < 156
            before = engine.jobs
            engine.max_jobs = before
            try:
                engine.readout(logical, [], block=1)
            except RuntimeError:
                pass
            else:
                raise AssertionError("Job limit not enforced")
            assert engine.jobs == before
            print("PASS 156-qubit ISA compilation, all patterns, X/Y/Z energies, gradients, budgets, 97-qubit compilation")
        finally:
            engine.close()
        jobs = [json.loads(line) for line in (Path(directory) / "measurements/jobs.jsonl").read_text().splitlines()]
        assert any(j["status"] == "completed" for j in jobs)
        assert all(sum(counts.values()) == j["shots_per_basis"] for j in jobs if j["status"] == "completed" for counts in j["counts"])
        assert all(j["duration_s"] >= 0 for j in jobs if j["status"] == "completed")

        # Hardware-like noisy local execution through Runtime on the actual
        # 156-qubit fake backend, including protein decoding and XYZ export.
        for algorithm in ("sieve-vqe", "sieve-adapt-vqe"):
            output = Path(directory) / algorithm
            args = parser().parse_args(["--algorithm", algorithm, "--mode", "fake", "--sequence", "VKDRS",
                "--patterns", "linear", "--reps", "1", "--max-evals", "2", "--adapt-steps", "1",
                "--output", str(output)])
            # A local test must never connect to a real account.
            with patch("ibm_hardware.cli.QiskitRuntimeService", side_effect=AssertionError("Remote account connection")):
                run(args)
            pattern = "linear" if algorithm == "sieve-vqe" else "adapt"
            summary = json.loads((output / pattern / "summary.json").read_text())
            assert summary["execution_mode"] == "fake" and summary["shots"] == 1000
            assert summary["crossing_terms"] == 0
            assert any((output / pattern / "Structures").glob("*.xyz"))
        report = dict(status="passed", hardware_jobs_submitted=0, target="FakeMarrakesh (156 qubits)",
            maximum_sampled_energy_error=max(errors), tests=["lossless decomposition", "parameter mapping",
                "all four patterns", "Pauli measurements", "ADAPT gradients", "job/evaluation budgets",
                "97-qubit compile-only", "both noisy local protein pipelines", "XYZ export"])
    Path("validation_ibm_hardware.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS IBM hardware adapter offline validation; no real QPU jobs submitted")


if __name__ == "__main__":
    main()
