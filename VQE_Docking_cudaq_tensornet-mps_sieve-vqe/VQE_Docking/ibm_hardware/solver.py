"""Classical outer loops for measured block VQE and block ADAPT-VQE."""
import time

import numpy as np
from scipy.optimize import minimize

from .circuits import adapt_ansatz, fixed_ansatz, gradient_observable, operator_pool
from .runtime import json_write


class StopOptimization(Exception):
    pass


def optimize(engine, circuit, hamiltonian, initial, *, block, max_evals=100,
             energy_tol=1.0, checkpoint_info=None):
    """COBYLA with a strict objective-call budget and immediate step stopping."""
    if max_evals < 1 or energy_tol < 0:
        raise ValueError("max_evals must be >= 1 and energy_tol >= 0")
    initial = np.asarray(initial, dtype=float)
    best = [float("inf"), initial.copy()]
    cache, trace = {}, []
    previous = [None]
    reason = ["evaluation_budget"]
    interval = [time.perf_counter(), engine.evaluations, engine.evaluation_seconds]
    accepted = [0]

    def cost(x):
        key = np.asarray(x).tobytes()
        if key in cache:
            return cache[key]
        if len(trace) >= max_evals:
            raise StopOptimization()
        value = float(engine.expectations(circuit, x, [hamiltonian],
                                         phase="objective", block=block)[0])
        cache[key] = value
        trace.append(value)
        if previous[0] is None:
            previous[0] = value
        if value < best[0]:
            best[:] = [value, np.asarray(x).copy()]
            json_write(engine.directory / f"best_block_{block}.json",
                       dict(checkpoint_info or {}, energy=value, params=best[1].tolist(),
                            objective_evaluations=len(trace)))
        return value

    def record(value, status):
        now = time.perf_counter()
        engine.iteration(block=block, phase="local_optimizer", iteration=accepted[0],
            energy=value, status=status, duration_s=now - interval[0],
            energy_evaluation_count=engine.evaluations - interval[1],
            energy_evaluation_time_s=engine.evaluation_seconds - interval[2])
        interval[:] = [now, engine.evaluations, engine.evaluation_seconds]

    def callback(intermediate_result):
        # SciPy supplies the accepted point and its measured objective value.
        value = float(intermediate_result.fun)
        improvement = previous[0] - value
        previous[0] = value
        accepted[0] += 1
        stop = improvement < energy_tol
        record(value, "early_stop" if stop else "accepted")
        if stop:
            reason[0] = "energy_improvement_below_threshold"
            raise StopOptimization()

    cost(initial)
    constant = all(set(label) <= {"I"} or coeff == 0 for label, coeff in hamiltonian.to_list())
    if not circuit.num_parameters or constant:
        reason[0] = "constant_or_parameter_free"
    elif max_evals > 1:
        try:
            result = minimize(cost, initial, method="COBYLA", callback=callback,
                options={"maxiter": max(max_evals, len(initial) + 2), "tol": 1e-8})
            reason[0] = str(result.message)
        except StopOptimization:
            pass
    if engine.evaluations != interval[1]:
        record(None, "optimizer_exit")
    return dict(energy=best[0], params=best[1], trace=trace,
                accepted_iterations=accepted[0], stop_reason=reason[0])


def solve_fixed(engine, hamiltonian, *, block, pattern, reps=4, seed=0,
                max_evals=100, energy_tol=1.0):
    circuit = fixed_ansatz(hamiltonian.num_qubits, reps, pattern)
    initial = np.random.default_rng(seed + block).uniform(-np.pi, np.pi, circuit.num_parameters)
    result = optimize(engine, circuit, hamiltonian, initial, block=block,
                      max_evals=max_evals, energy_tol=energy_tol,
                      checkpoint_info=dict(pattern=pattern, reps=reps, num_qubits=hamiltonian.num_qubits))
    return dict(result, circuit=circuit, ops=None, pattern=pattern, reps=reps)


def solve_adapt(engine, hamiltonian, *, block, max_steps=10,
                max_evals=100, energy_tol=1.0, gradient_threshold=0.01):
    if max_steps < 0 or gradient_threshold < 0:
        raise ValueError("ADAPT limits and threshold must be nonnegative")
    n = hamiltonian.num_qubits
    pool = []
    # Algebraic zero pruning is valid on hardware and consumes no shots.
    diagonal = all(set(label) <= {"I", "Z"} or coeff == 0 for label, coeff in hamiltonian.to_list())
    candidates = [("ry", q, None) for q in range(n)] if diagonal else operator_pool(n)
    for op in candidates:
        observable = gradient_observable(hamiltonian, op)
        if np.any(observable.coeffs != 0):
            pool.append((op, observable))
    ops, params = [], np.array([], dtype=float)
    circuit = adapt_ansatz(n, ops)
    energy = float(engine.expectations(circuit, params, [hamiltonian], phase="initial", block=block)[0])
    trace, stages = [energy], []
    stop_reason = "adapt_step_limit"
    for step in range(max_steps):
        started = time.perf_counter()
        if not pool:
            stop_reason = "all_pool_operators_commute"
            break
        gradients = engine.expectations(circuit, params, [h for _, h in pool],
            phase="adapt_gradients", block=block, shots=2 * engine.shots)
        index = int(np.argmax(np.abs(gradients)))
        maximum = float(abs(gradients[index]))
        if maximum < gradient_threshold:
            stop_reason = "gradient_threshold"
            break
        selected = pool[index][0]
        previous_energy = energy
        old_circuit, old_ops, old_params = circuit, list(ops), params.copy()
        ops = ops + [selected]
        circuit = adapt_ansatz(n, ops)
        engine.clear_cache()
        result = optimize(engine, circuit, hamiltonian, np.append(params, 0.0),
            block=block, max_evals=max_evals, energy_tol=energy_tol,
            checkpoint_info=dict(ops=ops, num_qubits=n, adapt_step=step))
        energy, params = result["energy"], result["params"]
        trace.extend(result["trace"])
        # Never pair a previous energy with a different operator sequence.
        if previous_energy < energy:
            energy, circuit, ops, params = previous_energy, old_circuit, old_ops, old_params
        improvement = previous_energy - energy
        stages.append(dict(step=step, selected_op=selected, max_gradient=maximum,
            energy=energy, inner_stop_reason=result["stop_reason"],
            duration_s=time.perf_counter() - started))
        engine.iteration(block=block, phase="adapt_step", **stages[-1])
        json_write(engine.directory / f"best_block_{block}.json",
                   dict(energy=energy, params=params.tolist(), ops=ops, num_qubits=n))
        if improvement < energy_tol:
            stop_reason = "energy_improvement_below_threshold"
            break
    return dict(circuit=circuit, params=params, energy=energy, trace=trace,
                ops=ops, stages=stages, active_pool_size=len(pool), stop_reason=stop_reason)
