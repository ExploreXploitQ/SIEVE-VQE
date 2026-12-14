"""Exact (shot-free) Z moments of a circuit: statevector + Walsh-Hadamard for small widths,
Aer matrix-product-state expectation values for large widths. Used to check that a rebuilt state
reproduces the energy the GPU recorded."""
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np

STATEVECTOR_MAX = 24


class _Recorder:
    def __init__(self):
        self.supports = set()

    def __call__(self, support):
        self.supports.add(tuple(support))
        return 0.0


def required_supports(spec) -> list:
    """Run the strategy's combiner once to learn which Z strings each experiment needs."""
    recorders = [_Recorder() for _ in spec.experiments]
    spec.combine(recorders)
    return [sorted(r.supports) for r in recorders]


def _walsh_moments(circuit) -> np.ndarray:
    from qiskit.quantum_info import Statevector
    p = np.abs(Statevector(circuit).data) ** 2
    w = circuit.num_qubits
    a = p.reshape((2,) * w) if w else p
    for axis in range(w):
        x0, x1 = np.take(a, 0, axis=axis), np.take(a, 1, axis=axis)
        a = np.stack((x0 + x1, x0 - x1), axis=axis)
    return a.reshape(-1)        # F[mask] = <Z_mask>, mask bit q = qubit q


class ExactMoments:
    def __init__(self, circuit, supports: Iterable[Sequence[int]]):
        supports = [tuple(s) for s in supports]
        self.values: Dict[Tuple[int, ...], float] = {(): 1.0}
        w = circuit.num_qubits
        if w <= STATEVECTOR_MAX:
            F = _walsh_moments(circuit)
            for s in supports:
                self.values[s] = float(F[sum(1 << q for q in s)])
        else:
            self.values.update(mps_moments(circuit, [s for s in supports if s]))

    def __call__(self, support):
        return self.values[tuple(support)]


def mps_tensors(circuit):
    """Exact MPS of the circuit's state from Aer (no truncation): per-site A[s] = Gamma[s] @ diag(lambda)."""
    from qiskit_aer import AerSimulator
    qc = circuit.copy()
    qc.save_matrix_product_state(label='mps')
    gammas, lambdas = AerSimulator(method='matrix_product_state').run(qc).result().data()['mps']
    sites = []
    for q, (g0, g1) in enumerate(gammas):
        lam = np.asarray(lambdas[q]) if q < len(lambdas) else np.ones(1)
        sites.append((np.asarray(g0) * lam[None, :], np.asarray(g1) * lam[None, :]))
    return sites


def mps_moments(circuit, supports):
    """<Z_S> for many diagonal strings from one MPS snapshot (left-to-right transfer matrices)."""
    sites = mps_tensors(circuit)
    n = len(sites)
    # Transfer for identity on a site: T_I(L) = sum_s A_s^H L A_s ; for Z: A_0^H L A_0 - A_1^H L A_1.
    out = {}
    for s in supports:
        zset = set(s)
        L = np.ones((1, 1), dtype=complex)
        for q in range(n):
            a0, a1 = sites[q]
            t0 = a0.conj().T @ L @ a0
            t1 = a1.conj().T @ L @ a1
            L = t0 - t1 if q in zset else t0 + t1
        out[tuple(s)] = float(np.real(L[0, 0]))
    return out


def exact_energy_of_state(circuit, hamiltonian) -> float:
    """<psi|H|psi> of a whole-register circuit, computed directly (independent of the combiner)."""
    if circuit.num_qubits <= STATEVECTOR_MAX:
        F = _walsh_moments(circuit)
        return float(sum(c * F[sum(1 << q for q in s)] for c, s in zip(hamiltonian.coefficients, hamiltonian.supports)))
    # One exact MPS snapshot, then every Z string contracted in numpy (Aer's own expectation-value
    # routine is far slower for thousands of terms on states with long-range entanglement).
    m = mps_moments(circuit, [s for s in hamiltonian.supports if s])
    return float(sum(c * (m[s] if s else 1.0) for c, s in zip(hamiltonian.coefficients, hamiltonian.supports)))


def exact_strategy_energy(spec) -> float:
    """The strategy's own energy formula evaluated with exact moments of its experiment circuits."""
    needed = required_supports(spec)
    oracles = [ExactMoments(e.circuit, s) for e, s in zip(spec.experiments, needed)]
    return spec.combine(oracles)
