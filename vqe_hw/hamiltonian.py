"""Diagonal (I/Z) protein Hamiltonian as saved by the GPU runs, and energies from Z moments.

Conventions (same as the GPU code): labels are Qiskit strings, so label[n-1-q] is the Pauli on
logical qubit q. Circuit qubit q is logical qubit q. Count bitstrings are Qiskit order
(bitstring[-1-q] is qubit q).
"""
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class DiagonalHamiltonian:
    num_qubits: int
    coefficients: np.ndarray          # (T,) real
    supports: List[Tuple[int, ...]]   # logical qubits with Z, per term (() = constant)

    @classmethod
    def load(cls, path) -> 'DiagonalHamiltonian':
        terms = json.loads(Path(path).read_text())
        n = len(terms[0][0])
        coefficients, supports = [], []
        for label, real, imag in terms:
            if len(label) != n:
                raise ValueError('Inconsistent Pauli label lengths')
            if set(label) - {'I', 'Z'}:
                raise ValueError(f'Non-diagonal term {label}: Z-basis readout would not give the energy')
            if abs(imag) > 1e-9 * max(1.0, abs(real)):
                raise ValueError(f'Complex coefficient on {label}')
            coefficients.append(float(real))
            supports.append(tuple(q for q in range(n) if label[n - 1 - q] == 'Z'))
        return cls(n, np.asarray(coefficients), supports)

    def sparse_pauli_op(self):
        from qiskit.quantum_info import SparsePauliOp
        labels = []
        for support in self.supports:
            chars = ['I'] * self.num_qubits
            for q in support:
                chars[self.num_qubits - 1 - q] = 'Z'
            labels.append(''.join(chars))
        return SparsePauliOp(labels, self.coefficients)

    def energy(self, moment) -> float:
        """sum_t c_t <Z_{S_t}> for a moment oracle support -> value."""
        return float(sum(c * moment(s) for c, s in zip(self.coefficients, self.supports)))


class CountsMoments:
    """Empirical Z moments of measured bitstrings on `width` qubits (local indices)."""

    def __init__(self, counts: Dict[str, int], width: int):
        self.width = width
        keys = list(counts)
        self.weights = np.asarray([counts[k] for k in keys], dtype=float)
        self.shots = float(self.weights.sum())
        if self.shots <= 0:
            raise ValueError('No counts')
        # bits[u, q] = value of local qubit q in outcome u
        self.bits = np.asarray([[int(k[width - 1 - q]) for q in range(width)] for k in keys], dtype=np.int8)
        self._cache = {}

    def __call__(self, support: Sequence[int]) -> float:
        support = tuple(support)
        if not support:
            return 1.0
        if support not in self._cache:
            parity = self.bits[:, list(support)].sum(axis=1) & 1
            self._cache[support] = float(np.dot(self.weights, 1 - 2 * parity) / self.shots)
        return self._cache[support]


def product_moment(blocks: Sequence[Sequence[int]], block_moments) -> callable:
    """Moment oracle for a product state: <Z_S> = prod_b <Z_{S cap b}>_b (local indices per block)."""
    where = {q: (b, i) for b, block in enumerate(blocks) for i, q in enumerate(block)}

    def moment(support):
        local: Dict[int, List[int]] = {}
        for q in support:
            b, i = where[q]
            local.setdefault(b, []).append(i)
        value = 1.0
        for b, s in local.items():
            value *= block_moments[b](tuple(s))
        return value
    return moment
