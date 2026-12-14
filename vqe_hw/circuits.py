"""Qiskit versions of the fixed and adaptive SIEVE circuits."""
from typing import Optional, Sequence, Tuple

from qiskit import QuantumCircuit


def pairs_for_pattern(n: int, entanglement: str):
    """efficientsu2.pairs_for_pattern for the patterns the campaigns use."""
    if entanglement == 'linear':
        return [(i, i + 1) for i in range(n - 1)]
    if entanglement == 'reverse_linear':
        return [(i, i + 1) for i in range(n - 2, -1, -1)]
    raise ValueError(f'Unsupported entanglement {entanglement!r}')


def _rotation(qc, gate: str, theta: float, q: int):
    if gate == 'ry':
        qc.ry(theta, q)
    elif gate == 'rz':
        qc.rz(theta, q)
    elif gate == 'rx':
        qc.rx(theta, q)
    else:
        raise ValueError(f'Unsupported SU(2) gate {gate!r}')


def efficient_su2(n: int, params: Sequence[float], *, reps: int, entanglement: str,
                  su2_gates=('ry', 'rz'), param_order: Optional[Sequence] = None) -> QuantumCircuit:
    """(rotations -> CX layer) x reps, then the final rotation layer; |0>^n reference.

    param_order entries are (name, qubit, layer, gate_index) in kernel argument order, exactly as the
    GPU saves them; without it the default order (layer, qubit, gate) is used.
    """
    if param_order is None:
        param_order = [(None, q, layer, g) for layer in range(reps + 1)
                       for q in range(n) for g in range(len(su2_gates))]
    if len(param_order) != len(params):
        raise ValueError(f'{len(params)} parameters for {len(param_order)} rotations')
    qc = QuantumCircuit(n)
    by_layer = {}
    for index, (_name, q, layer, g) in enumerate(param_order):
        by_layer.setdefault(int(layer), []).append((index, int(q), int(g)))
    pairs = pairs_for_pattern(n, entanglement)
    for layer in range(reps + 1):
        for index, q, g in by_layer.get(layer, []):
            _rotation(qc, su2_gates[g], float(params[index]), q)
        if layer < reps:
            for c, t in pairs:
                qc.cx(c, t)
    if sum(len(v) for v in by_layer.values()) != len(params) or set(by_layer) - set(range(reps + 1)):
        raise ValueError('Parameter order does not match reps')
    return qc


def adapt_unitary(n: int, params: Sequence[float], operations):
    """|+>^n followed by ADAPT operators ry/rz/rzz."""
    if len(params) != len(operations):
        raise ValueError(f'{len(params)} parameters for {len(operations)} ADAPT operators')
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
    for theta, (gate, a, b) in zip(params, operations):
        if gate == 'ry':
            qc.ry(float(theta), int(a))
        elif gate == 'rz':
            qc.rz(float(theta), int(a))
        elif gate == 'rzz' and b is not None:
            qc.cx(int(a), int(b))
            qc.rz(float(theta), int(b))
            qc.cx(int(a), int(b))
        else:
            raise ValueError(f'Unsupported ADAPT operator {(gate, a, b)}')
    return qc


def embed(n: int, parts):
    """Place (qubits, circuit) parts on one n-qubit register (product of disjoint blocks)."""
    qc = QuantumCircuit(n)
    for qubits, part in parts:
        qc.compose(part, qubits=list(qubits), inplace=True)
    return qc
