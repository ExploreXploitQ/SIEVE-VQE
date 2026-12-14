"""Logical circuits and exact, zero-cut Hamiltonian decomposition."""
from itertools import combinations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp

PATTERNS = ("linear", "reverse_linear", "circular", "sca")


def pairs(n, layer, pattern):
    if pattern not in PATTERNS:
        raise ValueError(f"Unknown entanglement pattern: {pattern}")
    if n < 2:
        return []
    chain = [(i, i + 1) for i in range(n - 1)]
    if pattern == "linear":
        return chain
    if pattern == "reverse_linear":
        return chain[::-1]
    if pattern == "circular":
        return chain + [(n - 1, 0)]
    offset = layer % n
    if offset % 2 == 0:
        return ([(i, i + 1) for i in reversed(range(offset))] + [(n - 1, 0)]
                + [(i - 1, i) for i in reversed(range(offset + 1, n))])
    return ([(i + 1, i) for i in range(n - offset - 1, n - 1)] + [(0, n - 1)]
            + [(i + 1, i) for i in range(n - offset - 1)])


def fixed_ansatz(n, reps=4, pattern="linear"):
    """Match the CUDA-Q layer/qubit/Ry,Rz parameter and CNOT ordering."""
    circuit = QuantumCircuit(n)
    theta = ParameterVector("theta", 2 * n * (reps + 1))
    index = 0
    for layer in range(reps + 1):
        for q in range(n):
            circuit.ry(theta[index], q)
            circuit.rz(theta[index + 1], q)
            index += 2
        if layer < reps:
            for a, b in pairs(n, layer, pattern):
                circuit.cx(a, b)
    return circuit


def adapt_ansatz(n, ops):
    circuit = QuantumCircuit(n)
    circuit.h(range(n))
    theta = ParameterVector("theta", len(ops))
    for index, (name, a, b) in enumerate(ops):
        if name == "ry":
            circuit.ry(theta[index], a)
        elif name == "rz":
            circuit.rz(theta[index], a)
        elif name == "rzz":
            circuit.cx(a, b)
            circuit.rz(theta[index], b)
            circuit.cx(a, b)
        else:
            raise ValueError(name)
    return circuit


def gradient_observable(hamiltonian, op):
    name, a, b = op
    label = ["I"] * hamiltonian.num_qubits
    label[a] = "Y" if name == "ry" else "Z"
    if b is not None:
        label[b] = "Z"
    generator = SparsePauliOp("".join(label[::-1]))
    return (0.5j * (generator @ hamiltonian - hamiltonian @ generator)).simplify(atol=0, rtol=0)


def operator_pool(n):
    return ([(name, q, None) for q in range(n) for name in ("ry", "rz")]
            + [("rzz", a, b) for a, b in combinations(range(n), 2)])


def lossless_blocks(hamiltonian, capacity):
    """Smallest disjoint independent blocks: connected Pauli-support components.

    Forced size-limited graph cuts would discard interactions. Fail before any
    hardware submission when an exact component cannot fit the selected device.
    """
    hamiltonian = hamiltonian.simplify(atol=0, rtol=0)
    n = hamiltonian.num_qubits
    if np.any(np.abs(hamiltonian.coeffs.imag) > 1e-12):
        raise ValueError("Hamiltonian must have real Pauli coefficients")
    parent = list(range(n))

    def root(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    for label, coeff in hamiltonian.to_list():
        if coeff == 0:
            continue
        support = [q for q, p in enumerate(label[::-1]) if p != "I"]
        for q in support[1:]:
            parent[root(q)] = root(support[0])
    components = {}
    for q in range(n):
        components.setdefault(root(q), []).append(q)
    blocks = sorted(components.values(), key=lambda b: b[0])
    if max(map(len, blocks)) > capacity:
        raise ValueError(f"Largest exact component has {max(map(len, blocks))} qubits; "
                         f"backend has {capacity}. No Hamiltonian terms were dropped.")
    owner = {q: i for i, block in enumerate(blocks) for q in block}
    terms = [[] for _ in blocks]
    for label, coeff in hamiltonian.to_list():
        if coeff == 0:
            continue
        support = [q for q, p in enumerate(label[::-1]) if p != "I"]
        owners = {owner[q] for q in support}
        if len(owners) > 1:
            raise AssertionError("Crossing term in supposedly lossless decomposition")
        index = next(iter(owners)) if owners else 0
        local_label = "".join(label[n - 1 - q] for q in blocks[index][::-1])
        terms[index].append((local_label, float(coeff.real)))
    local_h = [SparsePauliOp.from_list(t or [("I" * len(b), 0.0)])
               for b, t in zip(blocks, terms)]
    return blocks, local_h


def stitch_samples(blocks, samples, n, seed=0):
    """Assemble product-distribution samples, preserving original Qiskit bit order."""
    if sorted(q for b in blocks for q in b) != list(range(n)):
        raise ValueError("Blocks must cover every logical qubit exactly once")
    if len(samples) != len(blocks) or not samples or not samples[0]:
        raise ValueError("Missing block samples")
    count = len(samples[0])
    output = [["0"] * n for _ in range(count)]
    rng = np.random.default_rng(seed)
    for block, values in zip(blocks, samples):
        if len(values) != count:
            raise ValueError("Every block must have the same readout shot count")
        for row, index in enumerate(rng.permutation(count)):
            word = values[index]
            if len(word) != len(block) or set(word) - {"0", "1"}:
                raise ValueError("Invalid block measurement bitstring")
            for local_q, global_q in enumerate(block):
                output[row][n - 1 - global_q] = word[-1 - local_q]
    return ["".join(row) for row in output]
