# --*-- coding:utf-8 --*--
"""Graph-min-cut partitioning with qubit permutation.

Single uniform partitioner that minimises the number of severed Hamiltonian
terms (xfrac) across ALL fragments, short or long:

    1. Group qubits into connected components (terms shared between qubits
       make them transitively connected). Different components have xfrac = 0
       between them by construction, so they are always separable leaves.
    2. Within each component, spectral-order the qubits (Fiedler vector of the
       term-coupling graph) so that strongly coupled qubits become adjacent.
    3. Run the optimal linear-partition DP over that ordering to split it into
       contiguous leaves of [min_leaf, max_leaf] qubits minimising the number
       of terms that straddle a leaf boundary (tie-break: severed weight).

After the leaves are chosen, ``permutation_from_leaves`` lays each leaf's
qubits out contiguously so the VQE can run a *contiguous* recursive cut on the
permuted Hamiltonian. Bitstrings are mapped back to the original qubit order
with ``unpermute_bitstring`` before structure decoding.

The DP correctness relies on this fact (verified against brute force on 300
random instances): for contiguous cuts with boundary sequence
0 < b_1 < ... < b_{m-1} < N, a term [lo, hi] is severed iff some boundary b
satisfies lo < b <= hi. Adding a new boundary b_k=j (prev boundary p) newly
severs exactly the terms with p <= lo < j <= hi -- which depends ONLY on the
two adjacent boundaries, so the prefix DP has optimal substructure.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

import numpy as np

try:
    from qiskit.quantum_info import SparsePauliOp
except Exception:  # pragma: no cover
    SparsePauliOp = None


def _term_supports(hamiltonian) -> Tuple[int, List[Tuple[List[int], float]]]:
    """Return (n_qubits, [(support_qubits, weight), ...]) for every term.

    weight = |coeff|^2. support_qubits are in ascending order. Single-qubit
    and identity terms are kept (weight included) but contribute no span.
    """
    n = int(hamiltonian.num_qubits)
    supports: List[Tuple[List[int], float]] = []
    for label, coeff in hamiltonian.to_list():
        w = float(abs(complex(coeff)) ** 2)
        if w < 1e-15:
            continue
        support = [n - 1 - pos for pos, ch in enumerate(label) if ch != "I"]
        supports.append((support, w))
    return n, supports


def connected_components(hamiltonian) -> List[List[int]]:
    """Qubit sets linked (transitively) by sharing a Hamiltonian term.

    Two qubits are connected iff some term touches both. Union-find over all
    multi-qubit terms. Components are returned sorted (qubits ascending within
    each, components ordered by smallest qubit).
    """
    n, supports = _term_supports(hamiltonian)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for support, _ in supports:
        for i in range(1, len(support)):
            union(support[0], support[i])

    groups: dict = {}
    for q in range(n):
        r = find(q)
        groups.setdefault(r, []).append(q)
    comps = [sorted(g) for g in groups.values()]
    comps.sort(key=lambda c: c[0])
    return comps


def _spectral_order(qubits: List[int], supports: List[Tuple[List[int], float]]) -> List[int]:
    """Fiedler (spectral) ordering of ``qubits`` under the term-coupling graph.

    Build a weighted adjacency graph on the given qubits (edge weight between
    two qubits = sum of term weights over terms touching both), take its
    Laplacian, and order qubits by the sign of its second-smallest eigenvalue
    (Fiedler vector). This places strongly coupled qubits adjacently so the
    subsequent linear DP can keep their terms inside one leaf. Falls back to
    the input order if the graph is too small or degenerate.
    """
    qubits = sorted(qubits)
    m = len(qubits)
    if m <= 2:
        return list(qubits)
    idx = {q: i for i, q in enumerate(qubits)}
    A = np.zeros((m, m), dtype=np.float64)
    for support, w in supports:
        local = [idx[q] for q in support if q in idx]
        for i in range(len(local)):
            for j in range(i + 1, len(local)):
                A[local[i], local[j]] += w
                A[local[j], local[i]] += w
    deg = A.sum(axis=1)
    if deg.max() < 1e-15:
        return list(qubits)
    D = np.diag(deg)
    L = D - A
    try:
        eigvals, eigvecs = np.linalg.eigh(L)
        order = np.argsort(eigvals)
        fiedler = eigvecs[:, order[1]] if m > 2 else eigvecs[:, order[0]]
        ranked = sorted(range(m), key=lambda i: fiedler[i])
        return [qubits[i] for i in ranked]
    except np.linalg.LinAlgError:
        return list(qubits)


def _can_partition_size(size: int, min_leaf: int, max_leaf: int) -> bool:
    if size < min_leaf:
        return False
    if size <= max_leaf:
        return True
    dp = [False] * (size + 1)
    dp[0] = True
    for total in range(1, size + 1):
        lo = min_leaf
        hi = min(max_leaf, total)
        dp[total] = any(dp[total - leaf] for leaf in range(lo, hi + 1))
    return bool(dp[size])


def min_xfrac_partition(
    hamiltonian, max_leaf: int = 25, min_leaf: int = 2
) -> List[List[int]]:
    """Single uniform partitioner minimising severed terms (xfrac).

    Connected components are grouped and spectrally ordered within each; a DP
    then finds the optimal linear partition of that ordering into leaves of
    [min_leaf, max_leaf] qubits minimising total crossing (tie-break: weight).
    Returns leaves as lists of ORIGINAL qubit indices (non-contiguous in
    general; use ``permutation_from_leaves`` to lay them out contiguously).
    """
    n, supports = _term_supports(hamiltonian)
    order: List[int] = []
    for comp in connected_components(hamiltonian):
        order.extend(_spectral_order(comp, supports))
    rank = {q: r for r, q in enumerate(order)}

    # Build spans (lo, hi) in rank-space for every multi-qubit term.
    spans: List[Tuple[int, int, float]] = []
    for support, w in supports:
        if len(support) < 2:
            continue
        rs = [rank[q] for q in support]
        spans.append((min(rs), max(rs), w))

    # Prefix DP over boundary positions in the spectral ordering.
    INF = float("inf")
    dp: List = [None] * (n + 1)  # (term_count, weight_sum, prev_boundary)
    dp[0] = (0.0, 0.0, -1)
    for i in range(min_leaf, n + 1):
        j_lo = max(0, i - max_leaf)
        j_hi = i - min_leaf
        for j in range(j_lo, j_hi + 1):
            if dp[j] is None:
                continue
            btc, bws, _ = dp[j]
            if i < n:
                atc = aws = 0.0
                for lo, hi, w in spans:
                    if j <= lo < i <= hi:
                        atc += 1.0
                        aws += w
            else:
                atc = aws = 0.0
            cand = (btc + atc, bws + aws, j)
            if dp[i] is None or (cand[0], cand[1]) < (dp[i][0], dp[i][1]):
                dp[i] = cand
    if dp[n] is None:
        raise ValueError(
            f"No feasible contiguous partition of {n} qubits into leaves "
            f"of size [{min_leaf}, {max_leaf}]."
        )

    # Backtrack boundaries in rank-space, then map leaves back to qubits.
    boundaries: List[int] = []
    i = n
    while dp[i][2] != -1:
        j = dp[i][2]
        boundaries.append(j)
        i = j
    boundaries.reverse()
    edges = [0] + [b for b in boundaries if 0 < b < n]
    if edges[-1] != n:
        edges.append(n)
    edges = sorted(set(edges))

    leaves: List[List[int]] = []
    for k in range(len(edges) - 1):
        a, b = edges[k], edges[k + 1]
        leaves.append(sorted(order[a:b]))
    return leaves


def permutation_from_leaves(leaves: List[List[int]], n: int) -> List[int]:
    """perm[new_position] = original_qubit, laying each leaf out contiguously."""
    perm: List[int] = []
    for leaf in leaves:
        perm.extend(leaf)
    # Any qubit not assigned to a leaf (should not happen) appended at the end.
    assigned = set(perm)
    for q in range(n):
        if q not in assigned:
            perm.append(q)
    return perm


def permute_hamiltonian(hamiltonian, perm: List[int]):
    """Relabel qubits: in the new operator, position ``new_pos`` carries the
    original qubit ``perm[new_pos]``. pauli label is little-endian (index 0 =
    rightmost char), so we rebuild each term's label under the relabeling."""
    n = int(hamiltonian.num_qubits)
    # inverse: original_qubit -> new_position
    inv = [0] * n
    for new_pos, orig in enumerate(perm):
        inv[orig] = new_pos
    new_terms = []
    for label, coeff in hamiltonian.to_list():
        chars = list(label)  # little-endian: chars[n-1-pos] is qubit pos
        new_chars = ["I"] * n
        for pos in range(n):
            ch = chars[n - 1 - pos]
            if ch != "I":
                new_pos = inv[pos]
                new_chars[n - 1 - new_pos] = ch
        new_terms.append(("".join(new_chars), complex(coeff)))
    if SparsePauliOp is not None:
        return SparsePauliOp.from_list(new_terms)
    raise RuntimeError("qiskit SparsePauliOp not available")


def unpermute_bitstring(key: str, perm: List[int]) -> str:
    """Map a bitstring produced in permuted-qubit order back to original order.

    ``key[i]`` is the bit at permuted position i, which corresponds to original
    qubit perm[i]. The returned string has result[perm[i]] = key[i]. Bitstring
    convention matches SparsePauliOp labels (little-endian), so we treat the
    string right-to-left as qubit 0..n-1.
    """
    n = len(perm)
    key_rev = key[::-1]  # now key_rev[q] = bit at qubit q (permuted space)
    out = ["0"] * n
    for new_pos in range(n):
        orig = perm[new_pos]
        out[orig] = key_rev[new_pos]
    return "".join(out[::-1])


def crossing_term_count(hamiltonian, leaves: List[List[int]]) -> int:
    """Number of Hamiltonian terms whose support spans >= 2 leaves."""
    leaf_of: dict = {}
    for li, leaf in enumerate(leaves):
        for q in leaf:
            leaf_of[q] = li
    count = 0
    for label, _ in hamiltonian.to_list():
        n = int(hamiltonian.num_qubits)
        support = [n - 1 - pos for pos, ch in enumerate(label) if ch != "I"]
        if len(support) < 2:
            continue
        leaf_ids = {leaf_of[q] for q in support if q in leaf_of}
        if len(leaf_ids) >= 2:
            count += 1
    return count


def extract_block_hamiltonians(
    hamiltonian, blocks: List[List[int]], reindex: bool = True
) -> List:
    """
    Per-block sub-Hamiltonians: terms whose support lies entirely within each block.

    reindex=True (default): re-index qubits to [0, k-1] for a local k-qubit circuit.
    reindex=False: keep original N-qubit indices (for use with a full N-qubit kernel).

    Identity (all-I) terms are assigned to the first block only to avoid
    double-counting the constant energy offset.  Cross-block terms are dropped;
    when xfrac=0 no terms are dropped and the sub-Hs sum to the full H.
    """
    if SparsePauliOp is None:
        raise RuntimeError("qiskit SparsePauliOp not available")
    n = int(hamiltonian.num_qubits)
    result: List = []
    for bi, block in enumerate(blocks):
        k = len(block)
        block_set = set(block)
        g2l = {q: i for i, q in enumerate(block)}  # global -> local qubit index
        new_terms = []
        for label, coeff in hamiltonian.to_list():
            support = [n - 1 - pos for pos, ch in enumerate(label) if ch != "I"]
            if not support:  # identity term — assign to block 0 only
                if bi == 0:
                    new_terms.append(("I" * (k if reindex else n), complex(coeff)))
                continue
            if not all(q in block_set for q in support):
                continue  # cross-block term — skip
            if reindex:
                chars = ["I"] * k
                for pos, ch in enumerate(label):
                    if ch != "I":
                        chars[k - 1 - g2l[n - 1 - pos]] = ch
                new_terms.append(("".join(chars), complex(coeff)))
            else:
                new_terms.append((label, complex(coeff)))
        if not new_terms:
            new_terms = [("I" * (k if reindex else n), 0.0)]
        result.append(SparsePauliOp.from_list(new_terms))
    return result


if __name__ == "__main__":
    import os
    import sys

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(
        0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    )
    from Protein_Folding import Peptide
    from Protein_Folding.interactions.miyazawa_jernigan_interaction import (
        MiyazawaJerniganInteraction,
    )
    from Protein_Folding.penalty_parameters import PenaltyParameters
    from Protein_Folding.protein_folding_problem import ProteinFoldingProblem

    seqs = {
        "1qin": "QQTMLRV",
        "5c28": "CDLCSVT",
        "3dx3": "HNDPGWI",
        "1ppi": "PWWERYQP",
        "1e2l": "AQITMGMPY",
    }
    print(f"{'pid':<8}{'N':>4}{'leaves':>8}{'sizes':>22}{'severed':>9}")
    print("-" * 55)
    for pid, seq in seqs.items():
        peptide = Peptide(seq, ["" for _ in seq])
        problem = ProteinFoldingProblem(
            peptide,
            MiyazawaJerniganInteraction(),
            PenaltyParameters(10, 10, 10),
        )
        H = problem.qubit_op()
        leaves = min_xfrac_partition(H, 25, 2)
        cross = crossing_term_count(H, leaves)
        sizes = [len(L) for L in leaves]
        print(f"{pid:<8}{H.num_qubits:>4}{len(leaves):>8}{str(sizes):>22}{cross:>9}")
