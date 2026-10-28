"""Sample a product state without constructing its full-register MPS.

Blocks contain (original_qubits, local_kernel, local_parameters). CUDA-Q sample
keys put local qubit zero on the left; returned keys use Qiskit's ordering.
"""
from collections import Counter
import time

import numpy as np


def sample_counts(result):
    counts = getattr(result, "counts", None)
    if counts is not None:
        return dict(counts() if callable(counts) else counts)
    if hasattr(result, "to_dict"):
        return dict(result.to_dict())
    if hasattr(result, "items"):
        return dict(result.items())
    raise TypeError("Sampling result does not expose all observed counts")


def sample_product_blocks(blocks, shots, sample, *, rng=None, threshold=0):
    """Return empirical joint probabilities and per-block readout timings.

    Independently shuffle expanded local counts before pairing shots. Pairing
    sorted histograms would invent correlations between independent blocks.
    No Cartesian product, dense state, amplitude cutoff or top-k pruning is used.
    """
    if shots <= 0:
        raise ValueError("Product-state sampling requires positive shots")
    blocks = list(blocks)
    qubits = [int(q) for block, _, _ in blocks for q in block]
    if not qubits or sorted(qubits) != list(range(len(qubits))):
        raise ValueError("Readout blocks must partition every original qubit exactly once")
    rng = np.random.default_rng() if rng is None else rng
    start = time.perf_counter()
    samples = np.empty((shots, len(qubits)), dtype="U1")
    metrics = []
    for index, (block, kernel, parameters) in enumerate(blocks):
        parameters = np.asarray(parameters, dtype=float).reshape(-1).tolist()
        begin = time.perf_counter()
        result = sample(kernel, *parameters, shots_count=shots)
        counts = sample_counts(result)
        elapsed = time.perf_counter() - begin
        if any(len(key) != len(block) or set(key) - {"0", "1"}
               or int(count) != count or count < 0 for key, count in counts.items()):
            raise ValueError("Invalid block readout histogram")
        if sum(counts.values()) != shots:
            raise ValueError("Block histogram does not contain the requested shots")
        keys = list(counts)
        draws = np.repeat(np.asarray(keys), [int(counts[key]) for key in keys])
        rng.shuffle(draws)
        local_bits = np.array([list(key) for key in draws], dtype="U1")
        samples[:, list(block)] = local_bits
        metrics.append(dict(block_index=index, qubits=list(block), shots=shots,
                            parameter_count=len(parameters), parameters=parameters,
                            elapsed_seconds=elapsed))
        print(f"[readout] block {index + 1}/{len(blocks)}: {len(block)} qubits, "
              f"{shots} shots, {elapsed:.6f}s", flush=True)
    counts = Counter("".join(row[::-1]) for row in samples)
    if threshold > 0:
        counts = {key: count for key, count in counts.items() if count > threshold}
    total = sum(counts.values()) or 1
    return ({key: count / total for key, count in counts.items()},
            dict(mode="independent_blocks", shots=shots, num_qubits=len(qubits),
                 blocks=metrics, elapsed_seconds=time.perf_counter() - start))
