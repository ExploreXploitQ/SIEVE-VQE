#!/usr/bin/env python3
"""Benchmark Hamiltonian-term batching on one real Sieve-VQE block."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import time

import cudaq
import numpy as np
from qiskit.quantum_info import SparsePauliOp

from Protein_Folding import Peptide
from Protein_Folding.interactions.miyazawa_jernigan_interaction import (
    MiyazawaJerniganInteraction,
)
from Protein_Folding.penalty_parameters import PenaltyParameters
from Protein_Folding.protein_folding_problem import ProteinFoldingProblem
from Qiskit_VQE.cudaq import qiskit_sparsepauliop_to_cudaq_spin
from Qiskit_VQE.efficientsu2 import efficient_su2_cudaq
from Qiskit_VQE.graph_mincut import (
    extract_block_hamiltonians,
    min_xfrac_partition,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", default="QQTMLRV")
    parser.add_argument("--protein", default="1qin")
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--term-limit",
        type=int,
        default=None,
        help="Diagnostic: benchmark only the first N terms of the selected block",
    )
    parser.add_argument(
        "--launch-mode",
        choices=("backend_hbatch", "explicit_qpus", "cudaq_parallel"),
        default="backend_hbatch",
        help=(
            "Use backend-internal prepared-MPS batching, explicit "
            "observe_async chunks, or CUDA-Q parallel.thread"
        ),
    )
    return parser.parse_args()


def build_protein_hamiltonian(sequence: str):
    peptide = Peptide(sequence, ["" for _ in sequence])
    problem = ProteinFoldingProblem(
        peptide,
        MiyazawaJerniganInteraction(),
        PenaltyParameters(10, 10, 10),
    )
    return problem.qubit_op()


def split_terms(term_list: list, count: int) -> list[list]:
    count = max(1, min(int(count), len(term_list)))
    chunks = [[] for _ in range(count)]
    for index, term in enumerate(term_list):
        chunks[index % count].append(term)
    return [chunk for chunk in chunks if chunk]


def expectation(result) -> float:
    if hasattr(result, "expectation_value"):
        return float(result.expectation_value)
    value = result.expectation
    return float(value() if callable(value) else value)


def main() -> None:
    args = parse_args()
    if args.shots <= 0:
        raise ValueError("--shots must be positive")
    if args.warmups < 0 or args.repetitions <= 0:
        raise ValueError("warmups must be nonnegative and repetitions positive")

    cudaq.set_target(
        os.environ.get("VQE_CUDAQ_TARGET", "tensornet-mps-mqpu-shots")
    )
    cudaq.set_random_seed(args.seed)
    target = cudaq.get_target()
    logical_qpu_count = int(target.num_qpus())
    if logical_qpu_count < 1:
        raise RuntimeError("CUDA-Q target exposes no QPUs")
    visible_devices = [
        value for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if value.strip()
    ]
    visible_gpu_count = max(1, len(visible_devices))
    requested_hbatch_count = int(
        os.environ.get("CUDAQ_MPS_HBATCH_NGPUS", visible_gpu_count)
    )
    if args.launch_mode == "backend_hbatch":
        gpu_count = min(visible_gpu_count, max(1, requested_hbatch_count))
        if logical_qpu_count != 1:
            raise RuntimeError(
                "backend_hbatch requires exactly one logical CUDA-Q QPU; "
                f"target exposes {logical_qpu_count}"
            )
    else:
        gpu_count = logical_qpu_count

    full_hamiltonian = build_protein_hamiltonian(args.sequence)
    num_qubits = int(full_hamiltonian.num_qubits)
    blocks = min_xfrac_partition(
        full_hamiltonian,
        max_leaf=max(3, num_qubits // 2),
        min_leaf=2,
    )
    blocks = [sorted(block) for block in blocks]
    block_hamiltonians = extract_block_hamiltonians(
        full_hamiltonian, blocks, reindex=True
    )

    # Use the block with the most Pauli terms, since it is the strongest test
    # of Hamiltonian batching. Every GPU evaluates a subset of this same block.
    block_index = max(
        range(len(block_hamiltonians)),
        key=lambda index: len(block_hamiltonians[index].to_list()),
    )
    block = blocks[block_index]
    block_hamiltonian = block_hamiltonians[block_index]
    terms = list(block_hamiltonian.to_list())
    full_block_term_count = len(terms)
    if args.term_limit is not None:
        if args.term_limit <= 0:
            raise ValueError("--term-limit must be positive")
        terms = terms[: min(args.term_limit, len(terms))]
    chunks = split_terms(terms, gpu_count)
    chunk_operators = [
        qiskit_sparsepauliop_to_cudaq_spin(
            SparsePauliOp.from_list(chunk), reverse_qubit_order=True
        )
        for chunk in chunks
    ]
    full_block_operator = qiskit_sparsepauliop_to_cudaq_spin(
        SparsePauliOp.from_list(terms), reverse_qubit_order=True
    )

    kernel, parameter_order, _ = efficient_su2_cudaq(
        num_qubits=len(block),
        reps=4,
        su2_gates=("ry", "rz"),
        entanglement="linear",
        skip_unentangled_qubits=False,
    )
    rng = np.random.default_rng(args.seed)
    parameters = rng.uniform(-np.pi, np.pi, len(parameter_order)).tolist()

    def evaluate() -> tuple[float, list[float]]:
        launch_start = time.perf_counter()
        if args.launch_mode == "backend_hbatch":
            result = cudaq.observe(
                kernel,
                full_block_operator,
                *parameters,
                shots_count=args.shots,
            )
            return expectation(result), [time.perf_counter() - launch_start]
        if args.launch_mode == "cudaq_parallel":
            result = cudaq.observe(
                kernel,
                full_block_operator,
                *parameters,
                shots_count=args.shots,
                execution=cudaq.parallel.thread,
            )
            return expectation(result), [time.perf_counter() - launch_start]
        futures = [
            cudaq.observe_async(
                kernel,
                operator,
                *parameters,
                qpu_id=qpu_id,
                shots_count=args.shots,
            )
            for qpu_id, operator in enumerate(chunk_operators)
        ]
        partial_energies = []
        completion_offsets = []
        for future in futures:
            partial_energies.append(expectation(future.get()))
            completion_offsets.append(time.perf_counter() - launch_start)
        return sum(partial_energies), completion_offsets

    for _ in range(args.warmups):
        evaluate()

    elapsed = []
    energies = []
    completion_offsets = []
    for _ in range(args.repetitions):
        start = time.perf_counter()
        energy, offsets = evaluate()
        energies.append(energy)
        completion_offsets.append(offsets)
        elapsed.append(time.perf_counter() - start)

    payload = {
        "target": os.environ.get(
            "VQE_CUDAQ_TARGET", "tensornet-mps-mqpu-shots"
        ),
        "protein": args.protein,
        "sequence": args.sequence,
        "physical_gpu_mask": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "launch_mode": args.launch_mode,
        "logical_qpu_count": logical_qpu_count,
        "gpu_count": gpu_count,
        "block_index_zero_based": block_index,
        "block_qubits": block,
        "block_num_qubits": len(block),
        "block_term_count": len(terms),
        "full_block_term_count": full_block_term_count,
        "terms_per_gpu": [len(chunk) for chunk in chunks],
        # Backward-compatible key for older summary readers.
        "terms_per_qpu": [len(chunk) for chunk in chunks],
        "shots_per_term": args.shots,
        "shot_budget_split": False,
        "warmups": args.warmups,
        "timed_evaluations": args.repetitions,
        "evaluation_times_s": elapsed,
        "qpu_completion_offsets_s": completion_offsets,
        "median_seconds_per_energy_evaluation": statistics.median(elapsed),
        "mean_seconds_per_energy_evaluation": statistics.mean(elapsed),
        "energies": energies,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(
        f"{gpu_count} GPU(s): block {block_index}, {len(block)} qubits, "
        f"{len(terms)} terms -> {payload['terms_per_qpu']}; "
        f"median {payload['median_seconds_per_energy_evaluation']:.9f} s/eval"
    )


if __name__ == "__main__":
    main()
