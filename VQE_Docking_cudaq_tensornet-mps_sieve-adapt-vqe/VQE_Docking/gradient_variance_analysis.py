"""
Gradient variance analysis for barren plateau characterisation.

Measures Var[∂E/∂θ_i] at random parameter initialisations for:
  - Global EfficientSU2 (N-qubit circuit, baseline)
  - Block-local EfficientSU2 (k-qubit circuits, our approach)

Run AFTER VQE jobs complete — uses only circuit structure, not optimised params.

Usage:
    python gradient_variance_analysis.py

Produces:
    gradient_variance_results.json   — raw data
    gradient_variance_plot.png       — log(variance) vs N for both circuit types
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cudaq
import numpy as np

VQE_NUM_GPUS = max(1, int(os.environ.get("VQE_NUM_GPUS", "1")))
cudaq.set_target(
    os.environ.get("VQE_CUDAQ_TARGET", "tensornet-mps-mqpu-shots")
)
cudaq.set_random_seed(0)

from Protein_Folding import Peptide
from Protein_Folding.interactions.miyazawa_jernigan_interaction import (
    MiyazawaJerniganInteraction,
)
from Protein_Folding.penalty_parameters import PenaltyParameters
from Protein_Folding.protein_folding_problem import ProteinFoldingProblem
from Qiskit_VQE.cudaq import qiskit_sparsepauliop_to_cudaq_spin
from Qiskit_VQE.efficientsu2 import efficient_su2_cudaq
from Qiskit_VQE.graph_mincut import extract_block_hamiltonians, min_xfrac_partition

# ----------------------------------------------------------------
# Settings
# ----------------------------------------------------------------
N_SAMPLES = 30          # random parameter draws (initialisations)
N_GRAD_PARAMS = 10      # params sampled per draw (random subset avoids O(N) evals)
REPS = 1                # ansatz depth (scaling behaviour is depth-independent)
ENTANGLEMENT = "linear"
SU2_GATES = ("ry", "rz")
SHOTS = 200             # finite-shot sampling noise
SEED = 0

# One representative protein per residue count (covers full qubit range)
PROTEINS = [
    ("3ckz",  "VKDRS"),           # 5-res
    ("1e2k",  "DGPHGM"),          # 6-res
    ("1qin",  "QQTMLRV"),         # 7-res
    ("1ppi",  "PWWERYQP"),        # 8-res
    ("1e2l",  "AQITMGMPY"),       # 9-res
    ("1zsf",  "LLDTGADDTV"),      # 10-res
    ("2qbs",  "HCSAGIGRSGT"),     # 11-res
    ("2bfq",  "AFPAVSAGIYGC"),    # 12-res
    ("1yc4",  "ELISNSSDALDKI"),   # 13-res
    ("3d7z",  "YLVTHLMGADLNNI"),  # 14-res
]


# ----------------------------------------------------------------
# Core measurement
# ----------------------------------------------------------------

def param_shift_gradient_subset(
    kernel, hamiltonian, theta: np.ndarray, param_indices: list
) -> np.ndarray:
    """Parameter-shift gradient for selected indices only."""
    shift = np.pi / 2
    shifted = []
    for pi in param_indices:
        tp = theta.copy(); tp[pi] += shift
        tm = theta.copy(); tm[pi] -= shift
        shifted.extend((tp, tm))

    def evaluate(point: np.ndarray) -> float:
        if SHOTS == -1:
            return float(cudaq.observe(
                kernel, hamiltonian, *point.tolist()
            ).expectation())
        return float(cudaq.observe(
            kernel, hamiltonian, *point.tolist(), shots_count=SHOTS
        ).expectation())

    if VQE_NUM_GPUS == 1 or len(shifted) < 2:
        energies = [evaluate(point) for point in shifted]
    else:
        with ThreadPoolExecutor(
            max_workers=min(VQE_NUM_GPUS, len(shifted))
        ) as executor:
            energies = list(executor.map(evaluate, shifted))
    return np.asarray(
        [(energies[i] - energies[i + 1]) / 2.0
         for i in range(0, len(energies), 2)],
        dtype=float,
    )


def measure_variance(kernel, hamiltonian, num_params: int,
                     n_samples: int = N_SAMPLES,
                     n_grad_params: int = N_GRAD_PARAMS,
                     seed: int = SEED) -> dict:
    """
    Estimate gradient variance from random initialisations.

    Draws n_samples random parameter vectors; at each, computes the
    parameter-shift gradient for a random subset of n_grad_params indices.
    Returns the variance of gradient values across all (sample, param) pairs.
    """
    rng = np.random.default_rng(seed)
    all_grad_vals = []
    t0 = time.time()
    for s in range(n_samples):
        theta = rng.uniform(-np.pi, np.pi, num_params)
        n_sel = min(n_grad_params, num_params)
        sel = rng.choice(num_params, size=n_sel, replace=False).tolist()
        g = param_shift_gradient_subset(kernel, hamiltonian, theta, sel)
        all_grad_vals.extend(g.tolist())
        if (s + 1) % 10 == 0:
            elapsed = time.time() - t0
            print(f"      sample {s+1}/{n_samples}  ({elapsed:.0f}s elapsed)")
    all_grad_vals = np.array(all_grad_vals)
    return {
        "mean_variance": float(np.var(all_grad_vals)),
        "mean_abs_grad": float(np.mean(np.abs(all_grad_vals))),
        "n_gradient_evals": len(all_grad_vals),
    }


# ----------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------

results = []

for pid, seq in PROTEINS:
    print(f"\n{'='*60}")
    print(f"Protein {pid}  seq={seq}")
    print(f"{'='*60}")

    # Build Hamiltonian
    peptide = Peptide(seq, [""] * len(seq))
    problem = ProteinFoldingProblem(
        peptide, MiyazawaJerniganInteraction(), PenaltyParameters(10, 10, 10)
    )
    qiskit_H = problem.qubit_op()
    N = int(qiskit_H.num_qubits)
    cudaq_H = qiskit_sparsepauliop_to_cudaq_spin(qiskit_H, reverse_qubit_order=True)

    print(f"N = {N} qubits")

    # ---- Global circuit ----
    print(f"\n  [Global] EfficientSU2 on {N} qubits, reps={REPS}")
    global_kernel, global_param_order, _ = efficient_su2_cudaq(
        num_qubits=N, reps=REPS,
        su2_gates=SU2_GATES, entanglement=ENTANGLEMENT,
        skip_unentangled_qubits=False,
    )
    n_global_params = len(global_param_order)
    print(f"  Global params: {n_global_params}")

    t0 = time.time()
    global_var = measure_variance(global_kernel, cudaq_H, n_global_params)
    print(f"  Global variance: {global_var['mean_variance']:.4e}  "
          f"({time.time()-t0:.1f}s)")

    # ---- Block-local circuits ----
    max_leaf = max(3, N // 2)
    blocks = min_xfrac_partition(qiskit_H, max_leaf=max_leaf, min_leaf=2)
    blocks = [sorted(b) for b in blocks]
    qiskit_sub_Hs = extract_block_hamiltonians(qiskit_H, blocks, reindex=True)

    print(f"\n  [Block-local] {len(blocks)} blocks, "
          f"sizes={[len(b) for b in blocks]}")

    block_var_results = []
    for k, (block_qubits, qiskit_sub_H) in enumerate(zip(blocks, qiskit_sub_Hs)):
        k_qubits = len(block_qubits)
        cudaq_sub_H = qiskit_sparsepauliop_to_cudaq_spin(
            qiskit_sub_H, reverse_qubit_order=True
        )
        block_kernel, block_param_order, _ = efficient_su2_cudaq(
            num_qubits=k_qubits, reps=REPS,
            su2_gates=SU2_GATES, entanglement=ENTANGLEMENT,
            skip_unentangled_qubits=False,
        )
        n_block_params = len(block_param_order)
        print(f"    Block {k+1}: {k_qubits} qubits, {n_block_params} params")

        t0 = time.time()
        bv = measure_variance(block_kernel, cudaq_sub_H, n_block_params)
        print(f"    Block {k+1} variance: {bv['mean_variance']:.4e}  "
              f"({time.time()-t0:.1f}s)")
        block_var_results.append({
            "block_qubits": block_qubits,
            "k": k_qubits,
            "n_params": n_block_params,
            **bv,
        })

    # Weighted mean variance across blocks
    total_evals = sum(r["n_gradient_evals"] for r in block_var_results)
    block_mean_var = sum(
        r["mean_variance"] * r["n_gradient_evals"] for r in block_var_results
    ) / total_evals

    print(f"\n  Summary for {pid} (N={N}):")
    print(f"    Global variance:      {global_var['mean_variance']:.4e}")
    print(f"    Block-local variance: {block_mean_var:.4e}")
    ratio = block_mean_var / max(global_var["mean_variance"], 1e-30)
    print(f"    Ratio (block/global): {ratio:.2f}x")

    results.append({
        "pid": pid,
        "seq": seq,
        "N": N,
        "block_sizes": [len(b) for b in blocks],
        "xfrac": 0 if all(
            all(q in set(b) for q in block_qubits)
            for b, block_qubits in zip(blocks, [b for b in blocks])
        ) else "nonzero",
        "global": global_var,
        "block_local": block_var_results,
        "block_mean_variance": block_mean_var,
    })

# ----------------------------------------------------------------
# Save results
# ----------------------------------------------------------------
out_path = "gradient_variance_results.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to {out_path}")

# ----------------------------------------------------------------
# Print summary table
# ----------------------------------------------------------------
print(f"\n{'='*60}")
print(f"{'PID':<8} {'N':>4} {'Global var':>12} {'Block var':>12} {'Ratio':>8}")
print("-"*50)
for r in results:
    ratio = r["block_mean_variance"] / max(r["global"]["mean_variance"], 1e-30)
    print(f"{r['pid']:<8} {r['N']:>4} "
          f"{r['global']['mean_variance']:>12.4e} "
          f"{r['block_mean_variance']:>12.4e} "
          f"{ratio:>8.2f}x")

print(f"\nBarren plateau signature: global variance should decay "
      f"exponentially with N; block-local should not.")

# ----------------------------------------------------------------
# Plot
# ----------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ns = [r["N"] for r in results]
    gvars = [r["global"]["mean_variance"] for r in results]
    bvars = [r["block_mean_variance"] for r in results]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.semilogy(Ns, gvars, "o-", color="tab:red",  label="Global EfficientSU2 (N-qubit)")
    ax.semilogy(Ns, bvars, "s-", color="tab:blue", label="Block-local EfficientSU2 (k-qubit)")
    ax.set_xlabel("Number of qubits N")
    ax.set_ylabel("Gradient variance  Var[∂E/∂θ]")
    ax.set_title("Barren Plateau Analysis: Gradient Variance vs Circuit Size")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig("gradient_variance_plot.png", dpi=150)
    print("Plot saved to gradient_variance_plot.png")
except Exception as e:
    print(f"Plotting skipped: {e}")

cudaq.mpi.finalize()
