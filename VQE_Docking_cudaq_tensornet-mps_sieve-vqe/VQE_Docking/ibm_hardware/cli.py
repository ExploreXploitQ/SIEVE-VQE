"""Hardware launcher, offline Heron validation, and protein result export."""
import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService, Session

from .circuits import PATTERNS, adapt_ansatz, fixed_ansatz, lossless_blocks, stitch_samples
from .runtime import RuntimeMeasurements, json_write, parity
from .solver import solve_adapt, solve_fixed
from .config import configured_args
from .batch import run_batch


def parser():
    p = argparse.ArgumentParser(description="Run lossless block VQE on IBM Quantum using Runtime SamplerV2.")
    p.add_argument("--algorithm", choices=["sieve-vqe", "sieve-adapt-vqe"], required=True)
    p.add_argument("--protein-list", type=Path, help="File containing PROTEINS = [(sequence, protein_id), ...]")
    p.add_argument("--sequence", required=True, help="Protein amino-acid sequence")
    p.add_argument("--protein-id", default="protein")
    p.add_argument("--mode", choices=["hardware", "fake"], default="hardware")
    p.add_argument("--backend", default=os.environ.get("IBM_BACKEND"))
    p.add_argument("--account", default=os.environ.get("IBM_ACCOUNT"), help="Saved IBM Runtime account name")
    p.add_argument("--instance", default=os.environ.get("IBM_QUANTUM_INSTANCE"), help="IBM Runtime instance CRN")
    p.add_argument("--execution", choices=["job", "session"], default="job")
    p.add_argument("--session-time", default="2h")
    p.add_argument("--dry-run", action="store_true", help="Compile and write a plan; submit no jobs")
    p.add_argument("--patterns", nargs="+", choices=("linear",), default=["linear"])
    p.add_argument("--shots", type=int, default=1000)
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--max-evals", type=int, default=100, help="Strict objective-call budget per local optimizer")
    p.add_argument("--adapt-steps", type=int, default=10)
    p.add_argument("--energy-tol", type=float, default=1.0, help="Immediate absolute energy-improvement threshold")
    p.add_argument("--gradient-threshold", type=float, default=0.01)
    p.add_argument("--max-jobs", type=int, help="Optional total Runtime-job budget across this invocation")
    p.add_argument("--max-pubs", type=int, default=32, help="Maximum measurement circuits per Runtime job")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--optimization-level", type=int, choices=range(4), default=2)
    p.add_argument("--output", type=Path, help="New or empty output directory; defaults to a timestamped run")
    return p


def connect(args):
    if args.mode == "fake":
        from qiskit_ibm_runtime.fake_provider import FakeMarrakesh
        backend = FakeMarrakesh()
        backend.set_options(seed_simulator=args.seed, max_parallel_threads=1)
        return backend
    if not args.backend:
        raise ValueError("Set backend in ibm_config.toml or pass --backend with your actual IBM backend name.")
    kwargs = {}
    if args.account:
        kwargs["name"] = args.account
    elif getattr(args, "_ibm_token", None) or os.environ.get("IBM_QUANTUM_TOKEN"):
        kwargs.update(channel="ibm_quantum_platform", token=(
            getattr(args, "_ibm_token", None) or os.environ["IBM_QUANTUM_TOKEN"]))
    if args.instance:
        kwargs["instance"] = args.instance
    if not kwargs.get("token") and not QiskitRuntimeService.saved_accounts():
        raise ValueError("No IBM Runtime account configured. Set token and instance in ibm_config.toml, or save an account with configure_ibm.py and set account in the config.")
    service = QiskitRuntimeService(**kwargs)
    backend = service.backend(args.backend)
    if backend.configuration().simulator:
        raise ValueError("--mode hardware requires a real QPU, not a simulator")
    if not args.dry_run and not backend.status().operational:
        raise RuntimeError(f"Backend {args.backend} is not operational")
    return backend


def build_problem(sequence):
    from Protein_Folding import Peptide, ProteinFoldingProblem, PenaltyParameters, MiyazawaJerniganInteraction
    sequence = sequence.upper()
    if set(sequence) - set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("Sequence contains unsupported amino-acid symbols")
    problem = ProteinFoldingProblem(Peptide(sequence, [""] * len(sequence)),
                                    MiyazawaJerniganInteraction(), PenaltyParameters(10, 10, 10))
    return problem, problem.qubit_op().simplify(atol=0, rtol=0)


def run(args):
    if (args.shots < 1 or args.max_evals < 1 or args.max_pubs < 1 or args.reps < 0
            or args.adapt_steps < 0 or args.energy_tol < 0 or args.gradient_threshold < 0
            or (args.max_jobs is not None and args.max_jobs < 1)):
        raise ValueError("Invalid shot count, evaluation budget, depth, or stopping threshold")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.protein_id) or args.protein_id in (".", ".."):
        raise ValueError("protein-id must be a simple filename component")
    problem, hamiltonian = build_problem(args.sequence)
    if any(set(label) - {"I", "Z"} for label, coeff in hamiltonian.to_list() if coeff != 0):
        raise ValueError("Protein readout requires an I/Z Hamiltonian")
    backend = connect(args)
    blocks, local_h = lossless_blocks(hamiltonian, backend.num_qubits)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output or Path("Result/ibm_runtime") / f"{args.protein_id}_{stamp}"
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}. Use a new directory to preserve job records.")
    output.mkdir(parents=True, exist_ok=True)
    patterns = list(dict.fromkeys(args.patterns)) if args.algorithm == "sieve-vqe" else ["adapt"]
    config = {k: v for k, v in vars(args).items() if not k.startswith("_") and k not in ("account", "instance")}
    processor = getattr(backend.configuration(), "processor_type", None)
    plan = dict(config=config, backend=backend.name, backend_qubits=backend.num_qubits,
        processor=processor, execution_mode=args.mode, algorithm=args.algorithm,
        num_qubits=hamiltonian.num_qubits, blocks=blocks, crossing_terms=0,
        partition="exact Pauli-support connected components; no terms discarded",
        shots_per_measurement_basis=args.shots, adapt_gradient_shots_per_basis=2 * args.shots,
        early_stopping="immediate energy improvement; no patience or smoothing window",
        patterns=patterns, versions={name: importlib.metadata.version(name)
                                    for name in ("qiskit", "qiskit-ibm-runtime", "scipy")},
        hamiltonian=[(label, float(coeff.real)) for label, coeff in hamiltonian.to_list()])
    json_write(output / "plan.json", plan)
    print(f"{args.mode}: {backend.name} ({backend.num_qubits} qubits); logical width {hamiltonian.num_qubits}")
    print(f"Lossless blocks: {blocks}; crossing terms: 0; shots per basis: {args.shots}")
    print(f"Output: {output.resolve()}")
    total_jobs = 0
    # Dry-run must not even create a hardware session.
    session_context = (Session(backend=backend, max_time=args.session_time)
                       if args.execution == "session" and not args.dry_run and args.mode == "hardware"
                       else nullcontext(None))
    with session_context as session:
        for pattern in patterns:
            directory = output / pattern
            remaining = None if args.max_jobs is None else args.max_jobs - total_jobs
            engine = RuntimeMeasurements(backend, directory, mode=session or backend,
                shots=args.shots, seed=args.seed, max_jobs=remaining, max_pubs=args.max_pubs,
                optimization_level=args.optimization_level)
            started = time.perf_counter()
            try:
                if args.dry_run:
                    previews = []
                    for i, block in enumerate(blocks):
                        circuit = (fixed_ansatz(len(block), args.reps, pattern)
                                   if pattern != "adapt" else adapt_ansatz(len(block), [("ry", q, None) for q in range(len(block))]))
                        # A representative ADAPT stage; future adaptive choices
                        # require recompilation and cannot be predicted here.
                        compiled = engine.prepare(circuit, "Z" * len(block))
                        previews.append({k: v for k, v in compiled.items() if k not in ("circuit", "indices")})
                    json_write(directory / "compiled_plan.json", previews)
                    print(f"Compiled {pattern}: depths={[p['depth'] for p in previews]}; jobs submitted=0")
                    continue
                results, samples = [], []
                for i, (block, h) in enumerate(zip(blocks, local_h)):
                    engine.clear_cache()
                    print(f"{pattern}: optimizing block {i + 1}/{len(blocks)}, {len(block)} qubits")
                    kwargs = dict(block=i, max_evals=args.max_evals, energy_tol=args.energy_tol)
                    result = (solve_fixed(engine, h, pattern=pattern, reps=args.reps, seed=args.seed, **kwargs)
                              if pattern != "adapt" else solve_adapt(engine, h,
                                  max_steps=args.adapt_steps, gradient_threshold=args.gradient_threshold, **kwargs))
                    # Measure the SAME optimized circuit, including its pattern
                    # or selected ADAPT operator sequence. No N-qubit replay.
                    samples.append(engine.readout(result["circuit"], result["params"], block=i))
                    record = {k: v for k, v in result.items() if k != "circuit"}
                    record["params"] = result["params"].tolist()
                    record["qubits"] = block
                    results.append(record)
                    json_write(directory / "completed_blocks.json", results)
                words = stitch_samples(blocks, samples, hamiltonian.num_qubits, args.seed)
                counts = Counter(words)
                probabilities = {word: count / args.shots for word, count in counts.items()}
                json_write(directory / "counts.json", dict(counts))
                json_write(directory / "probabilities.json", probabilities)
                energies = np.asarray([sum(float(c.real) * parity(word, label)
                    for label, c in hamiltonian.to_list()) for word in words])
                structures = directory / "Structures"
                structures.mkdir(exist_ok=True)
                folded = problem.interpret(probabilities)
                folded.save_xyz_file(name=f"{args.protein_id}_{pattern}", path=str(structures))
                summary = dict(algorithm=args.algorithm, pattern=pattern, backend=backend.name,
                    execution_mode=args.mode, shots=args.shots, blocks=blocks, crossing_terms=0,
                    energy_tol=args.energy_tol, patience=None, window=None,
                    local_results=results, optimization_energy=sum(r["energy"] for r in results),
                    final_readout_energy=float(energies.mean()),
                    final_readout_standard_error=float(energies.std(ddof=1) / np.sqrt(args.shots)) if args.shots > 1 else None,
                    runtime_jobs=engine.jobs, submitted_shots=engine.submitted_shots,
                    energy_evaluations=engine.evaluations, energy_evaluation_time_s=engine.evaluation_seconds,
                    duration_s=time.perf_counter() - started,
                    session_id=session.session_id if session else None)
                json_write(directory / "summary.json", summary)
                print(f"{pattern}: fresh readout energy={summary['final_readout_energy']:.6f}; jobs={engine.jobs}")
            except BaseException as exc:
                json_write(directory / "interrupted.json", dict(error_type=type(exc).__name__,
                    jobs=engine.jobs, submitted_shots=engine.submitted_shots,
                    note="Submitted job IDs are in jobs.jsonl. No automatic resubmission was attempted."))
                raise
            finally:
                total_jobs += engine.jobs
                engine.close()
    print(f"Done. Runtime jobs submitted: {total_jobs}")
    return output


def main():
    try:
        args = configured_args(parser)
        if args.protein_list is not None:
            run_batch(args, run)
        else:
            run(args)
    except (ValueError, RuntimeError) as exc:
        print(f"IBM execution error: {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
