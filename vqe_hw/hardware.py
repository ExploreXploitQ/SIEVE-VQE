"""Compile a strategy's experiments for an IBM Heron backend and run ONE energy evaluation.

One energy evaluation = one SamplerV2 job holding one PUB per experiment circuit, each measured in
the Z basis once with `shots` shots. The strategy's own energy formula (Spec.combine) is applied to
the returned counts. No optimization is done on hardware.
"""
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional

import numpy as np

from .hamiltonian import CountsMoments

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / Path('VQE_Docking_cudaq_tensornet-mps_sieve-vqe/ibm_config.toml')


def fake_heron():
    from qiskit_ibm_runtime.fake_provider import FakeMarrakesh   # Heron r2, 156 qubits
    return FakeMarrakesh()


def real_backend(config: Path = DEFAULT_CONFIG, backend_name: Optional[str] = None):
    """QiskitRuntimeService from ibm_config.toml (env IBM_* overrides); credentials are never printed."""
    import tomllib
    from qiskit_ibm_runtime import QiskitRuntimeService
    cfg = tomllib.loads(Path(config).read_text()).get('ibm', {}) if Path(config).exists() else {}
    account = os.environ.get('IBM_ACCOUNT') or cfg.get('account') or None
    token = os.environ.get('IBM_QUANTUM_TOKEN') or cfg.get('token') or None
    instance = os.environ.get('IBM_QUANTUM_INSTANCE') or cfg.get('instance') or None
    name = backend_name or os.environ.get('IBM_BACKEND') or cfg.get('backend')
    if not name:
        raise ValueError('No backend name (ibm_config.toml [ibm].backend or IBM_BACKEND)')
    if account:
        service = QiskitRuntimeService(name=account, instance=instance)
    elif token:
        service = QiskitRuntimeService(channel='ibm_quantum_platform', token=token, instance=instance)
    else:
        raise ValueError('No IBM credentials (saved account or token)')
    backend = service.backend(name)
    if backend.configuration().simulator:
        raise ValueError('Real hardware mode requires a QPU')
    return backend


def measured(circuit, clbits=None):
    """Measure qubit i into bit i of one register 'meas'; clbits > width pads it with unused bits so
    every PUB of a job has the same register width (mixed widths break the local Sampler)."""
    from qiskit import ClassicalRegister
    qc = circuit.copy()
    width = circuit.num_qubits
    creg = ClassicalRegister(max(width, clbits or 0), 'meas')
    qc.add_register(creg)
    qc.barrier()
    for i in range(width):
        qc.measure(i, creg[i])
    return qc


def compile_experiments(spec, backend, optimization_level=1, seed=0, clbits=None):
    """ISA circuits for the backend, plus per-circuit compile facts."""
    from qiskit.transpiler import generate_preset_pass_manager
    pm = generate_preset_pass_manager(optimization_level=optimization_level, backend=backend,
                                      seed_transpiler=seed)
    isa, facts = [], []
    target_ops = set(backend.target.operation_names)
    for e in spec.experiments:
        if e.circuit.num_qubits > backend.num_qubits:
            raise ValueError(f'{e.name}: {e.circuit.num_qubits} qubits > backend {backend.num_qubits}')
        t0 = time.time()
        out = pm.run(measured(e.circuit, clbits))
        ops = out.count_ops()
        bad = sorted(set(ops) - target_ops - {'measure', 'barrier'})
        if bad:
            raise ValueError(f'{e.name}: non-ISA operations after compilation: {bad}')
        two_q = sum(v for k, v in ops.items() if k in ('cz', 'ecr', 'cx'))
        facts.append(dict(experiment=e.name, logical_qubits=e.circuit.num_qubits,
                          logical_cx=int(e.circuit.count_ops().get('cx', 0)),
                          isa_two_qubit=int(two_q), isa_depth=int(out.depth()),
                          isa_ops={k: int(v) for k, v in ops.items()}, compile_seconds=round(time.time() - t0, 2)))
        isa.append(out)
    return isa, facts


def compact(isa):
    """Drop idle physical qubits so a compiled circuit can be simulated (gates unchanged)."""
    from qiskit import QuantumCircuit
    used = sorted({isa.find_bit(q).index for inst in isa.data for q in inst.qubits})
    index = {p: i for i, p in enumerate(used)}
    qc = QuantumCircuit(len(used), isa.num_clbits)
    for inst in isa.data:
        qc.append(inst.operation, [index[isa.find_bit(q).index] for q in inst.qubits],
                  [isa.find_bit(c).index for c in inst.clbits])
    return qc


def simulate_counts(isa_circuits, shots, seed=0) -> List[Dict[str, int]]:
    """Noiseless sampling of the compiled ISA circuits (what the QPU would run, without noise)."""
    from qiskit_aer import AerSimulator
    out = []
    for i, isa in enumerate(isa_circuits):
        qc = compact(isa)
        method = 'statevector' if qc.num_qubits <= 28 else 'matrix_product_state'
        res = AerSimulator(method=method, seed_simulator=seed + i).run(qc, shots=shots).result()
        out.append({k.replace(' ', ''): int(v) for k, v in res.get_counts().items()})
    return out


def trim(counts, width):
    """Keep each outcome's low `width` bits (bit i = qubit i); drops padding bits and spaces."""
    out = {}
    for key, value in counts.items():
        key = key.replace(' ', '')[-width:]
        out[key] = out.get(key, 0) + int(value)
    return out


def energy_from_counts(spec, counts_list):
    if len(counts_list) != len(spec.experiments):
        raise ValueError('Expected one measurement result per experiment')
    oracles = [CountsMoments(trim(c, e.circuit.num_qubits), e.circuit.num_qubits)
               for c, e in zip(counts_list, spec.experiments)]
    result = dict(energy=float(spec.combine(oracles)))
    return result


def bootstrap_sigma(spec, counts_list, repeats=40, seed=1):
    """Shot-noise standard deviation of the strategy's energy estimator (multinomial bootstrap)."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        resampled = []
        for counts in counts_list:
            keys = list(counts)
            p = np.asarray([counts[k] for k in keys], dtype=float)
            draw = rng.multinomial(int(p.sum()), p / p.sum())
            resampled.append({k: int(d) for k, d in zip(keys, draw) if d})
        values.append(energy_from_counts(spec, resampled)['energy'])
    return float(np.std(values, ddof=1))


class LocalJob:
    """Local stand-in for a Runtime job on a fake backend. Aer 0.17's noisy simulator returns wrong
    counts for every circuit after the first when several run together (from_backend noise model),
    so local runs execute one PUB at a time. Real QPUs run the PUBs of one job server-side."""

    def __init__(self, backend, circuits, shots):
        from qiskit_ibm_runtime import SamplerV2
        import uuid
        self._id = f'local-{uuid.uuid4()}'
        self._results = [SamplerV2(mode=backend).run([c], shots=int(shots)).result()[0] for c in circuits]

    def job_id(self):
        return self._id

    def result(self):
        return self._results

    def status(self):
        return 'DONE'


def run_sampler(backend, isa_circuits, shots, tags=None):
    """Submit ONE SamplerV2 job (one PUB per circuit) to a real backend; local fakes run per PUB."""
    from qiskit_ibm_runtime import SamplerV2
    if getattr(backend, 'service', None) is None:
        return LocalJob(backend, isa_circuits, shots)
    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = int(shots)
    if tags:
        try:
            sampler.options.environment.job_tags = list(tags)
        except AttributeError:
            pass
    job = sampler.run(list(isa_circuits))
    return job


def job_counts(result) -> List[Dict[str, int]]:
    return [pub.data.meas.get_counts() for pub in result]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)) + '\n')
    os.replace(tmp, path)
