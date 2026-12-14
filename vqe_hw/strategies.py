"""Load the saved SIEVE circuits, parameters and full Hamiltonian for one evaluation."""
import hashlib
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import circuits as C
from .hamiltonian import DiagonalHamiltonian, product_moment

class MissingInformation(Exception):
    """The saved outputs do not determine the final state."""


@dataclass
class Experiment:
    name: str
    circuit: object                # QuantumCircuit without measurements
    qubits: Tuple[int, ...]        # logical qubit of each circuit qubit


@dataclass
class Spec:
    method: str
    case: str
    protein_id: str
    num_qubits: int
    hamiltonian: DiagonalHamiltonian
    kind: str
    experiments: List[Experiment]
    combine: Callable              # list of moment oracles (one per experiment) -> energy
    references: Dict[str, float]   # energies the GPU recorded for these parameters
    primary_reference: str
    shots: int                     # GPU run shots (-1 = exact expectations)
    full_state: Optional[Callable] = None   # () -> n-qubit circuit of the whole state (exact check)
    notes: List[str] = field(default_factory=list)
    extra: Dict = field(default_factory=dict)


def _json(path):
    return json.loads(Path(path).read_text())


def find_state_dir(case: Path) -> Path:
    found = sorted(Path(case).glob('Result/process_data/*/*/analytic_saved_state.json'))
    if not found:
        raise MissingInformation(f'No analytic_saved_state.json under {case}/Result/process_data')
    if len(found) > 1:
        raise MissingInformation(f'Several saved states under {case}: {[str(f) for f in found]}')
    return found[0].parent


def _parameters(state_dir: Path, analytic: dict, protein: str) -> np.ndarray:
    npy = state_dir/'Optimized_Parameters'/f'final_params_{protein}.npy'
    if not npy.exists():
        raise MissingInformation(f'Missing {npy}')
    params = np.load(npy, allow_pickle=False).astype(float).reshape(-1)
    saved = np.asarray(analytic.get('parameters', []), dtype=float)
    if saved.size and not np.array_equal(saved, params):
        raise MissingInformation('final_params .npy differs from analytic_saved_state parameters')
    if not np.isfinite(params).all():
        raise MissingInformation('Non-finite parameters')
    return params


def _references(case: Path, state_dir: Path, analytic: dict, protein: str) -> Dict[str, float]:
    refs = {}
    ck = analytic.get('checkpoint') or {}
    if isinstance(ck.get('energy'), (int, float)):
        refs['checkpoint.energy'] = float(ck['energy'])
    st = ck.get('state') or {}
    for key in ('best_energy', 'global_best_energy', 'stage_best_energy', 'reported_energy'):
        if isinstance(st.get(key), (int, float)):
            refs[f'checkpoint.state.{key}'] = float(st[key])
    for txt in sorted((state_dir/'System_Energy').glob('*.txt')) if (state_dir/'System_Energy').exists() else []:
        if txt.name.startswith(('lowest_optimized_energy', 'corrected_energy')):
            try:
                refs[f'System_Energy/{txt.name}'] = float(txt.read_text().split()[-1])
            except (ValueError, IndexError):
                pass
    summary = Path(case)/'energy_summary.json'
    if summary.exists():
        s = _json(summary)
        if isinstance(s.get('lowest_full_energy'), (int, float)):
            refs['energy_summary.lowest_full_energy'] = float(s['lowest_full_energy'])
    return refs


def _full(h):
    return lambda m: h.energy(m[0])


def _product(h, blocks):
    return lambda m: h.energy(product_moment(blocks, m))


# --- fixed-ansatz strategies ------------------------------------------------------------------

def load_sieve(method, case, state_dir, analytic, params, h, protein):
    n = h.num_qubits
    saved = _json(state_dir/'saved_state.json') if (state_dir/'saved_state.json').exists() else {}
    blocks = saved.get('blocks') or analytic.get('_hamiltonian_blocks_cache')
    if not blocks:
        raise MissingInformation('SIEVE blocks not saved')
    if sorted(q for block in blocks for q in block) != list(range(n)):
        raise MissingInformation('SIEVE blocks must cover every qubit once')
    if saved.get('global_refinement') or analytic.get('global_refinement'):
        raise MissingInformation('global refinement layers are not described by the saved state')
    reps = int(saved.get('reps', analytic.get('reps')))
    ent = str(saved.get('entanglement', analytic.get('entanglement')))
    su2 = tuple(saved.get('su2_gates') or analytic.get('su2_gates') or ('ry', 'rz'))
    order = saved.get('parameter_order') or analytic.get('param_order')
    index = {(int(q), int(layer), int(g)): i for i, (_n, q, layer, g) in enumerate(order)}
    # The exported vector is the best state (checkpoint best_block_params); _block_params is the
    # solver's last working iterate and may differ, so it is only compared, not used.
    best = ((analytic.get('checkpoint') or {}).get('state') or {}).get('best_block_params')
    parts, notes = [], []
    for b, block in enumerate(blocks):
        local = [params[index[(int(block[i]), layer, g)]]
                 for layer in range(reps + 1) for i in range(len(block)) for g in range(len(su2))]
        if best is not None and not np.array_equal(local, np.asarray(best[b], dtype=float)):
            raise MissingInformation(f'block {b}: exported parameters differ from checkpoint best_block_params')
        parts.append(Experiment(f'block{b}', C.efficient_su2(len(block), local, reps=reps, entanglement=ent,
                                                              su2_gates=su2), tuple(int(q) for q in block)))
    return dict(kind='product', experiments=parts, combine=_product(h, [e.qubits for e in parts]),
                full_state=lambda: C.embed(n, [(e.qubits, e.circuit) for e in parts]), notes=notes,
                primary='checkpoint.state.best_energy')


def load_adapt(method, case, state_dir, analytic, params, h, protein):
    n = h.num_qubits
    path = state_dir/'saved_state.json'
    if not path.exists():
        raise MissingInformation('saved_state.json (selected operators and blocks) not saved')
    saved = _json(path)
    if not saved.get('reference_state', '').startswith('Hadamard'):
        raise MissingInformation(f"Unexpected ADAPT reference state {saved.get('reference_state')!r}")
    if saved.get('cross_block_operator_indices'):
        ops = [tuple(o) for o in saved['selected_ops']]
        qc = C.adapt_unitary(n, params, ops)
        return dict(kind='full', experiments=[Experiment('state', qc, tuple(range(n)))], combine=_full(h),
                    full_state=lambda: qc, notes=['operators cross blocks: one full-width circuit'],
                    primary='checkpoint.energy')
    parts = []
    for b, block in enumerate(saved['block_circuits']):
        qubits = tuple(int(q) for q in block['qubits'])
        ops = [(g, a, c) for g, a, c in block['selected_ops']]
        parts.append(Experiment(f'block{b}', C.adapt_unitary(len(qubits), params[block['parameter_indices']], ops), qubits))
    covered = sorted(q for e in parts for q in e.qubits)
    if covered != list(range(n)):
        raise MissingInformation('ADAPT blocks do not cover every qubit once')
    kind = 'product' if len(parts) > 1 else 'full'
    return dict(kind=kind, experiments=parts, combine=_product(h, [e.qubits for e in parts]),
                full_state=lambda: C.embed(n, [(e.qubits, e.circuit) for e in parts]),
                primary='checkpoint.energy')


LOADERS = {'sieve-vqe': load_sieve, 'sieve-adapt-vqe': load_adapt}


def load_case(case) -> Spec:
    """case: a run folder holding job.json and Result/process_data/<strategy>/<protein>/."""
    case = Path(case)
    job = _json(case/'job.json')
    method, protein = job['method'], job['protein_id']
    if method not in LOADERS:
        raise MissingInformation(f'Unsupported strategy: {method}')
    state_dir = find_state_dir(case)
    if not (state_dir/'COMPLETED.json').exists():
        raise MissingInformation('run not complete (no COMPLETED.json)')
    analytic = _json(state_dir/'analytic_saved_state.json')
    if analytic.get('method', method) != method:
        raise MissingInformation(f"saved method {analytic.get('method')} differs from job {method}")
    hfile = state_dir/'analytic_hamiltonian.json'
    if hashlib.sha256(hfile.read_bytes()).hexdigest() != analytic.get('hamiltonian_sha256'):
        raise MissingInformation('Saved Hamiltonian checksum mismatch')
    h = DiagonalHamiltonian.load(hfile)
    params = _parameters(state_dir, analytic, protein)
    built = LOADERS[method](method, case, state_dir, analytic, params, h, protein)
    for e in built['experiments']:
        if e.circuit.num_qubits != len(e.qubits):
            raise MissingInformation(f'{e.name}: circuit width differs from its qubit list')
    refs = _references(case, state_dir, analytic, protein)
    return Spec(method=method, case=str(case), protein_id=protein, num_qubits=h.num_qubits, hamiltonian=h,
                kind=built['kind'], experiments=built['experiments'], combine=built['combine'],
                references=refs, primary_reference=built.get('primary', 'checkpoint.energy'),
                shots=int(analytic.get('shots', -1)), full_state=built.get('full_state'),
                notes=built.get('notes', []), extra=built.get('extra', {}))
