#!/usr/bin/env python3
"""Evaluate saved SIEVE GPU cases in one IBM SamplerV2 job without optimization."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from vqe_hw import hardware
from vqe_hw.strategies import load_case


def finish(record, specs, counts, path):
    shots = record['shots_per_circuit']
    if len(counts) != record['circuits'] or any(sum(c.values()) != shots for c in counts):
        raise ValueError('Unexpected number of results or shots')
    for row, spec in zip(record['cases'], specs, strict=True):
        start, stop = row['pub_range']
        subset = counts[start:stop]
        row['counts'] = subset
        row['hardware_energy'] = hardware.energy_from_counts(spec, subset)['energy']
        print(spec.method, spec.protein_id, row['hardware_energy'])
    record['status'] = 'completed'
    hardware.save_json(path, record)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case', action='append', type=Path, help='GPU run containing job.json. Repeat for multiple cases.')
    ap.add_argument('--config', type=Path, default=hardware.DEFAULT_CONFIG)
    ap.add_argument('--backend')
    ap.add_argument('--shots', type=int, default=1000)
    ap.add_argument('--fake', action='store_true', help='Use the offline FakeMarrakesh backend')
    ap.add_argument('--no-wait', action='store_true', help='Return after recording the real job ID')
    action = ap.add_mutually_exclusive_group()
    action.add_argument('--submit', action='store_true', help='Execute the compiled circuits')
    action.add_argument('--collect', type=Path, help='Fetch an earlier job using its run.json')
    args = ap.parse_args()
    if args.collect:
        if args.fake or args.case or args.no_wait:
            ap.error('--collect uses the hardware and cases recorded in run.json')
        record = json.loads(args.collect.read_text())
        if record['status'] != 'submitted' or record['fake']:
            ap.error('Expected a submitted hardware job')
        backend = hardware.real_backend(args.config, record['backend'])
        job = backend.service.job(record['job_id'])
        specs = [load_case(row['case']) for row in record['cases']]
        finish(record, specs, hardware.job_counts(job.result()), args.collect)
        return
    if not args.case or args.shots <= 0:
        ap.error('Provide at least one --case and a positive shot count')
    if args.no_wait and (not args.submit or args.fake):
        ap.error('--no-wait requires a real --submit')
    specs = [load_case(path.resolve()) for path in args.case]
    backend = hardware.fake_heron() if args.fake else hardware.real_backend(args.config, args.backend)
    circuits = []
    record = dict(backend=backend.name, fake=args.fake, shots_per_circuit=args.shots,
                  cases=[], status='compiled')
    for spec in specs:
        isa, facts = hardware.compile_experiments(spec, backend)
        record['cases'].append(dict(case=spec.case, method=spec.method, protein=spec.protein_id,
            qubits=spec.num_qubits, compiled=facts, pub_range=[len(circuits), len(circuits)+len(isa)],
            checkpoint_energy=spec.references.get(spec.primary_reference)))
        circuits.extend(isa)
    record['circuits'] = len(circuits)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    path = Path(__file__).resolve().parent/'hardware_runs'/stamp/'run.json'
    hardware.save_json(path, record)
    print(f'{backend.name}, {len(circuits)} circuits x {args.shots} shots. Record at {path}', flush=True)
    if not args.submit:
        print('Dry run complete. No jobs submitted.')
        return
    job = hardware.run_sampler(backend, circuits, args.shots, tags=['sieve-replay'])
    record.update(job_id=job.job_id(), status='submitted')
    hardware.save_json(path, record)
    print(f'Job {job.job_id()}', flush=True)
    if not args.no_wait:
        finish(record, specs, hardware.job_counts(job.result()), path)


if __name__ == '__main__':
    main()
