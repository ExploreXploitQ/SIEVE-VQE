"""Batch-selection tests; no remote account access or hardware jobs."""
from argparse import Namespace
from pathlib import Path
import json
import os
import tempfile
from unittest.mock import patch

from ibm_hardware.batch import load_proteins, run_batch
from ibm_hardware.cli import parser, run
from ibm_hardware.config import configured_args


def main():
    root = Path(__file__).resolve().parent.parent
    assert load_proteins(root / 'ibm_proteins.py') == [('DGPHGM', '1e2k')]
    with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {}, clear=True):
        directory = Path(td)
        catalog = directory / 'catalog.py'
        lines = (root / 'ibm_proteins.py').read_text().splitlines()
        catalog.write_text('\n'.join(line.replace('    # (', '    (', 1) for line in lines))
        assert len(load_proteins(catalog)) == 55
        catalog.write_text('PROTEINS = [\n("DGPHGM", "1e2k"),\n# ("SIHSYS", "1hdq"),\n("VKDRS", "3ckz"),\n]\n')
        config = directory / 'config.toml'
        config.write_text('[run]\nmode="fake"\nshots=1000\nenergy_tol=1.0\n')
        argv = ['--config', str(config), '--algorithm', 'sieve-vqe', '--protein-list', str(catalog)]
        args = configured_args(parser, argv)
        assert args.protein_list == catalog and args.sequence is None
        assert args.patterns == ['linear'] and args.shots == 1000 and args.energy_tol == 1.0
        single = configured_args(parser, argv + ['--sequence=VKDRS', '--protein-id', 'single'])
        assert single.protein_list is None and single.protein_id == 'single'
        args.output = directory / 'batch'
        args.max_jobs = 3
        calls = []
        def fake_run(current):
            calls.append((current.protein_id, current.sequence, current.max_jobs))
            child = current.output / 'linear'
            child.mkdir(parents=True)
            job_id = current.protein_id
            (child / 'jobs.jsonl').write_text('\n'.join(json.dumps(dict(job_id=job_id, status=s)) for s in ('submitted', 'completed')))
            return current.output
        run_batch(args, fake_run)
        assert calls == [('1e2k','DGPHGM',3), ('3ckz','VKDRS',2)]
        summary = json.loads((args.output / 'batch_summary.json').read_text())
        assert summary['status'] == 'completed' and summary['runtime_jobs'] == 2
        assert all(p['status'] == 'completed' for p in summary['proteins'])
        args.output = directory / 'budget'
        args.max_jobs = 1
        calls.clear()
        try:
            run_batch(args, fake_run)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Batch budget was not enforced')
        assert len(calls) == 1
        for invalid in ['PROTEINS = []', 'PROTEINS = [("VKDRS", "x"), ("DGPHGM", "x")]', 'PROTEINS = [("XXX", "x")]', 'PROTEINS = [("VKDRS", "../x")]', 'PROTEINS = __import__("os").getcwd()']:
            catalog.write_text(invalid)
            try:
                load_proteins(catalog)
            except ValueError:
                pass
            else:
                raise AssertionError('Invalid protein list accepted')
        catalog.write_text('PROTEINS = [("DGPHGM", "1e2k"), ("VKDRS", "3ckz")]')
        args = configured_args(parser, argv + ['--dry-run', '--output', str(directory/'compile')])
        with patch('ibm_hardware.cli.QiskitRuntimeService', side_effect=AssertionError('Remote access')):
            run_batch(args, run)
        summary = json.loads((args.output / 'batch_summary.json').read_text())
        assert summary['status'] == 'compiled' and summary['runtime_jobs'] == 0
        assert (args.output/'1e2k/linear/compiled_plan.json').is_file()
        assert (args.output/'3ckz/linear/compiled_plan.json').is_file()
    print('PASS all 55 entries, comments, CLI overrides, sequential outputs, total budget, invalid lists, two-protein offline compilation')


if __name__ == '__main__':
    main()
