"""Save an IBM account locally without putting its API key in command history."""
import argparse
from getpass import getpass
import os
from qiskit_ibm_runtime import QiskitRuntimeService

p = argparse.ArgumentParser()
p.add_argument('--instance', required=True, help='IBM Quantum instance CRN')
p.add_argument('--name', default='heron')
p.add_argument('--overwrite', action='store_true')
args = p.parse_args()
token = os.environ.get('IBM_QUANTUM_TOKEN') or getpass('IBM Quantum API key (hidden): ')
if not token.strip():
    raise SystemExit('Empty API key; no account saved')
QiskitRuntimeService.save_account(channel='ibm_quantum_platform', token=token,
    instance=args.instance, name=args.name, overwrite=args.overwrite)
print(f'Saved account alias: {args.name}. Use --account {args.name} with run_ibm.sh.')
