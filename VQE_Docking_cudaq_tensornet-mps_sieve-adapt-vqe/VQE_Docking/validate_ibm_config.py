"""Offline configuration and credential-routing checks; submits no QPU jobs."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch, Mock

from ibm_hardware.cli import parser, connect, run
from ibm_hardware.config import configured_args, load_config


def main():
    with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
        path = Path(directory) / 'account.toml'
        sentinel = 'test-only-secret-never-log'
        path.write_text('[ibm]\nbackend="ibm_test"\ntoken="' + sentinel + '"\ninstance="test-crn"\n'
                        '[run]\nsequence="VKDRS"\nprotein_id="configured"\nshots=1000\nenergy_tol=1.0\n')
        args = configured_args(parser, ['--config', str(path), '--algorithm', 'sieve-vqe'])
        assert args.backend == 'ibm_test' and args.sequence == 'VKDRS'
        assert args.shots == 1000 and args.energy_tol == 1
        service = Mock()
        service.backend.return_value.configuration.return_value.simulator = False
        service.backend.return_value.status.return_value.operational = True
        with patch('ibm_hardware.cli.QiskitRuntimeService', return_value=service) as runtime:
            connect(args)
            assert runtime.call_args.kwargs == dict(channel='ibm_quantum_platform', token=sentinel, instance='test-crn')
        with patch.dict(os.environ, {'IBM_ACCOUNT': 'saved', 'IBM_BACKEND': 'env_backend'}):
            env = configured_args(parser, ['--config', str(path), '--algorithm', 'sieve-vqe', '--backend', 'cli_backend', '--shots', '2000'])
            assert env.backend == 'cli_backend' and env.account == 'saved' and env.shots == 2000
            with patch('ibm_hardware.cli.QiskitRuntimeService', return_value=service) as runtime:
                runtime.saved_accounts.return_value = {'saved': {}}
                connect(env)
                assert runtime.call_args.kwargs == dict(name='saved', instance='test-crn')
        # Real offline compile and metadata output, with a token present in config.
        args = configured_args(parser, ['--config', str(path), '--algorithm', 'sieve-vqe', '--mode', 'fake', '--dry-run', '--output', str(Path(directory)/'result')])
        with patch('ibm_hardware.cli.QiskitRuntimeService', side_effect=AssertionError('Remote account access')), contextlib.redirect_stdout(io.StringIO()):
            output = run(args)
        artifacts = '\n'.join(p.read_text() for p in output.rglob('*.json'))
        assert sentinel not in artifacts and '_ibm_token' not in artifacts
        path.write_text('[ibm]\ntoken="' + sentinel)  # Bad TOML must not echo token.
        try:
            load_config(path)
        except ValueError as exc:
            assert sentinel not in str(exc)
        else:
            raise AssertionError('Malformed TOML accepted')
        path.write_text('[run]\nsequence="VKDRS"\nmode="invalid"\n')
        try:
            configured_args(parser, ['--config', str(path), '--algorithm', 'sieve-vqe'])
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid mode accepted')
    print('PASS config loading, CLI/environment overrides, token/saved-account routing, offline compile, secret redaction')


if __name__ == '__main__':
    main()
