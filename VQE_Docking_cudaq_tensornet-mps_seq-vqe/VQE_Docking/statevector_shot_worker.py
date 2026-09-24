"""Native CUDA-Q statevector sampling, with one persistent RNG owner per GPU."""
from __future__ import annotations
import json
import os
from pathlib import Path
import time
import traceback


def qiskit_order_counts(cudaq_counts, qubits):
    """CUDA-Q sample strings list q0 first; our Pauli labels list q0 last."""
    counts = {}
    for bits, count in cudaq_counts.items():
        if len(bits) != qubits or set(bits) - {'0', '1'}:
            raise ValueError(f'Unexpected CUDA-Q sample register: {bits!r}')
        if int(count) < 0:
            raise ValueError('Negative sample count')
        counts[bits[::-1]] = int(count)
    return counts


def statevector_gpu_worker(connection, uuid, block_list, precision, directory):
    # Import CUDA only after pinning this process to one physical device.
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    samples = []
    try:
        import cudaq
        from dense_scaling_backends import cudaq_kernel, energy_from_counts
        from dense_scaling_common import file_digest
        cudaq.set_target('nvidia', option=precision)
        if cudaq.num_available_gpus() != 1 or cudaq.get_target().num_qpus() != 1:
            raise RuntimeError('Each statevector sampler must see exactly one GPU')
        kernels = {b['block']: cudaq_kernel(cudaq, b['num_qubits']) for b in block_list}
        lookup = {b['block']: b for b in block_list}
        names = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                        if 'libnvqir-' in line and '.so' in line})
        plugins = [p for p in names if 'custatevec' in p or 'cusvsim' in p]
        if not plugins:
            raise RuntimeError('No native CUDA-Q statevector plugin loaded; CPU fallback is disabled')
        for b, kernel in kernels.items():
            (Path(directory)/f'statevector_{uuid}_partition_{b}.mlir').write_text(str(kernel))
        connection.send(dict(ready=True, uuid=uuid, simulator='CUDA-Q nvidia',
            representation='statevector', precision=precision, cudaq_module=cudaq.__file__,
            loaded_plugins=[dict(path=p,sha256=file_digest(p)) for p in plugins]))
        while True:
            request = connection.recv()
            if request is None:
                break
            start = time.perf_counter()
            b = lookup[request['block']]
            shots = request['shots']
            if shots <= 0:
                raise ValueError('Sampled statevector requires positive shard shots')
            cudaq.set_random_seed(request['seed'])
            sample_start = time.perf_counter()
            result = cudaq.sample(kernels[b['block']], request['parameters'], shots_count=shots)
            sample_wall = time.perf_counter()-sample_start
            reduce_start = time.perf_counter()
            counts = qiskit_order_counts(result, b['num_qubits'])
            terms = [b['terms'][i] for i in request['term_indices']]
            if any(set(label)-{'I','Z'} for label, _ in terms):
                raise ValueError('Shared Z samples require I/Z Hamiltonians')
            energy = energy_from_counts(counts, terms, shots)
            response = dict(energy=energy, simulation_and_sampling_wall_s=sample_wall,
                reduction_wall_s=time.perf_counter()-reduce_start,
                worker_call_wall_s=time.perf_counter()-start, physical_shots=sum(counts.values()),
                unique_bitstrings=len(counts), measured_qubits=b['num_qubits'], seed=request['seed'], uuid=uuid)
            samples.append(dict(request=request, counts=counts, bit_order='q[n-1] ... q[0]'))
            connection.send(response)
    except BaseException:
        error = traceback.format_exc()
        print(error, flush=True)
        try:
            connection.send(dict(error=error))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        # Evidence is written after timed calls, not on the sampling path.
        with (Path(directory)/f'statevector_samples_{uuid}.jsonl').open('w') as stream:
            for sample in samples:
                stream.write(json.dumps(sample)+'\n')
        connection.close()
