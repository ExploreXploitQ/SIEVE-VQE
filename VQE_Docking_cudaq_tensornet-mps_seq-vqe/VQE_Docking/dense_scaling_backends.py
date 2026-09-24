"""Native CUDA-Q mqpu statevectors and genuine Aer GPU density matrices.

No noise channel is introduced. Density matrices are evolved explicitly even
for pure inputs; this is not a statevector-trajectory simulation.
"""
from __future__ import annotations

import importlib.metadata
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback

from dense_scaling_common import file_digest


def spin_operator(cudaq, terms):
    result = None
    for label, coefficient in terms:
        term = None
        for q, letter in enumerate(reversed(label)):
            if letter == "I":
                continue
            if letter != "Z":
                raise ValueError("This protein benchmark expects I/Z Hamiltonians")
            term = cudaq.spin.z(q) if term is None else term * cudaq.spin.z(q)
        term = cudaq.spin.i(0) if term is None else term
        weighted = float(coefficient)*term
        result = weighted if result is None else result + weighted
    return result if result is not None else 0.0*cudaq.spin.i(0)


def cudaq_kernel(cudaq, n):
    kernel, parameters = cudaq.make_kernel(list)
    qubits = kernel.qalloc(n)
    p = 0
    for layer in range(5):
        for q in range(n):
            kernel.ry(parameters[p], qubits[q])
            kernel.rz(parameters[p+1], qubits[q])
            p += 2
        if layer < 4:
            for q in range(n-1):
                kernel.cx(qubits[q], qubits[q+1])
    return kernel


class StatevectorBackend:
    def __init__(self, block_list, job, directory):
        import cudaq
        self.cudaq = cudaq
        cudaq.set_target("nvidia", option="mqpu," + job["precision"])
        if cudaq.get_target().num_qpus() != job["gpus"] or cudaq.num_available_gpus() != job["gpus"]:
            raise RuntimeError("CUDA-Q mqpu did not expose one QPU per requested GPU")
        self.kernels = {b["block"]: cudaq_kernel(cudaq, b["num_qubits"]) for b in block_list}
        self.operators = {}
        self.blocks = {b["block"]: b for b in block_list}
        for b, kernel in self.kernels.items():
            (directory / f"block_{b}.mlir").write_text(str(kernel))
        self.evidence = dict(simulator="CUDA-Q nvidia mqpu", representation="statevector",
                             precision=job["precision"], logical_qpus=job["gpus"],
                             cudaq_module=cudaq.__file__, measurement="analytic expectation, shots_count=-1",
                             gate_noise=False, memory_pooling=False)

    def prepare(self, block, tasks):
        for task in tasks:
            key = (block["block"], tuple(task["term_indices"]))
            if key not in self.operators:
                self.operators[key] = spin_operator(self.cudaq, [block["terms"][i] for i in task["term_indices"]])

    def submit(self, block, parameters, task, seed):
        start = time.perf_counter()
        future = self.cudaq.observe_async(self.kernels[block["block"]],
            self.operators[(block["block"], tuple(task["term_indices"]))], parameters,
            qpu_id=task["qpu"], shots_count=-1)
        return (future, start)

    def collect(self, handle):
        future, start = handle
        energy = float(future.get().expectation())
        return energy, dict(completion_latency_s=time.perf_counter()-start)

    def finish_evidence(self):
        names = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                        if "libnvqir-" in line and ".so" in line})
        state_plugins = [p for p in names if "custatevec" in p or "cusvsim" in p]
        if not state_plugins:
            raise RuntimeError("Statevector plugin was not found in process mappings")
        self.evidence["loaded_plugins"] = [{"path": p, "sha256": file_digest(p)} for p in state_plugins]
        return self.evidence

    def close(self):
        pass  # No MPI initialization/finalization: mqpu uses local worker threads.


def aer_circuit(n, measured=True):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    parameters = ParameterVector("theta", 10*n)
    circuit = QuantumCircuit(n)
    p = 0
    for layer in range(5):
        for q in range(n):
            circuit.ry(parameters[p], q)
            circuit.rz(parameters[p+1], q)
            p += 2
        if layer < 4:
            for q in range(n-1):
                circuit.cx(q, q+1)
    if measured:
        circuit.measure_all()
    return circuit, parameters


def energy_from_counts(counts, terms, shots):
    if sum(counts.values()) != shots:
        raise ValueError("Simulator returned the wrong number of measurement shots")
    masks = [(int(''.join('1' if c == 'Z' else '0' for c in label), 2), c)
             for label, c in terms]
    return math.fsum(count*math.fsum(c * (-1 if (int(bitstring.replace(' ', ''), 2) & mask).bit_count() % 2 else 1)
                                   for mask, c in masks)
                     for bitstring, count in counts.items()) / shots


def aer_gpu_worker(connection, uuid, block_list, precision, directory):
    """One persistent isolated process per GPU; CUDA is imported after masking."""
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    samples = []
    try:
        import qiskit_aer
        from qiskit_aer import AerSimulator
        if "GPU" not in AerSimulator().available_devices():
            raise RuntimeError("GPU density matrices require qiskit-aer-gpu; CPU fallback is disabled")
        simulator = AerSimulator(method="density_matrix", device="GPU",
            precision="double" if precision == "fp64" else "single",
            max_parallel_threads=1, max_parallel_experiments=1, max_parallel_shots=1,
            blocking_enable=False, enable_truncation=False)
        circuits = {b["block"]: aer_circuit(b["num_qubits"]) for b in block_list}
        lookup = {b["block"]: b for b in block_list}
        from qiskit_aer.backends import controller_wrappers
        binary = Path(controller_wrappers.__file__)
        connection.send(dict(ready=True, uuid=uuid, simulator_module=qiskit_aer.__file__,
                             version=importlib.metadata.version("qiskit-aer-gpu"),
                             simulator_binary=str(binary), simulator_binary_sha256=file_digest(binary)))
        while True:
            request = connection.recv()
            if request is None:
                break
            start = time.perf_counter()
            block = lookup[request["block"]]
            circuit, params = circuits[request["block"]]
            bound = circuit.assign_parameters(dict(zip(params, request["parameters"])))
            bind_wall = time.perf_counter()-start
            simulation_start = time.perf_counter()
            result = simulator.run(bound, shots=request["shots"], seed_simulator=request["seed"]).result()
            simulation_wall = time.perf_counter()-simulation_start
            if not result.success or not result.results[0].success:
                raise RuntimeError(f"Aer simulation failed: {result}")
            metadata = result.results[0].metadata
            if metadata.get("method") != "density_matrix" or metadata.get("device") != "GPU":
                raise RuntimeError(f"Wrong simulator representation/device: {metadata}")
            counts = result.get_counts(0)
            reduce_start = time.perf_counter()
            terms = [block["terms"][i] for i in request["term_indices"]]
            energy = energy_from_counts(counts, terms, request["shots"])
            reduce_wall = time.perf_counter()-reduce_start
            response = dict(energy=energy, bind_wall_s=bind_wall,
                simulation_and_sampling_wall_s=simulation_wall, reduction_wall_s=reduce_wall,
                worker_call_wall_s=time.perf_counter()-start, metadata=metadata,
                physical_shots=sum(counts.values()), unique_bitstrings=len(counts),
                measured_qubits=block["num_qubits"], seed=request["seed"], uuid=uuid)
            # Flush after timing finishes, so filesystem latency is excluded.
            samples.append(dict(request=request, counts=counts))
            connection.send(response)
    except BaseException:
        error = traceback.format_exc()
        print(error, flush=True)
        try:
            connection.send(dict(error=error))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        import json
        with (Path(directory) / f"density_samples_{uuid}.jsonl").open("w") as stream:
            for sample in samples:
                stream.write(json.dumps(sample) + "\n")
        connection.close()


class DensityMatrixBackend:
    def __init__(self, block_list, job, directory, worker_target=aer_gpu_worker):
        self.processes, self.connections, self.evidence_rows = [], [], []
        self.timeout = job["timeout_s"]
        ctx = mp.get_context("spawn")
        try:
            for uuid in job["gpu_uuids"]:
                parent, child = ctx.Pipe()
                process = ctx.Process(target=worker_target,
                    args=(child, uuid, block_list, job["precision"], str(directory)))
                process.start()
                child.close()
                self.processes.append(process)
                self.connections.append(parent)
            for connection in self.connections:
                response = self.receive(connection)
                if not response.get("ready"):
                    raise RuntimeError("GPU sampling worker did not initialize")
                self.evidence_rows.append(response)
        except BaseException:
            self.close()
            raise

    def receive(self, connection):
        if not connection.poll(self.timeout):
            raise TimeoutError("GPU sampling worker timed out")
        response = connection.recv()
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def prepare(self, block, tasks):
        pass

    def submit(self, block, parameters, task, seed):
        connection = self.connections[task["qpu"]]
        connection.send(dict(block=block["block"], parameters=parameters,
                             term_indices=task["term_indices"], shots=task["shots"], seed=seed))
        return connection, time.perf_counter()

    def collect(self, handle):
        connection, start = handle
        response = self.receive(connection)
        response["completion_latency_s"] = time.perf_counter()-start
        return response.pop("energy"), response

    def finish_evidence(self):
        return dict(simulator="Qiskit Aer GPU", representation="density_matrix", workers=self.evidence_rows,
                    gate_noise=False, memory_pooling=False, cpu_fallback=False,
                    measurement="1000 shots per term, shared Z-basis samples within each Hamiltonian batch")

    def close(self):
        for connection in self.connections:
            try:
                connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
        for connection in self.connections:
            connection.close()


class StatevectorShotsBackend(DensityMatrixBackend):
    """Persistent per-GPU CUDA-Q processes with independent RNG streams."""
    def __init__(self, block_list, job, directory):
        from statevector_shot_worker import statevector_gpu_worker
        if job["shots"] != 1000:
            raise ValueError("Sampled statevector benchmark requires 1000 shots per partition")
        super().__init__(block_list, job, directory, worker_target=statevector_gpu_worker)

    def finish_evidence(self):
        return dict(simulator="CUDA-Q nvidia", representation="statevector",
                    workers=self.evidence_rows, gate_noise=False, memory_pooling=False,
                    cpu_fallback=False, measurement="1000 shared Z-basis samples per partition; shot-weighted reduction",
                    rng="independent deterministic seed per evaluation, partition and shot shard",
                    execution="one persistent native statevector process per physical GPU")


def make_backend(block_list, job, directory):
    if job["backend"] == "statevector":
        cls = StatevectorShotsBackend if job["shots"] else StatevectorBackend
    else:
        cls = DensityMatrixBackend
    return cls(block_list, job, directory)
