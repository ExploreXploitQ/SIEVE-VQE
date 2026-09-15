"""CPU-only regression checks for scientific contracts and aggregation."""
import copy
import math
import unittest

import dense_scaling_common as c
from dense_scaling_backends import energy_from_counts
from fixed_partition_energy import exact_blocks


class DenseScalingTests(unittest.TestCase):
    def setUp(self):
        self.block = dict(block=0, num_qubits=3,
            terms=[["III", 7.0], ["IIZ", 2.0], ["IZI", -3.0], ["ZII", 0.5], ["ZZZ", 4.0]])

    def test_noiseless_batches_reconstruct_full_energy(self):
        term_values = {1:1.25, 2:-1.0, 3:0.15, 4:-0.6}
        for g in (1, 2, 4, 8):
            constant, tasks = c.task_layout(self.block, list(range(g)), "hamiltonian", 0)
            indices = [i for t in tasks for i in t["term_indices"]]
            self.assertEqual(sorted(indices), list(term_values))
            values = [sum(term_values[i] for i in t["term_indices"]) for t in tasks]
            self.assertAlmostEqual(c.aggregate(constant, tasks, values), 7+sum(term_values.values()))

    def test_fixed_1000_shots_per_term_in_all_modes(self):
        for mode in ("hamiltonian", "shots", "hybrid"):
            for g in (1, 2, 3, 4, 8):
                _, tasks = c.task_layout(self.block, list(range(g)), mode, 1000)
                for index in range(1, 5):
                    selected = [t for t in tasks if index in t["term_indices"]]
                    self.assertEqual(sum(t["shots"] for t in selected), 1000)
                    self.assertAlmostEqual(sum(t["weight"] for t in selected), 1)
                self.assertEqual(len({t["qpu"] for t in tasks}), len(tasks))

    def test_uneven_shots_use_weighted_mean(self):
        block = dict(self.block, terms=[["III", 7], ["IIZ", 1]])
        constant, tasks = c.task_layout(block, [0, 1, 2], "shots", 1000)
        self.assertEqual([t["shots"] for t in tasks], [334, 333, 333])
        self.assertAlmostEqual(c.aggregate(constant, tasks, [1, 0, -1]), 7.001)

    def test_three_gpu_hybrid_combines_both_parallel_axes(self):
        _, tasks = c.task_layout(self.block, [2,3,4], "hybrid", 1000)
        self.assertEqual([t['hamiltonian_batches'] for t in tasks], [2,2,2])
        self.assertEqual([t['shots'] for t in tasks], [500,500,1000])
        self.assertEqual({t['qpu'] for t in tasks}, {2,3,4})

    def test_eight_gpu_block_first_allocation(self):
        bs = [dict(self.block, block=i, num_qubits=q, term_count=100) for i,q in enumerate([25,36,36])]
        workload = dict(blocks=bs, partitioning=True)
        groups = c.allocate_groups(workload, 8)
        self.assertEqual(sorted(q for group in groups for q in group), list(range(8)))
        self.assertEqual(sorted(map(len,groups)), [2,3,3])
        for b, group in zip(bs, groups):
            for mode in ['hamiltonian','shots','hybrid']:
                _, tasks = c.task_layout(b, group, mode, 1000)
                self.assertEqual({t['qpu'] for t in tasks}, set(group))

    def test_constant_not_repeated_per_shard(self):
        constant, tasks = c.task_layout(dict(self.block, terms=[["III", 7]]), list(range(8)), "shots", 1000)
        self.assertEqual(c.aggregate(constant, tasks, []), 7)

    def test_density_bit_order_and_counts(self):
        # Qiskit counts are q2 q1 q0; q0=1 gives Z0=-1, Z1=+1.
        terms = [["III", 7], ["IIZ", 2], ["IZI", -3], ["ZII", 0.5]]
        self.assertAlmostEqual(energy_from_counts({"001": 1000}, terms, 1000), 2.5)
        with self.assertRaises(ValueError):
            energy_from_counts({"001": 999}, terms, 1000)

    def test_lossless_noncontiguous_blocks(self):
        terms = [["IIII", 5.0], ["IZIZ", 2.0], ["ZIZI", -1.0]]
        groups, local = exact_blocks(4, terms)
        self.assertEqual(groups, [[0, 2], [1, 3]])
        self.assertEqual(local, [[["II", 5.0], ["ZZ", 2.0]], [["ZZ", -1.0]]])

    def test_state_memory_is_independent_of_gpu_count(self):
        self.assertEqual(c.state_bytes(32, "statevector", "fp64"), 64*c.GIB)
        self.assertEqual(c.state_bytes(36, "statevector", "fp64"), 1024*c.GIB)
        self.assertEqual(c.state_bytes(14, "density_matrix", "fp64"), 4*c.GIB)
        self.assertEqual(c.state_bytes(17, "density_matrix", "fp64"), 256*c.GIB)

    def test_local_mean_not_whole_wall_divided_by_30(self):
        records = [[dict(elapsed_s=1), dict(elapsed_s=2), dict(elapsed_s=3)] for _ in range(10)]
        metrics = c.timing_metrics(records, [3.2]*10, 32.1)
        self.assertEqual(metrics["average_energy_evaluation_time_s"], 2)
        self.assertEqual(metrics["block_energy_evaluation_count"], 30)
        self.assertEqual(metrics["whole_protein_average_energy_evaluation_time_s"], 3.2)
        self.assertAlmostEqual(metrics["whole_protein_energy_evaluation_total_s"], 32)


if __name__ == "__main__":
    unittest.main()
