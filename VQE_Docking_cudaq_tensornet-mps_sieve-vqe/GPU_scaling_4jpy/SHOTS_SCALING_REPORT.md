# `tensornet-mps-mqpu-shots` GPU scaling for 4jpy

## Workload and metric

- Protein: `DYLEAYGKGGVKAK` (`4jpy`)
- Sieve-VQE blocks: 25, 36, and 36 qubits
- One complete outer epoch
- Block objective evaluations: 252, 362, and 362; 976 total
- Shots per expectation: 1000
- Primary metric: measured wall time for the entire block-optimization phase divided by the sum of the iterations from all three blocks
- Speedup: 1-GPU block-phase wall time divided by the corresponding N-GPU wall time
- Efficiency: speedup divided by GPU count

## Results

| GPUs | Actual epoch wall (s) | Total iterations | Wall/iteration (s) | Speedup | Efficiency |
|---:|---:|---:|---:|---:|---:|
| 1 | 1225.601303 | 976 | 1.255739040 | 1.000000 | 1.000000 |
| 2 | 713.806516 | 976 | 0.731359135 | 1.716994 | 0.858497 |
| 3 | 519.393694 | 976 | 0.532165670 | 2.359677 | 0.786559 |
| 4 | 521.306235 | 976 | 0.534125241 | 2.351020 | 0.587755 |
| 5 | 512.988881 | 976 | 0.525603362 | 2.389138 | 0.477828 |
| 6 | 510.158451 | 976 | 0.522703331 | 2.402393 | 0.400399 |
| 7 | 510.211458 | 976 | 0.522757641 | 2.402144 | 0.343163 |
| 8 | 508.870273 | 976 | 0.521383477 | 2.408475 | 0.301059 |

## Interpretation

Scaling is strong from one to three GPUs: three GPUs give a 2.360x speedup and reduce the normalized time from 1.256 to 0.532 seconds per block evaluation. This corresponds to the three independent Sieve-VQE blocks running concurrently. Beyond three GPUs, the run saturates near 2.40x because the remaining GPUs only accelerate inner-block shot batching, while tensor-network circuit execution and the slowest 36-qubit block remain on the critical path. The best observed result is eight GPUs at 508.870 seconds, or 0.521 seconds per summed block iteration and 2.408x speedup.

Per-block durations are retained in `shots_scaling_summary.tsv` as diagnostics. They are not summed to form the parallel epoch time.
