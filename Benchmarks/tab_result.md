# Pipeline
![Cluster pipeline](Plots/cluster_pipeline.png)

# Benchmark Results

| Job ID | Directory | Input data | Free parameters | Ref. bounds | Slurm time limit | Wall-clock (per process) | Core-walltime | CLPipe Core-Walltime | Initial sampling | Finite evaluations | Convergence | Acquisition | échantillonage | Comments |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|---|
| 65586096 | `20261203_065900` | use_cluster_counts & use_mean_deltasigma  | 8 | 0 | 24h | 24h limit exceeded | | | ✅ 100/100 (~18h28) | 100 / 87568 (~0.15%) | 🔴 No | NORA | Nested | Job killed after exceeding Slurm time limit |
| 65619261 | `20261203_111252` | use_cluster_counts & use_mean_deltasigma | 8 | 4 | 20h | 05:57:54 | | | ✅ 24/25 (~1h22) | 501 / 9992 (~5%) | 🔴 No | NORA | Nested | Max. truth evaluations reached (10,000) |
| 65614658 | `20261203_090207` | use_cluster_counts & use_mean_deltasigma | 4 | 4 | 2h | 00:10:36 | 42m24 | | ✅ Passed | — | ✅ Yes | NORA | Nested |   Default sampler configuration |
| 65770659 + 65856391 | 20261204_120701 | use_cluster_counts & use_mean_deltasigma | 8 | 8 | 24h | ~13h10 | 04d08h | 51(process)*48h -> ~102 days| ✅ Passed 3240 (1422 finite) of 10000 | — | ✅ Yes | NORA | Nested | Successful convergence |

## Benchmark configuration details

| Job ID | `n_initial` | `max_initial` | `max_total` | MPI processes | Memory per CPU |
|---|---:|---:|---:|---:|---:|
| 65586096 | 100 | 40000 | 100000 | 8 | 500 MB |
| 65619261 | 25 | 2500 | 10000 | 8 | 500 MB |
| 65614658 | Default | Default | Default | 4 | 500 MB |
| 65770659 + 65856391 | 25 | 2500 | 10000 | 8 | 1000 MB |

### Priors
| Directory | Free parameters | Cosmological parameters | Cosmological parameters ref_bounds | Firecrown number counts | Firecrown number counts ref_bounds |
|---|---:|---|---|---|---|
| `20261204_120701` | 8 | `omega_c`: 0.1 / 0.22 / 0.5<br>`sigma_8`: 0.5 / 0.8 / 1.1<br>`omega_b`: 0.0448<br>`h0`: 0.71<br>`n_s`: 0.963<br>`omega_k`: 0.0<br>`w`: -1.0<br>`wa`: 0.0<br>`tau`: 0.08 | `omega_c`: 0.15 – 0.4<br>`sigma_8`: 0.68 – 0.91 | `mass_distribution_mu0`: 2.0 / 3.3439 / 10.0<br>`mass_distribution_mu1`: 0.5 / 0.958236982 / 2.0<br>`mass_distribution_mu2`: -2.0 / -0.0192802 / 2.0<br>`mass_distribution_sigma0`: 0.1 / 0.562317194 / 2.0<br>`mass_distribution_sigma1`: -0.6 / 0.04552506 / 0.3<br>`mass_distribution_sigma2`: -0.5 / -0.0445 / 2.0<br>`completeness_a_n`: 1.1321<br>`completeness_b_n`: 0.7751<br>`completeness_a_logm_piv`: 13.31<br>`completeness_b_logm_piv`: 0.2025<br>`cluster_theory_cluster_concentration`: 3.8 | `mass_distribution_mu0`: 2.5 – 3.8<br>`mass_distribution_mu1`: 0.6 – 1.4<br>`mass_distribution_mu2`: -1.5 – 1.5<br>`mass_distribution_sigma0`: 0.2 – 0.8<br>`mass_distribution_sigma1`: -0.2 – 0.2<br>`mass_distribution_sigma2`: -0.5 – 1.5 |
| `NEXT_DIRECTORY` | | | | | |

## Summary and conclusions

| Observation | Conclusion |
|---|---|
| 4 free parameters, 4 reference bounds | Fast convergence (~10 min) |
| 8 free parameters, 0 reference bounds | Very expensive initial sampling; only 0.15% finite evaluations |
| 8 free parameters, 4 reference bounds | Initial sampling successful, but convergence not reached within 10,000 evaluations |
| 8 free parameters, 8 reference bounds | Successful convergence |

# Parameters estimation:
## 20261204_120701
![20261204_120701 params](Plots/20261204_120701/without_training.png)
![20261204_120701 params](Plots/20261204_120701/with_training.png)


## Convergence
### 20261203_090207
![20261203_090207 convergence 1](Plots/20261203_090207/conv_1.png)
![20261203_090207 convergence 2](Plots/20261203_090207/conv_2.png)
### 20261204_120701
![20261204_120701 convergence 1](Plots/20261204_120701/conv_1.png)
![20261204_120701 convergence 2](Plots/20261204_120701/conv_1.png)


## Proposed improvements

1. Keep reference bounds for all free parameters.
2. Optimize the initial sampling strategy (`n_initial`).
3. Increase `max_total` when necessary.
4. Increase `n_points_per_acq` and MPI parallelization to improve performance.
5. Investigate alternative convergence criteria.


