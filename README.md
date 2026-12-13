# Distributed computing with MPI and OpenMP

Three workloads in C, each built up from a simple version to a faster distributed one, with timings from a Docker-based MPI cluster.

| Program | Source | What it does |
|---|---|---|
| `task1_1` | `matmul/openmp.c` | matrix multiplication on one node: i-j-k, i-k-j, OpenMP |
| `task1_2` | `matmul/collective.c` | Scatterv, Bcast, Gatherv |
| `task1_3` | `matmul/ring_blocking.c` | ring with blocking send/receive |
| `task1_4` | `matmul/ring_nonblocking.c` | non-blocking ring with overlap, hybrid MPI + OpenMP |
| `task2_1` | `graph/openmp.c` | sparse neighbour averaging, static vs dynamic scheduling |
| `task2_2` | `graph/allgather.c` | full vector gathered on every process |
| `task2_3` | `graph/halo_exchange.c` | halo exchange overlapped with computation |
| `task2_4` | `graph/load_balanced.c` | balanced partitioning, hybrid MPI + OpenMP |
| `task3_1` | `training/collective_allreduce.c` | data-parallel training: Reduce + Bcast vs Allreduce |
| `task3_2` | `training/ring_allreduce.c` | hand-written ring all-reduce and benchmark |
| `task3_3` | `training/scaling.c` | strong-scaling study, MPI-only and hybrid |

## Build and run

Needs GCC with OpenMP and MPICH or Open MPI, on Linux.

```sh
make               # builds into bin/
sh run.sh all      # or q1, q2, q3 for one workload
```

Put one node per line in a `hosts` file to run across several machines. Options: `REPS`, `CORES`, `METHOD`.

`results/` holds the logs of the cluster runs; `results/summary.txt` has the best time for each configuration.
