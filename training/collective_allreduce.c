/*
 * Data-parallel training with collective all-reduce
 *              (a) MPI_Reduce to rank 0 followed by MPI_Bcast
 *              (b) one MPI_Allreduce
 *
 * Build : mpicc -O2 -fopenmp collective_allreduce.c -o task3_1
 * Run   : OMP_NUM_THREADS=1 mpirun -np P ./task3_1 m      (m = 512 or 1024)
 *
 * Model: L = 8 layers, each with an m x m weight matrix W_l. A batch of 512
 * examples is split among the processes in blocks of consecutive examples.
 * Every process creates only its own examples:
 *   X_l(i, g) = ((i + 3g + 5l + s) mod 9) - 4     (m x 512, column g = example g)
 *   E_l(g, j) = ((2g + j + l + 3s) mod 7) - 3     (512 x m, row g = example g)
 * One step s:  G_l = X_l x E_l over MY examples (OpenMP i-k-j as in matmul),
 *              all-reduce (sum G_l over all processes), W_l = W_l - G_l / 65536.
 *
 * Why (b) is faster than (a):
 *   Reduce + Bcast sends all data INTO rank 0 and then all data OUT of rank 0,
 *   so rank 0's link carries the whole 64 MB twice and the others wait for it;
 *   it is also two separate collectives with a full synchronisation between.
 *   MPI_Allreduce is one operation that the MPI library implements with
 *   algorithms that spread the work over all processes (e.g. recursive
 *   doubling for small data, reduce-scatter + allgather / ring for large data),
 *   so no single process is a bottleneck.
 *
 * All G entries are whole numbers and 65536 is a power of two, so every
 * result is exact in double precision and the final weights are identical
 * for any number of processes and any all-reduce method.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <omp.h>

#define L 8
#define BATCH 512
#define S 5

enum { REDUCE_BCAST, ALLREDUCE };

static long m, ng, g0;              /* ng = my number of examples, g0 = my first example */
static int p, rank;
static double *Xall, *Eall, *W, *G;

static long rows_of(int r)  { return BATCH / p + (r < BATCH % p ? 1 : 0); }
static long start_of(int r) { return r * (BATCH / p) + (r < BATCH % p ? r : BATCH % p); }

/* inputs and errors of my own examples for all steps and layers (created before timing) */
static void create_examples(void)
{
    Xall = malloc((size_t) S * L * m * ng * sizeof(double));
    Eall = malloc((size_t) S * L * ng * m * sizeof(double));
    for (int s = 0; s < S; s++)
        for (int l = 0; l < L; l++) {
            double *X = Xall + (size_t)(s * L + l) * m * ng;
            double *E = Eall + (size_t)(s * L + l) * ng * m;
            for (long i = 0; i < m; i++)
                for (long k = 0; k < ng; k++)
                    X[i * ng + k] = ((i + 3 * (g0 + k) + 5 * l + s) % 9) - 4;
            for (long k = 0; k < ng; k++)
                for (long j = 0; j < m; j++)
                    E[k * m + j] = ((2 * (g0 + k) + j + l + 3 * s) % 7) - 3;
        }
}

/* [OPENMP] G_l = X_l x E_l (m x ng times ng x m), i-k-j order, rows of G split among threads */
static void compute_gradient(const double *X, const double *E, double *Gl)
{
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < m; i++) {
        for (long j = 0; j < m; j++) Gl[i * m + j] = 0.0;
        for (long k = 0; k < ng; k++) {
            double a = X[i * ng + k];
            for (long j = 0; j < m; j++)
                Gl[i * m + j] += a * E[k * m + j];
        }
    }
}

static void train(int method)
{
    long total = (long) L * m * m;
    double g_chk[3] = {0}, t_comp = 0.0, t_comm = 0.0, t_max;
    memset(W, 0, total * sizeof(double));

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int s = 0; s < S; s++) {
        double ts = MPI_Wtime();
        for (int l = 0; l < L; l++)
            compute_gradient(Xall + (size_t)(s * L + l) * m * ng,
                             Eall + (size_t)(s * L + l) * ng * m, G + (size_t) l * m * m);
        t_comp += MPI_Wtime() - ts;

        ts = MPI_Wtime();
        if (method == REDUCE_BCAST) {
            /* [COLLECTIVE] (a) sum on rank 0, then rank 0 sends the sum to everybody */
            if (rank == 0) MPI_Reduce(MPI_IN_PLACE, G, (int) total, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            else           MPI_Reduce(G, NULL, (int) total, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Bcast(G, (int) total, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        } else {
            /* [COLLECTIVE] (b) one all-reduce */
            MPI_Allreduce(MPI_IN_PLACE, G, (int) total, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        }
        t_comm += MPI_Wtime() - ts;

        if (s == 0) {           /* keep (do not print) the checked entries of step 0 */
            g_chk[0] = G[0 * m * m + 1 * m + 2];
            g_chk[1] = G[0 * m * m + (m - 1) * m + (m - 1)];
            g_chk[2] = G[7 * m * m + (m - 1) * m + (m - 1)];
        }

        /* [OPENMP] update W_l = W_l - G_l / 65536 */
        ts = MPI_Wtime();
        #pragma omp parallel for schedule(static)
        for (long x = 0; x < total; x++) W[x] -= G[x] / 65536.0;
        t_comp += MPI_Wtime() - ts;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_local = MPI_Wtime() - t0;
    MPI_Reduce(&t_local, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* [COLLECTIVE] per-process compute / all-reduce time on rank 0 */
    double mine[2] = {t_comp, t_comm};
    double *all = (rank == 0) ? malloc(2 * p * sizeof(double)) : NULL;
    MPI_Gather(mine, 2, MPI_DOUBLE, all, 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    const char *name = (method == REDUCE_BCAST) ? "(a) MPI_Reduce + MPI_Bcast" : "(b) MPI_Allreduce";
    if (rank == 0) {
        printf("--- %s ---\n", name);
        printf("Summed gradients after the all-reduce of step 0:\n");
        printf("  G0(1,2) = %.0f   G0(m-1,m-1) = %.0f   G7(m-1,m-1) = %.0f\n", g_chk[0], g_chk[1], g_chk[2]);
        printf("Per process (time per step):\n  %4s %9s %14s %16s\n", "rank", "examples", "compute (s)", "all-reduce (s)");
        for (int r = 0; r < p; r++)
            printf("  %4d %9ld %14.6f %16.6f\n", r, rows_of(r), all[2 * r] / S, all[2 * r + 1] / S);
        printf("time %.6f s   (per step %.6f s)\n", t_max, t_max / S);
        printf("RESULT task=3.1 method=%s m=%ld p=%d threads=%d time=%.6f per_step=%.6f\n",
               method == REDUCE_BCAST ? "reduce_bcast" : "allreduce", m, p, omp_get_max_threads(),
               t_max, t_max / S);
        printf("Weights after S = %d steps (every process):\n", S);
        fflush(stdout);
        free(all);
    }
    for (int r = 0; r < p; r++) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == r) {
            printf("  rank %d: W0(0,0) = %.16g   W0(1,2) = %.16g   W7(m-1,m-1) = %.16g\n", rank,
                   W[0], W[1 * m + 2], W[7 * m * m + (m - 1) * m + (m - 1)]);
            fflush(stdout);
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    m  = (argc > 1) ? atol(argv[1]) : 512;
    ng = rows_of(rank);
    g0 = start_of(rank);

    create_examples();
    W = malloc((size_t) L * m * m * sizeof(double));
    G = malloc((size_t) L * m * m * sizeof(double));
    memset(G, 0, (size_t) L * m * m * sizeof(double));   /* first-touch outside timing, else (a) pays it */

    if (rank == 0)
        printf("=== Task 3.1: training with collectives, m = %ld, L = %d, batch = %d, S = %d, p = %d, threads = %d ===\n",
               m, L, BATCH, S, p, omp_get_max_threads());
    train(REDUCE_BCAST);
    train(ALLREDUCE);

    free(Xall); free(Eall); free(W); free(G);
    MPI_Finalize();
    return 0;
}
