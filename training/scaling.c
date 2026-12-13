/*
 * Scaling study of the training loop with the best all-reduce,
 *              MPI-only (1, 2, 4, 8 processes) and hybrid (1 process per node
 *              + OpenMP threads). Batch fixed at 512 examples (strong scaling).
 *
 * Build : mpicc -O2 -fopenmp scaling.c -o task3_3
 * Run   : OMP_NUM_THREADS=T mpirun -np P ./task3_3 m [allreduce|ring]
 *         (default m = 1024, method = allreduce; pick the method that was
 *          fastest for 64 MB in ring_allreduce.c on your cluster)
 *
 * Speedup    S(p) = T(1) / T(p)      Efficiency E(p) = S(p) / (number of cores)
 *
 * Why adding processes eventually stops helping:
 *   compute per process = m * m * (512 / p) * L multiply-adds -> shrinks as 1/p.
 *   all-reduce per process: every process must send and receive the whole
 *   gradient of L * m * m doubles (64 MB for m = 1024), about 2 (p-1)/p * 64 MB
 *   with a ring -> this does NOT shrink with p, it grows towards 128 MB, and
 *   the number of messages / latency terms grows with p. So the step time
 *   tends to a constant (the all-reduce time) and the speedup flattens.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <omp.h>

#define L 8
#define BATCH 512
#define S 5

static long m, ng, g0;
static int p, rank;
static double *Xall, *Eall, *W, *G;

static long rows_of(int r)  { return BATCH / p + (r < BATCH % p ? 1 : 0); }
static long start_of(int r) { return r * (BATCH / p) + (r < BATCH % p ? r : BATCH % p); }

/* [P2P] ring all-reduce from ring_allreduce.c */
void ring_allreduce(double *v, long n, MPI_Comm comm)
{
    int np, r;
    MPI_Comm_size(comm, &np);
    MPI_Comm_rank(comm, &r);
    if (np == 1) return;

    long base = n / np, extra = n % np;
#define CH_START(c) ((c) * base + ((c) < extra ? (c) : extra))
#define CH_LEN(c)   (base + ((c) < extra ? 1 : 0))
    int right = (r + 1) % np, left = (r - 1 + np) % np;
    double *tmp = malloc((base + 1) * sizeof(double));
    MPI_Request req[2];

    for (int s = 0; s < np - 1; s++) {                 /* Phase 1 (add) */
        int sc = ((r - s) % np + np) % np;
        int rc = ((r - s - 1) % np + np) % np;
        MPI_Irecv(tmp, (int) CH_LEN(rc), MPI_DOUBLE, left, 0, comm, &req[0]);
        MPI_Isend(v + CH_START(sc), (int) CH_LEN(sc), MPI_DOUBLE, right, 0, comm, &req[1]);
        MPI_Waitall(2, req, MPI_STATUSES_IGNORE);
        double *dst = v + CH_START(rc);
        long len = CH_LEN(rc);
        for (long x = 0; x < len; x++) dst[x] += tmp[x];
    }
    for (int s = 0; s < np - 1; s++) {                 /* Phase 2 (share) */
        int sc = ((r + 1 - s) % np + np) % np;
        int rc = ((r - s) % np + np) % np;
        MPI_Irecv(v + CH_START(rc), (int) CH_LEN(rc), MPI_DOUBLE, left, 1, comm, &req[0]);
        MPI_Isend(v + CH_START(sc), (int) CH_LEN(sc), MPI_DOUBLE, right, 1, comm, &req[1]);
        MPI_Waitall(2, req, MPI_STATUSES_IGNORE);
    }
#undef CH_START
#undef CH_LEN
    free(tmp);
}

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

/* [OPENMP] G_l = X_l x E_l, i-k-j order */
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

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    m = (argc > 1) ? atol(argv[1]) : 1024;
    int use_ring = (argc > 2 && strcmp(argv[2], "ring") == 0);
    int threads = omp_get_max_threads();
    ng = rows_of(rank);
    g0 = start_of(rank);

    create_examples();
    long total = (long) L * m * m;
    W = calloc(total, sizeof(double));
    G = malloc(total * sizeof(double));
    memset(G, 0, total * sizeof(double));   /* first-touch outside timing */
    double g_chk[3] = {0}, t_comp = 0.0, t_comm = 0.0, t_max;

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int s = 0; s < S; s++) {
        double ts = MPI_Wtime();
        for (int l = 0; l < L; l++)
            compute_gradient(Xall + (size_t)(s * L + l) * m * ng,
                             Eall + (size_t)(s * L + l) * ng * m, G + (size_t) l * m * m);
        t_comp += MPI_Wtime() - ts;

        ts = MPI_Wtime();
        if (use_ring) ring_allreduce(G, total, MPI_COMM_WORLD);
        else MPI_Allreduce(MPI_IN_PLACE, G, (int) total, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD); /* [COLLECTIVE] */
        t_comm += MPI_Wtime() - ts;

        if (s == 0) {
            g_chk[0] = G[1 * m + 2];
            g_chk[1] = G[(m - 1) * m + (m - 1)];
            g_chk[2] = G[7 * m * m + (m - 1) * m + (m - 1)];
        }

        /* [OPENMP] W_l = W_l - G_l / 65536 */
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

    if (rank == 0) {
        printf("=== Task 3.3: scaling, m = %ld, batch = %d, S = %d, p = %d, threads = %d, all-reduce = %s ===\n",
               m, BATCH, S, p, threads, use_ring ? "ring_allreduce" : "MPI_Allreduce");
        printf("Summed gradients after the all-reduce of step 0:\n");
        printf("  G0(1,2) = %.0f   G0(m-1,m-1) = %.0f   G7(m-1,m-1) = %.0f\n", g_chk[0], g_chk[1], g_chk[2]);
        printf("Per process (time per step):\n  %4s %9s %14s %16s\n", "rank", "examples", "compute (s)", "all-reduce (s)");
        for (int r = 0; r < p; r++)
            printf("  %4d %9ld %14.6f %16.6f\n", r, rows_of(r), all[2 * r] / S, all[2 * r + 1] / S);
        printf("time %.6f s   (per step %.6f s)\n", t_max, t_max / S);
        printf("RESULT task=3.3 method=%s m=%ld p=%d threads=%d cores=%d time=%.6f per_step=%.6f\n",
               use_ring ? "ring" : "allreduce", m, p, threads, p * threads, t_max, t_max / S);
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

    free(Xall); free(Eall); free(W); free(G);
    MPI_Finalize();
    return 0;
}
