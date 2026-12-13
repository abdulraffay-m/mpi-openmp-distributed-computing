/*
 * Own ring all-reduce with MPI_Isend / MPI_Irecv / MPI_Waitall,
 *              used in the training loop, and benchmarked against
 *              MPI_Allreduce and MPI_Reduce + MPI_Bcast for 1 KB, 1 MB, 64 MB.
 *
 * Build : mpicc -O2 -fopenmp ring_allreduce.c -o task3_2
 * Run   : OMP_NUM_THREADS=1 mpirun -np P ./task3_2 m      (m = 512 or 1024)
 *
 * Ring all-reduce: the data is cut into p chunks (sizes differ by at most one
 * element, so any n works, also n < p), the processes form a ring:
 *   Phase 1 (add),   s = 0 .. p-2: send chunk (r - s) mod p to the right,
 *       receive chunk (r - s - 1) mod p from the left and ADD it to my copy.
 *       -> afterwards process r holds the complete sum of chunk (r + 1) mod p.
 *   Phase 2 (share), s = 0 .. p-2: send chunk (r + 1 - s) mod p to the right,
 *       receive chunk (r - s) mod p from the left and COPY it over mine.
 *       -> afterwards every process holds the complete sum of every chunk.
 * Each process sends 2 (p - 1) chunks of n / p, i.e. 2 (p-1)/p * n < 2n data,
 * no matter how large p is, and every link of the ring is busy at once.
 *
 * Why the ring is slow for small data and good for large data:
 *   time ~ 2 (p - 1) * latency + 2 (p - 1)/p * n * (time per byte).
 *   For 1 KB the latency term dominates: 2(p-1) messages one after another
 *   (14 for p = 8) where a tree-based MPI_Allreduce needs only ~log2(p) steps.
 *   For 64 MB the bandwidth term dominates and the ring sends the minimum
 *   possible data per process with no bottleneck process, while Reduce + Bcast
 *   pushes all 64 MB through rank 0 twice.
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

/* [P2P] ring all-reduce (sum) of v[0 .. n-1] over all processes of comm */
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

    /* Phase 1 (add) */
    for (int s = 0; s < np - 1; s++) {
        int sc = ((r - s) % np + np) % np;          /* chunk I send    */
        int rc = ((r - s - 1) % np + np) % np;      /* chunk I receive */
        MPI_Irecv(tmp, (int) CH_LEN(rc), MPI_DOUBLE, left, 0, comm, &req[0]);
        MPI_Isend(v + CH_START(sc), (int) CH_LEN(sc), MPI_DOUBLE, right, 0, comm, &req[1]);
        MPI_Waitall(2, req, MPI_STATUSES_IGNORE);
        double *dst = v + CH_START(rc);
        long len = CH_LEN(rc);
        for (long x = 0; x < len; x++) dst[x] += tmp[x];
    }

    /* Phase 2 (share) */
    for (int s = 0; s < np - 1; s++) {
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

static void train_ring(void)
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
        ring_allreduce(G, total, MPI_COMM_WORLD);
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

    /* [COLLECTIVE] per-process times on rank 0 */
    double mine[2] = {t_comp, t_comm};
    double *all = (rank == 0) ? malloc(2 * p * sizeof(double)) : NULL;
    MPI_Gather(mine, 2, MPI_DOUBLE, all, 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("--- training with ring_allreduce ---\n");
        printf("Summed gradients after the all-reduce of step 0:\n");
        printf("  G0(1,2) = %.0f   G0(m-1,m-1) = %.0f   G7(m-1,m-1) = %.0f\n", g_chk[0], g_chk[1], g_chk[2]);
        printf("Per process (time per step):\n  %4s %9s %14s %16s\n", "rank", "examples", "compute (s)", "all-reduce (s)");
        for (int r = 0; r < p; r++)
            printf("  %4d %9ld %14.6f %16.6f\n", r, rows_of(r), all[2 * r] / S, all[2 * r + 1] / S);
        printf("time %.6f s   (per step %.6f s)\n", t_max, t_max / S);
        printf("RESULT task=3.2 method=ring m=%ld p=%d threads=%d time=%.6f per_step=%.6f\n",
               m, p, omp_get_max_threads(), t_max, t_max / S);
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

/* ring result must equal MPI_Allreduce, also for n not a multiple of p and n < p */
static void check_ring(long n)
{
    double *a = malloc((n > 0 ? n : 1) * sizeof(double)), *b = malloc((n > 0 ? n : 1) * sizeof(double));
    for (long x = 0; x < n; x++) a[x] = b[x] = rank * 1000.0 + x;
    ring_allreduce(a, n, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, b, (int) n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    int ok = (memcmp(a, b, n * sizeof(double)) == 0), all_ok;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if (rank == 0) printf("  ring_allreduce check n = %-8ld : %s\n", n, all_ok ? "OK (equals MPI_Allreduce)" : "WRONG");
    free(a); free(b);
}

/* average time of one all-reduce of n doubles, slowest process */
static double bench(int method, double *v, long n, int reps)
{
    for (int w = 0; w < 2; w++) {                       /* warm-up, not timed */
        if (method == 0) ring_allreduce(v, n, MPI_COMM_WORLD);
        else if (method == 1) MPI_Allreduce(MPI_IN_PLACE, v, (int) n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int k = 0; k < reps; k++) {
        if (method == 0) {
            ring_allreduce(v, n, MPI_COMM_WORLD);                                  /* [P2P] */
        } else if (method == 1) {
            MPI_Allreduce(MPI_IN_PLACE, v, (int) n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD); /* [COLLECTIVE] */
        } else {                                                                   /* [COLLECTIVE] */
            if (rank == 0) MPI_Reduce(MPI_IN_PLACE, v, (int) n, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            else           MPI_Reduce(v, NULL, (int) n, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Bcast(v, (int) n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
    }
    double t = (MPI_Wtime() - t0) / reps, t_max;
    MPI_Allreduce(&t, &t_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return t_max;
}

static void benchmark(void)
{
    const char *label[3] = {"1 KB", "1 MB", "64 MB"};
    long bytes[3] = {1024L, 1024L * 1024, 64L * 1024 * 1024};
    int reps[3] = {1000, 50, 3};

    if (rank == 0) {
        printf("\n--- all-reduce benchmark, p = %d (time of one all-reduce, slowest process) ---\n", p);
        printf("  %-6s %16s %16s %18s\n", "data", "ring (s)", "MPI_Allreduce (s)", "Reduce+Bcast (s)");
    }
    for (int c = 0; c < 3; c++) {
        long n = bytes[c] / sizeof(double);
        double *v = calloc(n, sizeof(double));          /* zeros: values stay finite over repetitions */
        double t_ring = bench(0, v, n, reps[c]);
        double t_all  = bench(1, v, n, reps[c]);
        double t_rb   = bench(2, v, n, reps[c]);
        if (rank == 0) {
            printf("  %-6s %16.8f %16.8f %18.8f\n", label[c], t_ring, t_all, t_rb);
            printf("RESULT task=3.2 bench=%s p=%d ring=%.8f allreduce=%.8f reduce_bcast=%.8f\n",
                   label[c], p, t_ring, t_all, t_rb);
        }
        free(v);
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    m  = (argc > 1) ? atol(argv[1]) : 512;
    ng = rows_of(rank);
    g0 = start_of(rank);

    if (rank == 0)
        printf("=== Task 3.2: ring all-reduce, m = %ld, L = %d, batch = %d, S = %d, p = %d, threads = %d ===\n",
               m, L, BATCH, S, p, omp_get_max_threads());

    if (rank == 0) printf("Correctness of ring_allreduce:\n");
    check_ring(3);
    check_ring(1001);
    check_ring(1000000);

    create_examples();
    W = malloc((size_t) L * m * m * sizeof(double));
    G = malloc((size_t) L * m * m * sizeof(double));
    memset(G, 0, (size_t) L * m * m * sizeof(double));   /* first-touch outside timing */
    train_ring();
    free(Xall); free(Eall); free(W); free(G);

    benchmark();

    MPI_Finalize();
    return 0;
}
