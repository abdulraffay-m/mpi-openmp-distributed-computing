/*
 * Version B - exchange only the 128 halo rows with neighbours
 *              (MPI_Isend / MPI_Irecv / MPI_Waitall), overlap with interior rows.
 *
 * Build : mpicc -O2 -fopenmp halo_exchange.c -o task2_3
 * Run   : OMP_NUM_THREADS=1 mpirun -np P ./task2_3 n
 *
 * Local storage of H (rows of F doubles):
 *   [0, 128)               left halo  = last 128 rows of left neighbour
 *   [128, 128+nloc)        my own rows
 *   [128+nloc, 256+nloc)   right halo = first 128 rows of right neighbour
 * Because every link goes at most 128 users away, the CSR column of a link
 * is stored directly as a LOCAL index into this array: li + offset + 128.
 *
 * Interior rows (local 128 .. nloc-128) only read my own rows, so they are
 * computed while the halo messages are still travelling. Boundary rows (first
 * and last 128) need the halo, so they are computed after MPI_Waitall.
 *
 * Bytes received per step: 2 * 128 * 16 * 8 = 32 KB, independent of n and p
 * (Version A receives about the whole H, ~128 MB for n = 1,000,000).
 *
 * The program runs T steps twice:
 *   overlap    : Irecv/Isend, interior rows, Waitall, boundary rows
 *   no overlap : Irecv/Isend, Waitall, then all rows
 * and reports the time spent inside MPI_Waitall for both. With overlap the
 * messages arrive while the interior is computed, so Waitall returns almost
 * immediately; without overlap the process waits for the full message latency.
 *
 * Tags: a block sent to the LEFT neighbour uses tag 0, to the RIGHT tag 1.
 * This matters for p = 2 (left and right neighbour are the same process) and
 * p = 1 (both neighbours are the process itself).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <omp.h>
#include "graph_gen.h"

static long n, my_start, nloc;
static int p, rank;
static long *row_ptr;
static int *col_idx;
static double *val;

static long rows_of(int r)  { return n / p + (r < n % p ? 1 : 0); }
static long start_of(int r) { return r * (n / p) + (r < n % p ? r : n % p); }

static void build_local_csr(void)
{
    row_ptr = malloc((nloc + 1) * sizeof(long));
    row_ptr[0] = 0;
    for (long li = 0; li < nloc; li++) row_ptr[li + 1] = row_ptr[li] + degree(my_start + li, n);
    col_idx = malloc(row_ptr[nloc] * sizeof(int));
    val     = malloc(row_ptr[nloc] * sizeof(double));
    for (long li = 0; li < nloc; li++) {
        long i = my_start + li;
        int d = degree(i, n);
        for (int k = 0; k < d; k++) {
            col_idx[row_ptr[li] + k] = (int)(li + link_offset(i, k) + HALO);  /* local index */
            val[row_ptr[li] + k] = 1.0 / d;
        }
    }
}

/* [OPENMP] H_new for local rows lo .. hi-1 (on the extended array) */
static void compute_rows(const double *H, double *Hnew, long lo, long hi)
{
    #pragma omp parallel for schedule(dynamic, 64)
    for (long li = lo; li < hi; li++) {
        double acc[F] = {0};
        for (long k = row_ptr[li]; k < row_ptr[li + 1]; k++)
            for (int f = 0; f < F; f++)
                acc[f] += val[k] * H[(long) col_idx[k] * F + f];
        for (int f = 0; f < F; f++) Hnew[(HALO + li) * F + f] = acc[f];
    }
}

static void print_entries(const double *H)
{
    long ri[3] = {0, 12345, n - 1};
    int  fj[3] = {0, 7, 15};
    const char *name[3] = {"H(0,0)", "H(12345,7)", "H(n-1,15)"};
    for (int e = 0; e < 3; e++) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (ri[e] >= my_start && ri[e] < my_start + nloc) {
            printf("  %-11s = %.12f   (printed by rank %d)\n", name[e],
                   H[(HALO + ri[e] - my_start) * F + fj[e]], rank);
            fflush(stdout);
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
}

static void run(int overlap, double *H, double *Hnew)
{
    int left = (rank - 1 + p) % p, right = (rank + 1) % p;
    long lo_end   = (nloc < HALO) ? nloc : HALO;                       /* end of first boundary  */
    long hi_start = (nloc - HALO > lo_end) ? nloc - HALO : lo_end;     /* start of last boundary */

    for (long li = 0; li < nloc; li++)
        for (int f = 0; f < F; f++) H[(HALO + li) * F + f] = h_init(my_start + li, f);

    double t_comp = 0.0, t_wait = 0.0, t_post = 0.0, t_max;
    MPI_Request req[4];

    /* one untimed warm-up step (caches, TLB, CPU clock settle), so the mode that runs
     * first is not slower only because it runs first; H itself is not changed */
    compute_rows(H, Hnew, 0, nloc);

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int s = 0; s < T; s++) {
        /* [P2P] [OVERLAP] start the halo exchange */
        double ts = MPI_Wtime();
        MPI_Irecv(H,                       HALO * F, MPI_DOUBLE, left,  1, MPI_COMM_WORLD, &req[0]);
        MPI_Irecv(H + (HALO + nloc) * F,   HALO * F, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &req[1]);
        MPI_Isend(H + HALO * F,            HALO * F, MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &req[2]);
        MPI_Isend(H + nloc * F,            HALO * F, MPI_DOUBLE, right, 1, MPI_COMM_WORLD, &req[3]);
        t_post += MPI_Wtime() - ts;

        if (overlap) {
            /* [OVERLAP] interior rows need no halo: compute while messages travel */
            ts = MPI_Wtime();
            compute_rows(H, Hnew, lo_end, hi_start);
            t_comp += MPI_Wtime() - ts;

            ts = MPI_Wtime();
            MPI_Waitall(4, req, MPI_STATUSES_IGNORE);
            t_wait += MPI_Wtime() - ts;

            /* boundary rows: halo rows have arrived */
            ts = MPI_Wtime();
            compute_rows(H, Hnew, 0, lo_end);
            compute_rows(H, Hnew, hi_start, nloc);
            t_comp += MPI_Wtime() - ts;
        } else {
            ts = MPI_Wtime();
            MPI_Waitall(4, req, MPI_STATUSES_IGNORE);
            t_wait += MPI_Wtime() - ts;

            ts = MPI_Wtime();
            compute_rows(H, Hnew, 0, nloc);
            t_comp += MPI_Wtime() - ts;
        }
        double *tmp = H; H = Hnew; Hnew = tmp;     /* swap(H, H_new) */
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_local = MPI_Wtime() - t0;
    MPI_Reduce(&t_local, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* [COLLECTIVE] per-process times on rank 0 */
    double mine[3] = {t_comp, t_post + t_wait, t_wait};
    double *all = (rank == 0) ? malloc(3 * p * sizeof(double)) : NULL;
    MPI_Gather(mine, 3, MPI_DOUBLE, all, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("--- %s ---\n", overlap ? "overlap: interior rows computed BEFORE MPI_Waitall"
                                      : "no overlap: all rows computed AFTER MPI_Waitall");
        printf("  %4s %9s %12s %12s %14s\n", "rank", "rows", "comp (s)", "comm (s)", "Waitall (s)");
        for (int r = 0; r < p; r++)
            printf("  %4d %9ld %12.6f %12.6f %14.6f\n", r, rows_of(r), all[3 * r], all[3 * r + 1], all[3 * r + 2]);
        printf("time %.6f s   (per step %.6f s)\n", t_max, t_max / T);
        printf("RESULT task=2.3 mode=%s n=%ld p=%d threads=%d time=%.6f per_step=%.6f bytes_per_step=%d\n",
               overlap ? "overlap" : "nooverlap", n, p, omp_get_max_threads(), t_max, t_max / T,
               2 * HALO * F * (int) sizeof(double));
        printf("Entries of H after T = %d steps:\n", T);
        fflush(stdout);
        free(all);
    }
    print_entries(H);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    n = (argc > 1) ? atol(argv[1]) : 100000;

    if (n / p < HALO) {               /* same decision on every rank, so no hang */
        if (rank == 0) printf("every process must own at least %d users (n / p >= %d)\n", HALO, HALO);
        MPI_Finalize();
        return 1;
    }
    my_start = start_of(rank);
    nloc = rows_of(rank);
    build_local_csr();

    double *H    = malloc((nloc + 2 * HALO) * F * sizeof(double));
    double *Hnew = malloc((nloc + 2 * HALO) * F * sizeof(double));
    /* touch both arrays once before any timing: otherwise the first mode run pays the
     * operating system's first-touch page faults and looks slower than the second */
    memset(H, 0, (nloc + 2 * HALO) * F * sizeof(double));
    memset(Hnew, 0, (nloc + 2 * HALO) * F * sizeof(double));

    if (rank == 0)
        printf("=== Task 2.3: Version B (halo exchange), n = %ld, p = %d, threads = %d, T = %d ===\n"
               "bytes received per process per step = %d\n",
               n, p, omp_get_max_threads(), T, 2 * HALO * F * (int) sizeof(double));
    run(1, H, Hnew);
    run(0, H, Hnew);

    free(H); free(Hnew); free(row_ptr); free(col_idx); free(val);
    MPI_Finalize();
    return 0;
}
