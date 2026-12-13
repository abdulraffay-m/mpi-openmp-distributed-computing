/*
 * Load balancing (equal LINKS per process instead of equal rows)
 *              + OpenMP threads inside each process (hybrid MPI + OpenMP).
 *
 * Build : mpicc -O2 -fopenmp load_balanced.c -o task2_4
 * Run   : OMP_NUM_THREADS=T mpirun -np P ./task2_4 n
 *
 * Rank 0 chooses the block boundaries and sends them to all with MPI_Bcast:
 *   equal rows  : n / p users each (as in halo_exchange.c)
 *   equal links : walk users 0..n-1 with a running sum of degree(i); a new
 *                 block starts when the sum passes r * (total links) / p.
 *                 Every block is kept at least 128 users long (halo rule).
 * Since all popular users (64..127 links) are in the first 10 % of users,
 * with equal rows rank 0 gets much more work than the others and everyone
 * waits for it; with equal links rank 0 gets fewer rows and the computation
 * time of all processes becomes about the same.
 *
 * The step itself is Version B (halo_exchange.c) with overlap: halo exchange with
 * Isend/Irecv, interior rows, Waitall, boundary rows.
 * Inside each process the row loops use OpenMP schedule(dynamic, 64), which
 * openmp.c showed is better than static for these uneven rows.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <omp.h>
#include "graph_gen.h"

static long n, my_start, nloc;
static int p, rank;
static long *bnd;                 /* block r = users bnd[r] .. bnd[r+1]-1 */
static long *row_ptr;
static int *col_idx;
static double *val;

/* rank 0 only: block boundaries, equal rows or equal links */
static void choose_boundaries(int by_links)
{
    bnd[0] = 0;
    bnd[p] = n;
    if (!by_links) {
        for (int r = 1; r < p; r++) bnd[r] = r * (n / p) + (r < n % p ? r : n % p);
        return;
    }
    long total = 0;
    for (long i = 0; i < n; i++) total += degree(i, n);
    long run = 0;
    int r = 1;
    for (long i = 0; i < n && r < p; i++) {
        run += degree(i, n);
        while (r < p && run * p >= total * r) bnd[r++] = i + 1;   /* running sum passed r/p of all links */
    }
    for (int q = 1; q < p; q++)                                    /* at least HALO rows per block */
        if (bnd[q] < bnd[q - 1] + HALO) bnd[q] = bnd[q - 1] + HALO;
    for (int q = p - 1; q >= 1; q--)
        if (bnd[q] > bnd[q + 1] - HALO) bnd[q] = bnd[q + 1] - HALO;
}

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
            col_idx[row_ptr[li] + k] = (int)(li + link_offset(i, k) + HALO);
            val[row_ptr[li] + k] = 1.0 / d;
        }
    }
}

/* [OPENMP] H_new for local rows lo .. hi-1 */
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

static void run(int by_links)
{
    /* [COLLECTIVE] rank 0 chooses the boundaries, everybody receives them */
    if (rank == 0) choose_boundaries(by_links);
    MPI_Bcast(bnd, p + 1, MPI_LONG, 0, MPI_COMM_WORLD);

    my_start = bnd[rank];
    nloc = bnd[rank + 1] - bnd[rank];
    build_local_csr();
    double *H    = malloc((nloc + 2 * HALO) * F * sizeof(double));
    double *Hnew = malloc((nloc + 2 * HALO) * F * sizeof(double));
    memset(H, 0, (nloc + 2 * HALO) * F * sizeof(double));       /* first-touch outside timing */
    memset(Hnew, 0, (nloc + 2 * HALO) * F * sizeof(double));
    for (long li = 0; li < nloc; li++)
        for (int f = 0; f < F; f++) H[(HALO + li) * F + f] = h_init(my_start + li, f);

    int left = (rank - 1 + p) % p, right = (rank + 1) % p;
    long lo_end   = (nloc < HALO) ? nloc : HALO;
    long hi_start = (nloc - HALO > lo_end) ? nloc - HALO : lo_end;
    double t_comp = 0.0, t_comm = 0.0, t_max;
    MPI_Request req[4];

    compute_rows(H, Hnew, 0, nloc);      /* untimed warm-up step, H itself is not changed */

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int s = 0; s < T; s++) {
        /* [P2P] [OVERLAP] halo exchange */
        double ts = MPI_Wtime();
        MPI_Irecv(H,                     HALO * F, MPI_DOUBLE, left,  1, MPI_COMM_WORLD, &req[0]);
        MPI_Irecv(H + (HALO + nloc) * F, HALO * F, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &req[1]);
        MPI_Isend(H + HALO * F,          HALO * F, MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &req[2]);
        MPI_Isend(H + nloc * F,          HALO * F, MPI_DOUBLE, right, 1, MPI_COMM_WORLD, &req[3]);
        t_comm += MPI_Wtime() - ts;

        /* [OVERLAP] interior rows while messages travel */
        ts = MPI_Wtime();
        compute_rows(H, Hnew, lo_end, hi_start);
        t_comp += MPI_Wtime() - ts;

        ts = MPI_Wtime();
        MPI_Waitall(4, req, MPI_STATUSES_IGNORE);
        t_comm += MPI_Wtime() - ts;

        ts = MPI_Wtime();
        compute_rows(H, Hnew, 0, lo_end);
        compute_rows(H, Hnew, hi_start, nloc);
        t_comp += MPI_Wtime() - ts;

        double *tmp = H; H = Hnew; Hnew = tmp;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_local = MPI_Wtime() - t0;
    MPI_Reduce(&t_local, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* [COLLECTIVE] computation time of every process on rank 0 */
    double mine[3] = {t_comp, t_comm, (double) row_ptr[nloc]};
    double *all = (rank == 0) ? malloc(3 * p * sizeof(double)) : NULL;
    MPI_Gather(mine, 3, MPI_DOUBLE, all, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double max_c = 0.0, sum_c = 0.0;
        printf("--- blocks with equal %s ---\n", by_links ? "LINKS" : "ROWS");
        printf("  %4s %9s %10s %12s %12s\n", "rank", "rows", "links", "comp (s)", "comm (s)");
        for (int r = 0; r < p; r++) {
            printf("  %4d %9ld %10.0f %12.6f %12.6f\n", r, bnd[r + 1] - bnd[r], all[3 * r + 2],
                   all[3 * r], all[3 * r + 1]);
            if (all[3 * r] > max_c) max_c = all[3 * r];
            sum_c += all[3 * r];
        }
        printf("  load imbalance (max comp / average comp) = %.3f\n", max_c / (sum_c / p));
        printf("time %.6f s   (per step %.6f s)\n", t_max, t_max / T);
        printf("RESULT task=2.4 blocks=%s n=%ld p=%d threads=%d time=%.6f per_step=%.6f\n",
               by_links ? "links" : "rows", n, p, omp_get_max_threads(), t_max, t_max / T);
        printf("Entries of H after T = %d steps:\n", T);
        fflush(stdout);
        free(all);
    }
    print_entries(H);

    free(H); free(Hnew); free(row_ptr); free(col_idx); free(val);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    n = (argc > 1) ? atol(argv[1]) : 100000;

    if (n / p < HALO) {
        if (rank == 0) printf("every process must own at least %d users (n / p >= %d)\n", HALO, HALO);
        MPI_Finalize();
        return 1;
    }
    bnd = malloc((p + 1) * sizeof(long));

    if (rank == 0)
        printf("=== Task 2.4: balanced Version B + OpenMP, n = %ld, p = %d, threads = %d, T = %d ===\n",
               n, p, omp_get_max_threads(), T);
    run(0);
    run(1);

    free(bnd);
    MPI_Finalize();
    return 0;
}
