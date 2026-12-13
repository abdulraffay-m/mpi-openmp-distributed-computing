/*
 * Version A - every process gets ALL of H with MPI_Allgatherv
 *
 * Build : mpicc -O2 -fopenmp allgather.c -o task2_2
 * Run   : mpirun -np P ./task2_2 n
 *
 * Each process owns a block of consecutive users (equal rows, first n mod p
 * processes get one extra) and builds only its own CSR rows (global column
 * indices). Before every step the full H is assembled on every process with
 * MPI_Allgatherv, then the local rows of H_new are computed.
 *
 * Why this version stops getting faster as p grows:
 *   computation per process shrinks like 1/p, but every process still
 *   receives (n - n/p) * F * 8 bytes per step (about the whole H = 128 MB for
 *   n = 1,000,000) - this does NOT shrink with p, it even grows towards n*F*8.
 *   Total traffic is about p times that. So the step time becomes dominated
 *   by communication, which is constant or worse, while computation vanishes.
 *   It also needs the full H (n * F doubles) in memory on every process.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "graph_gen.h"

static long n;
static int p, rank;

static long rows_of(int r)  { return n / p + (r < n % p ? 1 : 0); }
static long start_of(int r) { return r * (n / p) + (r < n % p ? r : n % p); }

static void print_entries(const double *Hloc, long my_start, long my_rows)
{
    long ri[3] = {0, 12345, n - 1};
    int  fj[3] = {0, 7, 15};
    const char *name[3] = {"H(0,0)", "H(12345,7)", "H(n-1,15)"};
    for (int e = 0; e < 3; e++) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (ri[e] >= my_start && ri[e] < my_start + my_rows) {
            printf("  %-11s = %.12f   (printed by rank %d)\n", name[e],
                   Hloc[(ri[e] - my_start) * F + fj[e]], rank);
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
    n = (argc > 1) ? atol(argv[1]) : 100000;

    long my_start = start_of(rank), nloc = rows_of(rank);

    /* own CSR rows only, column indices are global user numbers */
    long *row_ptr = malloc((nloc + 1) * sizeof(long));
    row_ptr[0] = 0;
    for (long li = 0; li < nloc; li++) row_ptr[li + 1] = row_ptr[li] + degree(my_start + li, n);
    long my_links = row_ptr[nloc];
    int *col_idx = malloc((my_links > 0 ? my_links : 1) * sizeof(int));
    double *val  = malloc((my_links > 0 ? my_links : 1) * sizeof(double));
    for (long li = 0; li < nloc; li++) {
        long i = my_start + li;
        int d = degree(i, n);
        for (int k = 0; k < d; k++) {
            col_idx[row_ptr[li] + k] = (int)((i + link_offset(i, k) + n) % n);
            val[row_ptr[li] + k] = 1.0 / d;
        }
    }

    double *Hfull = malloc(n * F * sizeof(double));                 /* complete H     */
    memset(Hfull, 0, n * F * sizeof(double));                       /* first-touch outside timing */
    double *Hloc  = malloc((nloc > 0 ? nloc : 1) * F * sizeof(double)); /* my rows of H */
    for (long li = 0; li < nloc; li++)
        for (int f = 0; f < F; f++) Hloc[li * F + f] = h_init(my_start + li, f);

    int *counts = malloc(p * sizeof(int)), *displs = malloc(p * sizeof(int));
    for (int r = 0; r < p; r++) { counts[r] = (int)(rows_of(r) * F); displs[r] = (int)(start_of(r) * F); }
    double bytes_recv = (double)(n - nloc) * F * sizeof(double);    /* per step */

    double t_comp = 0.0, t_comm = 0.0, t_max;

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int s = 0; s < T; s++) {
        /* [COLLECTIVE] assemble the complete H on every process */
        double ts = MPI_Wtime();
        MPI_Allgatherv(Hloc, (int)(nloc * F), MPI_DOUBLE, Hfull, counts, displs, MPI_DOUBLE,
                       MPI_COMM_WORLD);
        t_comm += MPI_Wtime() - ts;

        /* computation: my rows of H_new = W_r x H, written into Hloc */
        ts = MPI_Wtime();
        for (long li = 0; li < nloc; li++) {
            double acc[F] = {0};
            for (long k = row_ptr[li]; k < row_ptr[li + 1]; k++)
                for (int f = 0; f < F; f++)
                    acc[f] += val[k] * Hfull[(long) col_idx[k] * F + f];
            for (int f = 0; f < F; f++) Hloc[li * F + f] = acc[f];
        }
        t_comp += MPI_Wtime() - ts;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_local = MPI_Wtime() - t0;
    MPI_Reduce(&t_local, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* [COLLECTIVE] per-process computation / communication time on rank 0 */
    double mine[4] = {t_comp, t_comm, bytes_recv, (double) my_links};
    double *all = (rank == 0) ? malloc(4 * p * sizeof(double)) : NULL;
    MPI_Gather(mine, 4, MPI_DOUBLE, all, 4, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("=== Task 2.2: Version A (Allgatherv of full H), n = %ld, p = %d, T = %d ===\n", n, p, T);
        printf("Per process:\n  %4s %9s %10s %12s %12s %18s\n", "rank", "rows", "links",
               "comp (s)", "comm (s)", "bytes recv/step");
        for (int r = 0; r < p; r++)
            printf("  %4d %9ld %10.0f %12.6f %12.6f %18.0f\n", r, rows_of(r), all[4 * r + 3],
                   all[4 * r], all[4 * r + 1], all[4 * r + 2]);
        printf("time %.6f s   (per step %.6f s)\n", t_max, t_max / T);
        printf("RESULT task=2.2 n=%ld p=%d threads=1 time=%.6f per_step=%.6f bytes_per_step=%.0f\n",
               n, p, t_max, t_max / T, bytes_recv);
        printf("Entries of H after T = %d steps:\n", T);
        fflush(stdout);
        free(all);
    }
    print_entries(Hloc, my_start, nloc);

    free(row_ptr); free(col_idx); free(val); free(Hfull); free(Hloc); free(counts); free(displs);
    MPI_Finalize();
    return 0;
}
