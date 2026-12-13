/*
 * Version A - collective communication only
 *              rank 0 creates A and B, MPI_Scatterv rows of A, MPI_Bcast all
 *              of B, each process computes its rows of C, MPI_Gatherv C to rank 0.
 *
 * Build : mpicc -O2 -fopenmp collective.c -o task1_2
 * Run   : mpirun -np P ./task1_2 N
 *
 * Row distribution: N rows over p processes, the first N mod p processes get
 * one extra row, so the program works for any p (also p not dividing N).
 *
 * Memory per process (doubles are 8 bytes):
 *   every rank : B (N*N) + own rows of A and C (2 * N/p * N)
 *   rank 0     : additionally the full A and C (2 * N*N)
 *   -> every process must hold ALL of B, which is why Version A cannot be
 *      used once B (8 GiB for N = 32768) does not fit in one node.
 */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

static long N;
static int p, rank;

static long rows_of(int r)  { return N / p + (r < N % p ? 1 : 0); }
static long start_of(int r) { return r * (N / p) + (r < N % p ? r : N % p); }

/* each entry is printed by the process that owns its row */
static void print_entries(const double *Cloc, long my_start, long my_rows)
{
    long ri[5] = {0, 0, 1, N / 2, N - 1};
    long cj[5] = {0, 1, 0, N / 2, N - 1};
    const char *name[5] = {"C(0,0)", "C(0,1)", "C(1,0)", "C(N/2,N/2)", "C(N-1,N-1)"};
    for (int e = 0; e < 5; e++) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (ri[e] >= my_start && ri[e] < my_start + my_rows) {
            printf("  %-11s = %6.0f   (printed by rank %d)\n", name[e],
                   Cloc[(ri[e] - my_start) * N + cj[e]], rank);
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
    N = (argc > 1) ? atol(argv[1]) : 1000;

    long my_rows = rows_of(rank), my_start = start_of(rank);

    /* counts and displacements (in doubles) for Scatterv / Gatherv */
    int *counts = malloc(p * sizeof(int)), *displs = malloc(p * sizeof(int));
    for (int r = 0; r < p; r++) {
        counts[r] = (int)(rows_of(r) * N);
        displs[r] = (int)(start_of(r) * N);
    }

    double *A = NULL, *C = NULL;
    double *B    = malloc(N * N * sizeof(double));
    double *Aloc = malloc((my_rows > 0 ? my_rows : 1) * N * sizeof(double));
    double *Cloc = calloc((my_rows > 0 ? my_rows : 1) * N, sizeof(double));
    double mem_bytes = (double)(N * N + 2 * my_rows * N) * sizeof(double);

    if (rank == 0) {                 /* only in Version A: rank 0 creates everything */
        A = malloc(N * N * sizeof(double));
        C = malloc(N * N * sizeof(double));
        for (long i = 0; i < N; i++)
            for (long j = 0; j < N; j++) {
                A[i * N + j] = ((2 * i + j) % 7) - 3;
                B[i * N + j] = ((i + 3 * j) % 5) - 1;
            }
        mem_bytes += 2.0 * N * N * sizeof(double);
    }

    double t_scatter, t_bcast, t_comp, t_gather, t_max;

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    /* [COLLECTIVE] step 1: rows of A from rank 0 to their owners */
    double ts = MPI_Wtime();
    MPI_Scatterv(A, counts, displs, MPI_DOUBLE, Aloc, (int)(my_rows * N), MPI_DOUBLE,
                 0, MPI_COMM_WORLD);
    t_scatter = MPI_Wtime() - ts;

    /* [COLLECTIVE] step 2: every process receives the whole of B */
    ts = MPI_Wtime();
    MPI_Bcast(B, (int)(N * N), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    t_bcast = MPI_Wtime() - ts;

    /* step 3: computation, Cloc = Aloc x B in i-k-j order */
    ts = MPI_Wtime();
    for (long i = 0; i < my_rows; i++)
        for (long k = 0; k < N; k++) {
            double a = Aloc[i * N + k];
            for (long j = 0; j < N; j++)
                Cloc[i * N + j] += a * B[k * N + j];
        }
    t_comp = MPI_Wtime() - ts;

    /* [COLLECTIVE] step 4: rows of C back to rank 0 */
    ts = MPI_Wtime();
    MPI_Gatherv(Cloc, (int)(my_rows * N), MPI_DOUBLE, C, counts, displs, MPI_DOUBLE,
                0, MPI_COMM_WORLD);
    t_gather = MPI_Wtime() - ts;

    MPI_Barrier(MPI_COMM_WORLD);
    double t_local = MPI_Wtime() - t0;
    MPI_Reduce(&t_local, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* slowest process for each of the four steps */
    double steps[4] = {t_scatter, t_bcast, t_comp, t_gather}, steps_max[4];
    MPI_Reduce(steps, steps_max, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* [COLLECTIVE] per-process computation / communication time and memory on rank 0 */
    double mine[3] = {t_comp, t_scatter + t_bcast + t_gather, mem_bytes / (1024.0 * 1024.0)};
    double *all = (rank == 0) ? malloc(3 * p * sizeof(double)) : NULL;
    MPI_Gather(mine, 3, MPI_DOUBLE, all, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("=== Task 1.2: Version A (Scatterv + Bcast + Gatherv), N = %ld, p = %d ===\n", N, p);
        if (N <= 16) {
            printf("Full matrix C (gathered on rank 0):\n");
            for (long i = 0; i < N; i++) {
                for (long j = 0; j < N; j++) printf("%5.0f", C[i * N + j]);
                printf("\n");
            }
        }
        printf("Time of each step (slowest process):\n");
        printf("  Scatterv A : %10.6f s\n  Bcast B    : %10.6f s\n"
               "  compute    : %10.6f s\n  Gatherv C  : %10.6f s\n",
               steps_max[0], steps_max[1], steps_max[2], steps_max[3]);
        printf("Per process:\n  %4s %8s %12s %12s %12s\n", "rank", "rows", "comp (s)", "comm (s)", "memory (MiB)");
        for (int r = 0; r < p; r++)
            printf("  %4d %8ld %12.6f %12.6f %12.1f\n", r, rows_of(r), all[3 * r], all[3 * r + 1], all[3 * r + 2]);
        printf("time %.6f s\n", t_max);
        printf("RESULT task=1.2 N=%ld p=%d threads=1 time=%.6f\n", N, p, t_max);
        printf("Entries of C:\n");
        fflush(stdout);
        free(all); free(A); free(C);
    }
    print_entries(Cloc, my_start, my_rows);

    free(B); free(Aloc); free(Cloc); free(counts); free(displs);
    MPI_Finalize();
    return 0;
}
