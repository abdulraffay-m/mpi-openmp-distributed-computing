/*
 * Version B - ring with blocking MPI_Send / MPI_Recv
 *
 * Build : mpicc -O2 -fopenmp ring_blocking.c -o task1_3
 * Run   : mpirun -np P ./task1_3 N
 *
 * Every process creates ONLY its own rows of A and B. Process r holds one
 * block of B at a time. In step s it holds block q = (r + s) mod p, adds
 * A_r[:, columns of block q] x B_q to its rows of C, then passes the block to
 * its left neighbour (r - 1 + p) mod p and receives the next block from its
 * right neighbour (r + 1) mod p. After p steps every block has been used.
 *
 * Why the program could hang if every process called MPI_Send first:
 *   for large messages MPI_Send uses the rendezvous protocol, i.e. it does not
 *   return until the receiver has posted the matching MPI_Recv. If all p
 *   processes are inside MPI_Send at once, each one waits for its left
 *   neighbour to reach MPI_Recv, but that neighbour is itself stuck in
 *   MPI_Send: a circular wait = deadlock. (Small messages may be buffered
 *   "eagerly", so the bug can stay hidden for small N - it is still wrong.)
 *
 * Fix used here: even ranks send first then receive, odd ranks receive first
 * then send. In the ring there is always an odd rank whose right neighbour is
 * even (or rank 0), so at least one Send/Recv pair matches, which frees the
 * next process, and so on around the ring: it works for every p, also odd p.
 */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

static long N;
static int p, rank;

static long rows_of(int r)  { return N / p + (r < N % p ? 1 : 0); }
static long start_of(int r) { return r * (N / p) + (r < N % p ? r : N % p); }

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

/* small test only (N <= 16): collect C on rank 0 with Gatherv and print it */
static void print_full(const double *Cloc, long my_rows)
{
    int *counts = malloc(p * sizeof(int)), *displs = malloc(p * sizeof(int));
    for (int r = 0; r < p; r++) { counts[r] = (int)(rows_of(r) * N); displs[r] = (int)(start_of(r) * N); }
    double *C = (rank == 0) ? malloc(N * N * sizeof(double)) : NULL;
    MPI_Gatherv(Cloc, (int)(my_rows * N), MPI_DOUBLE, C, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("Full matrix C (gathered on rank 0 for checking):\n");
        for (long i = 0; i < N; i++) {
            for (long j = 0; j < N; j++) printf("%5.0f", C[i * N + j]);
            printf("\n");
        }
        fflush(stdout);
        free(C);
    }
    free(counts); free(displs);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    N = (argc > 1) ? atol(argv[1]) : 1000;

    long my_rows = rows_of(rank), my_start = start_of(rank);
    long max_rows = rows_of(0);                    /* largest block (rank 0 gets the extra row) */
    int left = (rank - 1 + p) % p, right = (rank + 1) % p;

    double *A = malloc((my_rows > 0 ? my_rows : 1) * N * sizeof(double));
    double *C = calloc((my_rows > 0 ? my_rows : 1) * N, sizeof(double));
    double *Bbuf[2];
    Bbuf[0] = malloc(max_rows * N * sizeof(double));   /* block in use        */
    Bbuf[1] = malloc(max_rows * N * sizeof(double));   /* block being received */
    double mem_bytes = (double)(2 * my_rows * N + 2 * max_rows * N) * sizeof(double);

    /* own rows of A and own block B_r only */
    for (long i = 0; i < my_rows; i++)
        for (long j = 0; j < N; j++) {
            long gi = my_start + i;
            A[i * N + j]       = ((2 * gi + j) % 7) - 3;
            Bbuf[0][i * N + j] = ((gi + 3 * j) % 5) - 1;
        }

    double t_comp = 0.0, t_comm = 0.0, t_max;
    int cur = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int s = 0; s < p; s++) {
        int q = (rank + s) % p;                    /* owner of the block I hold now */
        int q_next = (rank + s + 1) % p;           /* owner of the block I get next */
        long qs = start_of(q), qr = rows_of(q);

        /* computation: C_r += A_r[:, columns qs .. qs+qr-1] x B_q */
        double ts = MPI_Wtime();
        for (long i = 0; i < my_rows; i++)
            for (long k = 0; k < qr; k++) {
                double a = A[i * N + qs + k];
                for (long j = 0; j < N; j++)
                    C[i * N + j] += a * Bbuf[cur][k * N + j];
            }
        t_comp += MPI_Wtime() - ts;

        /* [P2P] blocking ring exchange, even/odd order prevents deadlock */
        if (s < p - 1) {
            ts = MPI_Wtime();
            if (rank % 2 == 0) {
                MPI_Send(Bbuf[cur], (int)(qr * N), MPI_DOUBLE, left, 0, MPI_COMM_WORLD);
                MPI_Recv(Bbuf[1 - cur], (int)(rows_of(q_next) * N), MPI_DOUBLE, right, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else {
                MPI_Recv(Bbuf[1 - cur], (int)(rows_of(q_next) * N), MPI_DOUBLE, right, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(Bbuf[cur], (int)(qr * N), MPI_DOUBLE, left, 0, MPI_COMM_WORLD);
            }
            t_comm += MPI_Wtime() - ts;
            cur = 1 - cur;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_local = MPI_Wtime() - t0;
    MPI_Reduce(&t_local, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* [COLLECTIVE] per-process computation / communication time and memory on rank 0 */
    double mine[3] = {t_comp, t_comm, mem_bytes / (1024.0 * 1024.0)};
    double *all = (rank == 0) ? malloc(3 * p * sizeof(double)) : NULL;
    MPI_Gather(mine, 3, MPI_DOUBLE, all, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("=== Task 1.3: Version B (blocking ring, even/odd Send/Recv), N = %ld, p = %d ===\n", N, p);
        fflush(stdout);
    }
    if (N <= 16) print_full(C, my_rows);
    if (rank == 0) {
        printf("Per process:\n  %4s %8s %12s %12s %12s\n", "rank", "rows", "comp (s)", "comm (s)", "memory (MiB)");
        for (int r = 0; r < p; r++)
            printf("  %4d %8ld %12.6f %12.6f %12.1f\n", r, rows_of(r), all[3 * r], all[3 * r + 1], all[3 * r + 2]);
        printf("time %.6f s\n", t_max);
        printf("RESULT task=1.3 N=%ld p=%d threads=1 time=%.6f\n", N, p, t_max);
        printf("Entries of C:\n");
        fflush(stdout);
        free(all);
    }
    print_entries(C, my_start, my_rows);

    free(A); free(C); free(Bbuf[0]); free(Bbuf[1]);
    MPI_Finalize();
    return 0;
}
