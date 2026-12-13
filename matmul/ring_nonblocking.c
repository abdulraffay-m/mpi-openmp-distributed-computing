/*
 * Version C - non-blocking ring (MPI_Isend / MPI_Irecv / MPI_Waitall)
 *              with two B buffers, overlap of communication with computation,
 *              and OpenMP threads inside each process (hybrid MPI + OpenMP).
 *
 * Build : mpicc -O2 -fopenmp ring_nonblocking.c -o task1_4
 * Run   : OMP_NUM_THREADS=T mpirun -np P ./task1_4 N
 *
 * Two buffers: Bbuf[cur] holds the block being multiplied (and being SENT),
 * Bbuf[1-cur] is being filled by the incoming block. They swap every step.
 *
 * Why a buffer must not be changed or read while its message is in progress:
 *   MPI_Isend / MPI_Irecv only START the transfer and return immediately; MPI
 *   may still be copying from / writing into the buffer in the background
 *   until MPI_Wait(all) says the request is complete.
 *   - Writing into a send buffer early could send half-old, half-new data.
 *   - Reading a receive buffer early gives data that has not arrived yet.
 *   That is why we multiply with Bbuf[cur] (only READ, which is allowed for a
 *   send buffer) and touch Bbuf[1-cur] only after MPI_Waitall.
 *
 * MPI is started with MPI_Init and MPI is called only OUTSIDE the
 * "omp parallel" region; the OpenMP threads only do computation.
 */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <omp.h>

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
    int threads = omp_get_max_threads();

    long my_rows = rows_of(rank), my_start = start_of(rank);
    long max_rows = rows_of(0);
    int left = (rank - 1 + p) % p, right = (rank + 1) % p;

    double *A = malloc((my_rows > 0 ? my_rows : 1) * N * sizeof(double));
    double *C = calloc((my_rows > 0 ? my_rows : 1) * N, sizeof(double));
    double *Bbuf[2];
    Bbuf[0] = malloc(max_rows * N * sizeof(double));
    Bbuf[1] = malloc(max_rows * N * sizeof(double));
    double mem_bytes = (double)(2 * my_rows * N + 2 * max_rows * N) * sizeof(double);

    for (long i = 0; i < my_rows; i++)
        for (long j = 0; j < N; j++) {
            long gi = my_start + i;
            A[i * N + j]       = ((2 * gi + j) % 7) - 3;
            Bbuf[0][i * N + j] = ((gi + 3 * j) % 5) - 1;
        }

    double t_comp = 0.0, t_comm = 0.0, t_max;
    int cur = 0;                                   /* Bbuf[0] holds my own block B_r */
    MPI_Request req[2];

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int s = 0; s < p; s++) {
        int q = (rank + s) % p;                    /* owner of the block I hold now */
        int q_next = (rank + s + 1) % p;           /* owner of the block I get next */
        long qs = start_of(q), qr = rows_of(q);
        double ts;

        /* [P2P] [OVERLAP] start moving the next block, do not wait yet */
        if (s < p - 1) {
            ts = MPI_Wtime();
            MPI_Irecv(Bbuf[1 - cur], (int)(rows_of(q_next) * N), MPI_DOUBLE, right, 0,
                      MPI_COMM_WORLD, &req[0]);
            MPI_Isend(Bbuf[cur], (int)(qr * N), MPI_DOUBLE, left, 0, MPI_COMM_WORLD, &req[1]);
            t_comm += MPI_Wtime() - ts;
        }

        /* [OPENMP] [OVERLAP] multiply while the messages travel:
         * C_r += A_r[:, columns of block q] x Bbuf[cur]; rows of C split among threads */
        ts = MPI_Wtime();
        double *Bq = Bbuf[cur];
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < my_rows; i++)
            for (long k = 0; k < qr; k++) {
                double a = A[i * N + qs + k];
                for (long j = 0; j < N; j++)
                    C[i * N + j] += a * Bq[k * N + j];
            }
        t_comp += MPI_Wtime() - ts;

        /* [P2P] wait: Bbuf[1-cur] is now full, Bbuf[cur] is free again */
        if (s < p - 1) {
            ts = MPI_Wtime();
            MPI_Waitall(2, req, MPI_STATUSES_IGNORE);
            t_comm += MPI_Wtime() - ts;
            cur = 1 - cur;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_local = MPI_Wtime() - t0;
    MPI_Reduce(&t_local, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* [COLLECTIVE] per-process multiply / waiting time and memory on rank 0 */
    double mine[3] = {t_comp, t_comm, mem_bytes / (1024.0 * 1024.0)};
    double *all = (rank == 0) ? malloc(3 * p * sizeof(double)) : NULL;
    MPI_Gather(mine, 3, MPI_DOUBLE, all, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("=== Task 1.4: Version C (non-blocking ring + OpenMP), N = %ld, p = %d, threads = %d ===\n",
               N, p, threads);
        fflush(stdout);
    }
    if (N <= 16) print_full(C, my_rows);
    if (rank == 0) {
        printf("Per process:\n  %4s %8s %14s %14s %12s\n", "rank", "rows", "multiply (s)", "waiting (s)", "memory (MiB)");
        for (int r = 0; r < p; r++)
            printf("  %4d %8ld %14.6f %14.6f %12.1f\n", r, rows_of(r), all[3 * r], all[3 * r + 1], all[3 * r + 2]);
        printf("time %.6f s\n", t_max);
        printf("RESULT task=1.4 N=%ld p=%d threads=%d time=%.6f\n", N, p, threads, t_max);
        printf("Entries of C:\n");
        fflush(stdout);
        free(all);
    }
    print_entries(C, my_start, my_rows);

    free(A); free(C); free(Bbuf[0]); free(Bbuf[1]);
    MPI_Finalize();
    return 0;
}
