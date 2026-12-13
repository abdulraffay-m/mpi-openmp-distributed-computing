/*
 * Dense matrix multiplication C = A x B on one node
 *              (serial i-j-k, serial i-k-j, OpenMP i-k-j)
 *
 * Build : gcc -O2 -fopenmp openmp.c -o task1_1
 * Run   : ./task1_1 N            (N = 8, 1000, 2000; N = 4000 runs only the serial i-k-j
 *                                 and OpenMP versions, i-j-k is skipped there)
 *
 * Why i-k-j is faster than i-j-k (row-major storage):
 *   i-j-k: the inner loop walks B[k][j] down a COLUMN (stride N doubles),
 *          so almost every access touches a new cache line -> cache misses.
 *   i-k-j: A[i][k] is fixed in a register, and the inner loop walks
 *          B[k][*] and C[i][*] along ROWS (stride 1), so every cache line
 *          brought in is fully used and the loop can be vectorised.
 *
 * Why no two threads write the same element of C:
 *   "omp parallel for" splits the OUTER loop over i (rows of C). Thread t
 *   only ever writes C[i][*] for the rows i it was given, and each row is
 *   given to exactly one thread. A and B are only read. So there is no race
 *   and no need for atomic/critical.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static void init(double *A, double *B, long N)
{
    for (long i = 0; i < N; i++)
        for (long j = 0; j < N; j++) {
            A[i * N + j] = ((2 * i + j) % 7) - 3;
            B[i * N + j] = ((i + 3 * j) % 5) - 1;
        }
}

static void zero(double *C, long N)
{
    for (long x = 0; x < N * N; x++) C[x] = 0.0;
}

static void matmul_ijk(const double *A, const double *B, double *C, long N)
{
    for (long i = 0; i < N; i++)
        for (long j = 0; j < N; j++) {
            double sum = 0.0;
            for (long k = 0; k < N; k++)
                sum += A[i * N + k] * B[k * N + j];   /* B walked by column */
            C[i * N + j] = sum;
        }
}

static void matmul_ikj(const double *A, const double *B, double *C, long N)
{
    for (long i = 0; i < N; i++)
        for (long k = 0; k < N; k++) {
            double a = A[i * N + k];
            for (long j = 0; j < N; j++)
                C[i * N + j] += a * B[k * N + j];     /* B and C walked by row */
        }
}

/* [OPENMP] rows of C are split among threads.
 * Shared : A, B, C, N.   Private : i (loop variable), k, j, a (declared inside). */
static void matmul_ikj_omp(const double *A, const double *B, double *C, long N)
{
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < N; i++)
        for (long k = 0; k < N; k++) {
            double a = A[i * N + k];
            for (long j = 0; j < N; j++)
                C[i * N + j] += a * B[k * N + j];
        }
}

static char summary[4096];

/* tag = short name for the machine-readable RESULT line collected by run.sh */
static void print_result(const char *name, const char *tag, int threads, const double *C, long N, double t)
{
    size_t len = strlen(summary);
    snprintf(summary + len, sizeof(summary) - len, "RESULT task=1.1 version=%s N=%ld threads=%d time=%.6f\n",
             tag, N, threads, t);

    if (N <= 16) {
        printf("%s (%d thread%s), full matrix C:\n", name, threads, threads > 1 ? "s" : "");
        for (long i = 0; i < N; i++) {
            for (long j = 0; j < N; j++) printf("%5.0f", C[i * N + j]);
            printf("\n");
        }
        printf("time %.6f s\n\n", t);
        return;
    }
    printf("%-14s %7d  %8.0f %8.0f %8.0f %10.0f %10.0f  %10.6f\n", name, threads,
           C[0], C[1], C[N], C[(N / 2) * N + N / 2], C[(N - 1) * N + N - 1], t);
}

int main(int argc, char **argv)
{
    long N = (argc > 1) ? atol(argv[1]) : 1000;
    double *A = malloc(N * N * sizeof(double));
    double *B = malloc(N * N * sizeof(double));
    double *C = malloc(N * N * sizeof(double));
    if (!A || !B || !C) { fprintf(stderr, "out of memory\n"); return 1; }
    init(A, B, N);

    int max_threads = omp_get_max_threads();    /* cores of the node, or OMP_NUM_THREADS if set */
    printf("=== Task 1.1: C = A x B, N = %ld, cores used on this node = %d ===\n\n", N, max_threads);
    if (N > 16)
        printf("%-14s %7s  %8s %8s %8s %10s %10s  %10s\n", "version", "threads",
               "C(0,0)", "C(0,1)", "C(1,0)", "C(N/2,N/2)", "C(N-1,N-1)", "time (s)");

    double t;

    if (N <= 2000) {        /* i-j-k is only asked for N = 1000, 2000 (it is very slow beyond) */
        zero(C, N);
        t = omp_get_wtime();
        matmul_ijk(A, B, C, N);
        t = omp_get_wtime() - t;
        print_result("serial i-j-k", "ijk", 1, C, N, t);
    }

    zero(C, N);
    t = omp_get_wtime();
    matmul_ikj(A, B, C, N);
    t = omp_get_wtime() - t;
    print_result("serial i-k-j", "ikj", 1, C, N, t);

    /* thread counts 1, 2, 4, ... up to the number of cores (plus the core count itself) */
    for (int th = 1; ; th *= 2) {
        if (th > max_threads) th = max_threads;
        omp_set_num_threads(th);
        zero(C, N);
        t = omp_get_wtime();
        matmul_ikj_omp(A, B, C, N);
        t = omp_get_wtime() - t;
        print_result("OpenMP i-k-j", "ikj_omp", th, C, N, t);
        if (th == max_threads) break;
    }
    printf("\n%s\n", summary);

    free(A); free(B); free(C);
    return 0;
}
