/*
 * Sparse "average of my friends" step H_new = W x H with W in CSR,
 *              serial and OpenMP with schedule(static) vs schedule(dynamic, 64).
 *
 * Build : gcc -O2 -fopenmp openmp.c -o task2_1
 * Run   : OMP_NUM_THREADS=8 ./task2_1 n        (e.g. n = 100000, 1000000)
 *
 * Why static and dynamic differ:
 *   schedule(static) gives every thread one equal block of ROWS. But the work
 *   of a row is its number of LINKS, and all popular users (64..127 links)
 *   are among the first 10 % of users. So thread 0 (and maybe 1) gets far more
 *   links than the others and the rest wait for it at the end of the loop.
 *   The printed "links per thread" table shows this imbalance directly.
 *   schedule(dynamic, 64) hands out chunks of 64 rows to whichever thread is
 *   free, so the heavy rows are spread over all threads and nobody idles.
 *
 * No race: each row i (one user) is computed by exactly one thread, which
 * writes only Hnew[i][*]; H, row_ptr, col_idx and val are only read.
 * acc[] is declared inside the loop, so it is private to each thread.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "graph_gen.h"

static long n;
static long *row_ptr;
static int *col_idx;
static double *val;

/* CSR arrays from the generator */
static void build_csr(void)
{
    row_ptr = malloc((n + 1) * sizeof(long));
    row_ptr[0] = 0;
    for (long i = 0; i < n; i++) row_ptr[i + 1] = row_ptr[i] + degree(i, n);
    col_idx = malloc(row_ptr[n] * sizeof(int));
    val     = malloc(row_ptr[n] * sizeof(double));
    for (long i = 0; i < n; i++) {
        int d = degree(i, n);
        for (int k = 0; k < d; k++) {
            col_idx[row_ptr[i] + k] = (int)((i + link_offset(i, k) + n) % n);
            val[row_ptr[i] + k] = 1.0 / d;
        }
    }
}

/* one step, serial */
static void step_serial(const double *H, double *Hnew)
{
    for (long i = 0; i < n; i++) {
        double acc[F] = {0};
        for (long k = row_ptr[i]; k < row_ptr[i + 1]; k++)
            for (int f = 0; f < F; f++)
                acc[f] += val[k] * H[(long) col_idx[k] * F + f];
        for (int f = 0; f < F; f++) Hnew[i * F + f] = acc[f];
    }
}

/* [OPENMP] equal blocks of rows per thread */
static void step_static(const double *H, double *Hnew)
{
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) {
        double acc[F] = {0};
        for (long k = row_ptr[i]; k < row_ptr[i + 1]; k++)
            for (int f = 0; f < F; f++)
                acc[f] += val[k] * H[(long) col_idx[k] * F + f];
        for (int f = 0; f < F; f++) Hnew[i * F + f] = acc[f];
    }
}

/* [OPENMP] chunks of 64 rows handed out on demand */
static void step_dynamic(const double *H, double *Hnew)
{
    #pragma omp parallel for schedule(dynamic, 64)
    for (long i = 0; i < n; i++) {
        double acc[F] = {0};
        for (long k = row_ptr[i]; k < row_ptr[i + 1]; k++)
            for (int f = 0; f < F; f++)
                acc[f] += val[k] * H[(long) col_idx[k] * F + f];
        for (int f = 0; f < F; f++) Hnew[i * F + f] = acc[f];
    }
}

static char summary[1024];

static void run(const char *name, const char *tag, int threads, void (*step)(const double *, double *),
                double *H, double *Hnew)
{
    for (long i = 0; i < n; i++)
        for (int f = 0; f < F; f++) H[i * F + f] = h_init(i, f);

    double t = omp_get_wtime();
    for (int s = 0; s < T; s++) {
        step(H, Hnew);
        double *tmp = H; H = Hnew; Hnew = tmp;   /* swap H and Hnew */
    }
    t = omp_get_wtime() - t;

    printf("%-18s %7d  %16.12f %16.12f %16.12f  %10.6f %10.6f\n", name, threads,
           H[0], H[12345L * F + 7], H[(n - 1) * F + 15], t, t / T);
    size_t len = strlen(summary);
    snprintf(summary + len, sizeof(summary) - len,
             "RESULT task=2.1 version=%s n=%ld threads=%d time=%.6f per_step=%.6f\n", tag, n, threads, t, t / T);
}

/* [OPENMP] count how many links each thread handles under a schedule.
 * schedule(static) is deterministic, so this is exactly the split used above. */
static void links_per_thread(int threads)
{
    long *cnt_s = calloc(threads, sizeof(long)), *cnt_d = calloc(threads, sizeof(long));
    #pragma omp parallel
    {
        int t = omp_get_thread_num();
        long c = 0;
        #pragma omp for schedule(static)
        for (long i = 0; i < n; i++) c += row_ptr[i + 1] - row_ptr[i];
        cnt_s[t] = c;
        c = 0;
        #pragma omp for schedule(dynamic, 64)
        for (long i = 0; i < n; i++) c += row_ptr[i + 1] - row_ptr[i];
        cnt_d[t] = c;
    }
    long max_s = 0, max_d = 0;
    printf("\nLinks handled by each thread (per step):\n  %6s %16s %18s\n", "thread", "static", "dynamic,64 (1 run)");
    for (int t = 0; t < threads; t++) {
        printf("  %6d %16ld %18ld\n", t, cnt_s[t], cnt_d[t]);
        if (cnt_s[t] > max_s) max_s = cnt_s[t];
        if (cnt_d[t] > max_d) max_d = cnt_d[t];
    }
    double avg = (double) row_ptr[n] / threads;
    printf("  max / average : static %.2f, dynamic %.2f  (1.00 = perfectly balanced)\n",
           max_s / avg, max_d / avg);
    free(cnt_s); free(cnt_d);
}

int main(int argc, char **argv)
{
    n = (argc > 1) ? atol(argv[1]) : 100000;
    int threads = omp_get_max_threads();

    build_csr();
    double *H = malloc(n * F * sizeof(double)), *Hnew = malloc(n * F * sizeof(double));

    printf("=== Task 2.1: CSR step with OpenMP, n = %ld, links = %ld, T = %d ===\n\n",
           n, row_ptr[n], T);
    printf("%-18s %7s  %16s %16s %16s  %10s %10s\n", "version", "threads",
           "H(0,0)", "H(12345,7)", "H(n-1,15)", "time (s)", "per step");
    run("serial", "serial", 1, step_serial, H, Hnew);
    run("OpenMP static", "static", threads, step_static, H, Hnew);
    run("OpenMP dynamic,64", "dynamic64", threads, step_dynamic, H, Hnew);
    links_per_thread(threads);
    printf("\n%s\n", summary);

    free(H); free(Hnew); free(row_ptr); free(col_idx); free(val);
    return 0;
}
