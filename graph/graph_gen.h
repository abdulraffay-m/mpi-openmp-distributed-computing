/*
 * graph_gen.h: synthetic social-network generator.
 *              Any process can create the links of any user without communication.
 */
#ifndef GRAPH_GEN_H
#define GRAPH_GEN_H

#include <stdint.h>

#define F 16          /* numbers per user h(i)           */
#define T 10          /* number of steps                 */
#define HALO 128      /* links go at most 128 users away */

static inline uint32_t hash32(uint32_t x)
{
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

/* number of links of user i (n users in total) */
static inline int degree(long i, long n)
{
    uint32_t h = hash32((uint32_t) i);
    if (i < n / 10 && h % 4 == 0)
        return 64 + (int) (h % 64);   /* popular user */
    return 4 + (int) (h % 9);         /* normal user  */
}

/* the k-th link of user i (0 <= k < degree) goes to user
 * (i + link_offset(i, k) + n) % n, where -128 <= link_offset <= 128 */
static inline int link_offset(long i, int k)
{
    uint32_t h = hash32((uint32_t) (i * 131 + k * 7 + 1));
    return (int) (h % 257) - 128;
}

/* the value of every link of row i is 1.0 / degree(i, n) */

/* starting values h(i, f) */
static inline double h_init(long i, int f)
{
    return ((31 * i + 17 * f) % 100) / 100.0;
}

#endif
