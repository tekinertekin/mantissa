#ifndef MANTISSA_POOL_H
#define MANTISSA_POOL_H

#include <stddef.h>

/* Internal fork-join thread pool. The pool is created once (lazily) and reused,
 * so there is no per-call thread creation — safe for a hot path called millions
 * of times. On platforms without pthreads it degrades to a serial call. */

/* `worker` is the chunk's index in [0, tk_num_threads()); use it to index
 * per-thread scratch (e.g. partial reduction buffers). */
typedef void (*tk_row_fn)(void *ctx, int begin, int end, int worker);

/* Split [0, n) into contiguous chunks, run fn(ctx, begin, end, worker) on each
 * across the pool, and block until all are done. Rows are disjoint, so callers
 * write their own output slice with no locking. */
void tk_parallel_for(int n, tk_row_fn fn, void *ctx);

/* Same, on at most `threads` workers (worker < threads), with chunk boundaries
 * at multiples of `grain` so blocked kernels do not get a ragged edge each. */
void tk_parallel_for_n(int n, int grain, int threads, tk_row_fn fn, void *ctx);

/* Same workers, but they take `grain` rows at a time from a shared counter, so a
 * fast core does more of the job than a slow one and fn may run several times per
 * worker. Only for jobs whose result does not depend on who ran which rows. */
void tk_parallel_for_shared(int n, int grain, int threads, tk_row_fn fn, void *ctx);

/* How many workers a job of `work` MACs is worth: 1 below TK_MT_MIN_WORK, up to
 * TK_MT_SMALL below `full`, the whole pool from there. */
int tk_threads_for(size_t work, size_t full);

/* Total workers including the calling thread (1 == serial). Honors the
 * MANTISSA_THREADS environment variable; defaults to the online CPU count. */
int tk_num_threads(void);

/* Parallelize a layer op only above this much work (out_dim * in_dim); smaller
 * layers run serially so pool overhead never hurts the many-small-calls case. */
#ifndef TK_MT_MIN_WORK
#define TK_MT_MIN_WORK (1 << 18)
#endif

/* Below these, a job runs on four threads. Waking a 10-core M4's whole pool
 * costs ~19 us against ~7 us for four, and the slower cores then hold up the
 * join. Dense layers are cheap per MAC, so they need more MACs to pay for it
 * than convolutions do. Measured per shape, see docs/DESIGN.md. */
#define TK_MT_SMALL 4
#ifndef TK_MT_FULL_DENSE
#define TK_MT_FULL_DENSE ((size_t)1 << 24)
#endif
#ifndef TK_MT_FULL_CONV
#define TK_MT_FULL_CONV ((size_t)1 << 21)
#endif
#ifndef TK_MT_FULL_GEMV
#define TK_MT_FULL_GEMV ((size_t)1 << 22)
#endif

#endif /* MANTISSA_POOL_H */
