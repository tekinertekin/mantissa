#include "pool.h"

#if defined(__APPLE__) || defined(__linux__) || defined(__unix__)
#define TK_HAVE_PTHREADS 1
#endif

int tk_threads_for(size_t work, size_t full) {
    if (work < TK_MT_MIN_WORK) return 1;
    const int all = tk_num_threads();
    return (work < full && all > TK_MT_SMALL) ? TK_MT_SMALL : all;
}

void tk_parallel_for(int n, tk_row_fn fn, void *ctx) {
    tk_parallel_for_n(n, 1, tk_num_threads(), fn, ctx);
}

#ifndef TK_HAVE_PTHREADS
/* No pthreads (e.g. bare Windows build): run serially. */
void tk_parallel_for_n(int n, int grain, int threads, tk_row_fn fn, void *ctx) {
    (void)grain; (void)threads;
    fn(ctx, 0, n, 0);
}
void tk_parallel_for_shared(int n, int grain, int threads, tk_row_fn fn, void *ctx) {
    (void)grain; (void)threads;
    fn(ctx, 0, n, 0);
}
int  tk_num_threads(void) { return 1; }
#else

#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#include <stdlib.h>

#define TK_MAX_THREADS 64

static pthread_t      g_threads[TK_MAX_THREADS];
static int            g_workers = 0;                 /* background threads (main is +1) */
static pthread_mutex_t g_lock     = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_dispatch = PTHREAD_MUTEX_INITIALIZER; /* serialize concurrent callers */
/* Two wait groups, so a small job wakes only the first TK_MT_SMALL-1 workers. */
static pthread_cond_t  g_work[2]  = { PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER };
static pthread_cond_t  g_done     = PTHREAD_COND_INITIALIZER;
static unsigned long  g_gen[2]  = { 0, 0 };          /* job generation, per group */
static int            g_pending = 0;                 /* workers still running the job */
static tk_row_fn      g_fn      = NULL;
static void          *g_ctx     = NULL;
static int            g_n       = 0;
static int            g_grain   = 1;
static int            g_total   = 1;                 /* workers on this job, caller included */

/* Contiguous chunk [*b,*e) for worker `idx` of `total`, splitting n rows into
 * runs of `grain`; only the last non-empty chunk can end off the grid. */
static void chunk(int idx, int total, int n, int grain, int *b, int *e) {
    const int units = n / grain + (n % grain != 0);
    const int base = units / total, rem = units % total;
    const int begin = idx * base + (idx < rem ? idx : rem);
    const int end = begin + base + (idx < rem ? 1 : 0);
    *b = begin * grain < n ? begin * grain : n;
    *e = end * grain < n ? end * grain : n;
}

static void *worker(void *arg) {
    const int id = (int)(long)arg;                   /* 0 .. g_workers-1 */
    const int group = id >= TK_MT_SMALL - 1;
    unsigned long seen = 0;
    for (;;) {
        pthread_mutex_lock(&g_lock);
        while (g_gen[group] == seen) pthread_cond_wait(&g_work[group], &g_lock);
        seen = g_gen[group];
        tk_row_fn fn = g_fn; void *ctx = g_ctx;
        const int n = g_n, grain = g_grain, total = g_total;
        pthread_mutex_unlock(&g_lock);

        if (id >= total - 1) continue;               /* woken, but not on this job */

        int b, e; chunk(id, total, n, grain, &b, &e);
        if (e > b) fn(ctx, b, e, id);

        pthread_mutex_lock(&g_lock);
        if (--g_pending == 0) pthread_cond_signal(&g_done);
        pthread_mutex_unlock(&g_lock);
    }
    return NULL;
}

static pthread_once_t g_once = PTHREAD_ONCE_INIT;

/* Threads do not survive fork(), so a child would wait on workers it does not
 * have (Python's multiprocessing forks by default on older Linux Pythons).
 * Fork between jobs, then let the child build its own pool on first use. */
static void fork_prepare(void) {
    pthread_mutex_lock(&g_dispatch);
    pthread_mutex_lock(&g_lock);
}
static void fork_parent(void) {
    pthread_mutex_unlock(&g_lock);
    pthread_mutex_unlock(&g_dispatch);
}
static void fork_child(void) {
    static const pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_mutex_init(&g_lock, NULL);
    pthread_mutex_init(&g_dispatch, NULL);
    pthread_cond_init(&g_work[0], NULL);
    pthread_cond_init(&g_work[1], NULL);
    pthread_cond_init(&g_done, NULL);
    g_workers = 0; g_pending = 0; g_gen[0] = g_gen[1] = 0;
    g_once = once;
}

static void pool_create(void) {
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    const char *env = getenv("MANTISSA_THREADS");
    int want = env ? atoi(env) : (int)cores;
    if (want < 1) want = 1;
    if (want > TK_MAX_THREADS) want = TK_MAX_THREADS;

    /* Workers only run row kernels (shallow frames, no VLAs), so cap their
     * stacks at 512 KiB — the macOS default, but 16x below glibc's
     * RLIMIT_STACK-sized default (commonly 8 MiB *per worker*). Clamped to
     * the platform minimum; sized generously for sanitizer builds. */
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    {
        size_t stack = 512u * 1024u;
        long   smin  = sysconf(_SC_THREAD_STACK_MIN);
        if (smin > 0 && (size_t)smin > stack) stack = (size_t)smin;
        pthread_attr_setstacksize(&attr, stack);
    }
    /* Count the threads that actually start: a worker that never existed would
     * leave the first parallel call waiting for it forever. Holding g_lock keeps
     * early starters from reading g_workers before it is final. */
    pthread_mutex_lock(&g_lock);
    g_workers = 0;
    while (g_workers < want - 1
           && pthread_create(&g_threads[g_workers], &attr, worker,
                             (void *)(long)g_workers) == 0)
        g_workers++;
    pthread_mutex_unlock(&g_lock);
    pthread_attr_destroy(&attr);

    /* Children inherit the handlers; registering again would lock twice. */
    static int hooked = 0;
    if (!hooked) { hooked = 1; pthread_atfork(fork_prepare, fork_parent, fork_child); }
}
static void pool_init(void) { pthread_once(&g_once, pool_create); }

int tk_num_threads(void) { pool_init(); return g_workers + 1; }

void tk_parallel_for_n(int n, int grain, int threads, tk_row_fn fn, void *ctx) {
    pool_init();
    if (grain < 1) grain = 1;
    const int units = n / grain + (n % grain != 0);
    int total = threads < g_workers + 1 ? threads : g_workers + 1;
    if (total > units) total = units;                /* nobody wakes for an empty chunk */
    if (total <= 1) { fn(ctx, 0, n, 0); return; }

    pthread_mutex_lock(&g_dispatch);                 /* one job through the pool at a time */
    pthread_mutex_lock(&g_lock);
    g_fn = fn; g_ctx = ctx; g_n = n; g_grain = grain; g_total = total;
    g_pending = total - 1;
    g_gen[0]++;
    pthread_cond_broadcast(&g_work[0]);
    if (total > TK_MT_SMALL) { g_gen[1]++; pthread_cond_broadcast(&g_work[1]); }
    pthread_mutex_unlock(&g_lock);

    int b, e; chunk(total - 1, total, n, grain, &b, &e);   /* main takes the last chunk */
    if (e > b) fn(ctx, b, e, total - 1);

    pthread_mutex_lock(&g_lock);
    while (g_pending > 0) pthread_cond_wait(&g_done, &g_lock);
    pthread_mutex_unlock(&g_lock);
    pthread_mutex_unlock(&g_dispatch);
}

typedef struct {
    tk_row_fn fn;
    void *ctx;
    atomic_int next;                                 /* first row nobody has taken */
    int n, grain;
} tk_shared_job;

static void take_rows(void *p, int begin, int end, int worker) {
    (void)begin; (void)end;
    tk_shared_job *job = (tk_shared_job *)p;
    for (;;) {
        const int b = atomic_fetch_add_explicit(&job->next, job->grain,
                                                memory_order_relaxed);
        if (b >= job->n) return;
        const int left = job->n - b;
        job->fn(job->ctx, b, b + (left < job->grain ? left : job->grain), worker);
    }
}

void tk_parallel_for_shared(int n, int grain, int threads, tk_row_fn fn, void *ctx) {
    if (grain < 1) grain = 1;
    const int units = n / grain + (n % grain != 0);
    if (threads > units) threads = units;
    if (threads <= 1) { fn(ctx, 0, n, 0); return; }
    tk_shared_job job = { .fn = fn, .ctx = ctx, .n = n, .grain = grain };
    atomic_init(&job.next, 0);
    tk_parallel_for_n(threads, 1, threads, take_rows, &job);   /* one loop each */
}

#endif /* TK_HAVE_PTHREADS */
