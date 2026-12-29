/* Thread pool under conditions the kernels never create: a forked child and a
 * process that cannot start all its threads. Both used to hang, so alarm()
 * turns a regression into a failure instead of a stuck run. */
#define _DEFAULT_SOURCE
#define _DARWIN_C_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/wait.h>
#include "pool.h"

enum { N = 1000 };
static int hits[N];

static void mark(void *ctx, int b, int e, int worker) {
    (void)ctx; (void)worker;
    for (int i = b; i < e; i++) hits[i]++;
}

static int covered_once(void) {
    memset(hits, 0, sizeof hits);
    tk_parallel_for(N, mark, NULL);
    for (int i = 0; i < N; i++) if (hits[i] != 1) return 0;
    return 1;
}

static int shared_covers(int n, int grain, int threads) {
    memset(hits, 0, sizeof hits);
    tk_parallel_for_shared(n, grain, threads, mark, NULL);
    for (int i = 0; i < N; i++) if (hits[i] != (i < n)) return 0;
    return 1;
}
static int shared_once(void) {
    for (int threads = 1; threads <= 12; threads++)
        for (int grain = 1; grain <= 65; grain += 8)
            if (!shared_covers(N, grain, threads) || !shared_covers(N - 1, grain, threads)
                || !shared_covers(1, grain, threads) || !shared_covers(0, grain, threads))
                return 0;
    return 1;
}

static int in_child(int (*body)(void)) {
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) { alarm(10); _exit(body() ? 0 : 1); }
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

/* pthread_create, failing after the first two calls when asked to. */
static int fail_create = 0, created = 0;
int tk_test_pthread_create(pthread_t *t, const pthread_attr_t *a,
                           void *(*fn)(void *), void *arg) {
    if (fail_create && created >= 2) return 11;   /* EAGAIN */
    created++;
    return pthread_create(t, a, fn, arg);
}

static int short_of_threads(void) {
    fail_create = 1; created = 0;                 /* the child builds a new pool */
    return covered_once() && tk_num_threads() == 3;
}
static int grandchild(void) { return covered_once() && in_child(covered_once); }

int main(void) {
    int bad = 0;
    alarm(60);
#define T(cond, msg) do { const int ok = (cond); bad += !ok; \
        printf("  [%s] %s\n", ok ? "OK" : "!!", msg); } while (0)
    printf("thread pool (%d threads):\n", tk_num_threads());
    T(covered_once(), "every index runs exactly once");
    T(shared_once(), "also when rows are taken from a shared counter");
    T(in_child(covered_once), "a forked child builds its own pool");
    T(covered_once(), "the parent's pool still works after the fork");
    T(in_child(grandchild), "so does a child of the child");
    T(in_child(short_of_threads), "two threads started out of many: the pool uses those");
    printf("\n%s\n", bad ? "FAILED" : "ALL PASSED");
    return bad != 0;
}
