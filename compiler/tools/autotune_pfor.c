// Host driver of compiler/tools/autotune.py's ahead-of-time compiled
// benchmarks: main() runs the workload's bench_main (a
// compiler/transforms/<schedule>.bench.mlir lowered and compiled for this
// CPU) after starting the host stand-in of the guest's parallel-loop
// runtime, work_parallel_for (guest/sched/pfor.mlir, the call
// ring0-lower-work emits for work.parallel_for), so a schedule that makes
// tasks is timed running them on several CPUs, as in the guest.
//
// The stand-in: a fixed pool of R0_TUNE_THREADS - 1 workers (default 1:
// none), each pinned to its own CPU of the process's affinity mask (the
// caller runs on the first), parked on a condition variable between
// loops.  A loop [lb, ub) is cut into chunks of `grain` iterations (0: an
// even share per thread) that every participant claims with an atomic
// fetch-add until none remain (dynamic self-scheduling, Polychronopoulos
// and Kuck 1987); the caller returns when every claimed chunk has run.
// A nested loop (called from inside a body) runs inline, as the guest's
// does when no CPU is free.  O(n / grain) chunk claims per loop.
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef void (*body_fn)(void *env, int64_t lo, int64_t hi);

void bench_main(void);

static struct {
  pthread_mutex_t mu;
  pthread_cond_t start, done;
  int threads;
  uint64_t generation; // bumped once per loop, under mu
  int running;         // workers still inside the current loop, under mu
  body_fn body;
  void *env;
  int64_t ub, chunk;
  _Atomic int64_t next;
} pool = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER,
          PTHREAD_COND_INITIALIZER};

static _Thread_local int in_loop;

static void run_chunks(void) {
  in_loop = 1;
  for (;;) {
    int64_t lo = atomic_fetch_add(&pool.next, pool.chunk);
    if (lo >= pool.ub)
      break;
    int64_t hi = lo + pool.chunk < pool.ub ? lo + pool.chunk : pool.ub;
    pool.body(pool.env, lo, hi);
  }
  in_loop = 0;
}

static cpu_set_t available;

static void pin(int nth) {
  cpu_set_t one;
  for (int c = 0; c < CPU_SETSIZE; ++c) {
    if (!CPU_ISSET(c, &available) || nth-- != 0)
      continue;
    CPU_ZERO(&one);
    CPU_SET(c, &one);
    if (sched_setaffinity(0, sizeof one, &one)) {
      perror("autotune_pfor: sched_setaffinity");
      exit(1);
    }
    return;
  }
  fprintf(stderr, "autotune_pfor: requested CPU outside affinity mask\n");
  exit(1);
}

static void *worker(void *arg) {
  pin((int)(intptr_t)arg);
  uint64_t seen = 0;
  pthread_mutex_lock(&pool.mu);
  for (;;) {
    while (pool.generation == seen)
      pthread_cond_wait(&pool.start, &pool.mu);
    seen = pool.generation;
    pthread_mutex_unlock(&pool.mu);
    run_chunks();
    pthread_mutex_lock(&pool.mu);
    if (--pool.running == 0)
      pthread_cond_signal(&pool.done);
  }
  return NULL;
}

void work_parallel_for(body_fn body, void *env, int64_t lb, int64_t ub,
                       int64_t grain, int64_t cost, int64_t cls) {
  (void)cost;
  (void)cls;
  if (ub <= lb)
    return;
  int64_t n = ub - lb;
  if (in_loop || pool.threads == 1) {
    body(env, lb, ub);
    return;
  }
  int64_t chunk = grain > 0 ? grain : (n + pool.threads - 1) / pool.threads;
  pthread_mutex_lock(&pool.mu);
  pool.body = body;
  pool.env = env;
  pool.ub = ub;
  pool.chunk = chunk;
  atomic_store(&pool.next, lb);
  pool.running = pool.threads - 1;
  ++pool.generation;
  pthread_cond_broadcast(&pool.start);
  pthread_mutex_unlock(&pool.mu);
  run_chunks();
  pthread_mutex_lock(&pool.mu);
  while (pool.running)
    pthread_cond_wait(&pool.done, &pool.mu);
  pthread_mutex_unlock(&pool.mu);
}

int main(void) {
  const char *t = getenv("R0_TUNE_THREADS");
  pool.threads = t ? atoi(t) : 1;
  if (pool.threads < 1) {
    fprintf(stderr, "autotune_pfor: R0_TUNE_THREADS=%s\n", t);
    return 2;
  }
  if (sched_getaffinity(0, sizeof available, &available)) {
    perror("autotune_pfor: sched_getaffinity");
    return 1;
  }
  pin(0);
  for (int i = 1; i < pool.threads; ++i) {
    pthread_t th;
    int err = pthread_create(&th, NULL, worker, (void *)(intptr_t)i);
    if (err) {
      fprintf(stderr, "autotune_pfor: pthread_create: error %d\n", err);
      return 1;
    }
  }
  bench_main();
  return 0;
}
