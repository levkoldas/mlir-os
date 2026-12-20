// RUN: r0-opt %s | r0-opt | FileCheck %s

// CHECK-LABEL: func.func @uses
func.func @uses(%o: !llvm.ptr, %v: i64) -> i64 {
  // CHECK: work.spawn @child(%{{.*}}) batch
  %t = work.spawn @child(%o) batch
  // CHECK: work.spawn @child(%{{.*}}) io on %{{.*}}
  %pinned = work.spawn @child(%o) io on %v
  // CHECK: work.spawn @child(%{{.*}}) io near %{{.*}}
  %near = work.spawn @child(%o) io near %v
  // CHECK: work.start @cont(%{{.*}}) io
  %ok = work.start @cont(%o) io
  // CHECK: work.run @cont(%{{.*}}) batch
  work.run @cont(%o) batch
  // CHECK: work.handoff @cont_resume(%{{.*}}, %{{.*}}) io
  %c1 = arith.constant 1 : i64
  %h = work.handoff @cont_resume(%o, %c1) io
  // CHECK: work.join
  %r = work.join %t
  // CHECK: work.wait
  %w = work.wait %o
  // CHECK: work.wake
  work.wake %o, %w
  // CHECK: work.yield
  work.yield
  // CHECK: work.percpu_ref @percpu::@node
  %p = work.percpu_ref @percpu::@node
  // CHECK: work.percpu_ref_of %{{.*}}, @percpu::@node
  %q = work.percpu_ref_of %w, @percpu::@node
  // CHECK: work.percpu_add @percpu::@count, %{{.*}} : i64
  work.percpu_add @percpu::@count, %w : i64
  // CHECK: work.resume
  work.resume %o
  // CHECK: work.is_done
  %d = work.is_done %o
  // CHECK: work.destroy
  work.destroy %o
  return %r : i64
}
func.func private @child(!llvm.ptr) -> i64
func.func private @cont(!llvm.ptr) attributes {work.continuation}
func.func private @cont_resume(!llvm.ptr, i64) attributes {work.continuation, work.resume_points = 1 : i64}

// CHECK-LABEL: func.func @groups
func.func @groups(%o: !llvm.ptr, %n: i64, %g8: i64) {
  // CHECK: %[[G:.*]] = work.group_new
  %g = work.group_new
  // CHECK: work.group_spawn %[[G]], @child(%{{.*}}) io
  work.group_spawn %g, @child(%o) io
  // CHECK: work.group_wait %[[G]]
  work.group_wait %g
  // CHECK: work.parallel_for %{{.*}} to %{{.*}} grain %{{.*}} {
  // CHECK: ^bb0(%{{.*}}: i64):
  // CHECK: work.parallel_yield
  work.parallel_for %n to %n grain %g8 {
  ^bb0(%i: i64):
    llvm.store %i, %o : i64, !llvm.ptr
    work.parallel_yield
  }
  // CHECK: work.parallel_for %{{.*}} to %{{.*}} class interactive {
  work.parallel_for %n to %n class interactive {
  ^bb0(%i: i64):
    work.parallel_yield
  }
  // CHECK: work.parallel_for %{{.*}} to %{{.*}} grain %{{.*}} class io blocking {
  work.parallel_for %n to %n grain %g8 class io blocking {
  ^bb0(%i: i64):
    work.parallel_yield
  }
  return
}
