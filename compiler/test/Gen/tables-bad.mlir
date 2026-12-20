// RUN: not r0-gen tables %s -o %t.bad 2>&1 | FileCheck --check-prefix=BAD %s
// A file that is not a TrueType font (its own file, so lit runs it beside
// the slow positive tables test).
// BAD: r0-gen tables: {{.*}}tables-bad.mlir: not a TrueType font
