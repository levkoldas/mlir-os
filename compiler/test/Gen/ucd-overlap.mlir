// A malformed input of r0-gen ucd (OVERLAP); one file per case so lit runs the cases concurrently.
// RUN: sed 's/UCD_BC_SHIFT = 3/UCD_BC_SHIFT = 2/' %S/Inputs/ucd-layout.mlir > %t.overlap.mlir
// RUN: not r0-gen ucd %S/Inputs/ucd %t.overlap.mlir -o %t.bad 2>&1 | FileCheck %s --check-prefix=OVERLAP
// OVERLAP: field BC overlaps another
