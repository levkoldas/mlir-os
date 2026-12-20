// A malformed input of r0-gen ucd (MISSING); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.missing && cp -r %S/Inputs/ucd %t.missing && rm %t.missing/UnicodeData.txt
// RUN: not r0-gen ucd %t.missing %S/Inputs/ucd-layout.mlir -o %t.bad 2>&1 | FileCheck %s --check-prefix=MISSING
// MISSING: r0-gen ucd: cannot read {{.*}}UnicodeData.txt
