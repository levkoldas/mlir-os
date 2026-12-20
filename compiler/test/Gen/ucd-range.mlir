// A malformed input of r0-gen ucd (RANGE); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.range && cp -r %S/Inputs/ucd %t.range && echo "ZZZZ ; L" >> %t.range/DerivedBidiClass.txt
// RUN: not r0-gen ucd %t.range %S/Inputs/ucd-layout.mlir -o %t.bad 2>&1 | FileCheck %s --check-prefix=RANGE
// RANGE: DerivedBidiClass.txt:5: bad code point range 'ZZZZ'
