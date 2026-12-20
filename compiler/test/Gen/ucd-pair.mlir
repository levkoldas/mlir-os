// A malformed input of r0-gen ucd (PAIR); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.pair && cp -r %S/Inputs/ucd %t.pair && echo "005B; 005D; o" >> %t.pair/BidiBrackets.txt
// RUN: not r0-gen ucd %t.pair %S/Inputs/ucd-layout.mlir -o %t.bad 2>&1 | FileCheck %s --check-prefix=PAIR
// PAIR: U+005B has no reciprocal paired bracket of the other type
