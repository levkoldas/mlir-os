// A malformed input of r0-gen ucd (DUPC); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.dupc && cp -r %S/Inputs/ucd %t.dupc && echo "1E9B;X;Ll;0;L;0041 0300;;;;N;;;;;" >> %t.dupc/UnicodeData.txt
// RUN: not r0-gen ucd %t.dupc %S/Inputs/ucd-layout.mlir -o %t.bad 2>&1 | FileCheck %s --check-prefix=DUPC
// DUPC: UnicodeData.txt: two primary composites of U+0041 U+0300
