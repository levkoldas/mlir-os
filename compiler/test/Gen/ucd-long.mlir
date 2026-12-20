// A malformed input of r0-gen ucd (LONG); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.long && cp -r %S/Inputs/ucd %t.long && echo "1E9B;X;Ll;0;L;017F 0307 0301;;;;N;;;;;" >> %t.long/UnicodeData.txt
// RUN: not r0-gen ucd %t.long %S/Inputs/ucd-layout.mlir -o %t.bad 2>&1 | FileCheck %s --check-prefix=LONG
// LONG: UnicodeData.txt:13: a canonical mapping has one or two code points
