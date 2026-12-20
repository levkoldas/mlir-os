// A malformed input of r0-gen ucdtest (P1); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.p1 && cp -r %S/Inputs/ucd %t.p1 && echo "0041 0300;00C0;0041 0300;00C0;0041 0300;" >> %t.p1/NormalizationTest.txt
// RUN: not r0-gen ucdtest %t.p1 -o %t.bad 2>&1 | FileCheck %s --check-prefix=P1
// P1: NormalizationTest.txt:8: a Part 1 source is one code point
