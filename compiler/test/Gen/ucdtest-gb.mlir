// A malformed input of r0-gen ucdtest (GB); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.gb && cp -r %S/Inputs/ucd %t.gb && echo "÷ 0041 0042 ÷" >> %t.gb/GraphemeBreakTest.txt
// RUN: not r0-gen ucdtest %t.gb -o %t.bad 2>&1 | FileCheck %s --check-prefix=GB
// GB: GraphemeBreakTest.txt:4: expected ÷ or ×, got '0042'
