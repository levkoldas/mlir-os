// A malformed input of r0-gen ucdtest (NF); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.nf && cp -r %S/Inputs/ucd %t.nf && echo "0041;0041;0041" >> %t.nf/NormalizationTest.txt
// RUN: not r0-gen ucdtest %t.nf -o %t.bad 2>&1 | FileCheck %s --check-prefix=NF
// NF: NormalizationTest.txt:8: expected 5 columns
