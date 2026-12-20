// A malformed input of r0-gen ucd (FIELDS); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.fields && cp -r %S/Inputs/ucd %t.fields && echo "0042 ; InCB" >> %t.fields/DerivedCoreProperties.txt
// RUN: not r0-gen ucd %t.fields %S/Inputs/ucd-layout.mlir -o %t.bad 2>&1 | FileCheck %s --check-prefix=FIELDS
// FIELDS: DerivedCoreProperties.txt:6: expected 2 field(s) after the code point range
