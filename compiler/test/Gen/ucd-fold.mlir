// A malformed input of r0-gen ucd (FOLD); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.fold && cp -r %S/Inputs/ucd %t.fold && echo "0041; S; 0062; # second simple folding" >> %t.fold/CaseFolding.txt
// RUN: not r0-gen ucd %t.fold %S/Inputs/ucd-layout.mlir -o %t.bad 2>&1 | FileCheck %s --check-prefix=FOLD
// FOLD: CaseFolding.txt:9: two simple case foldings
