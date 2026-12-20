// A malformed input of r0-gen ucd (VERSION); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.version && cp -r %S/Inputs/ucd %t.version && echo "# Scripts-17.0.0.txt" > %t.version/Scripts.txt
// RUN: not r0-gen ucd %t.version %S/Inputs/ucd-layout.mlir -o %t.bad 2>&1 | FileCheck %s --check-prefix=VERSION
// VERSION: Scripts.txt:1: Unicode version 17.0.0, expected 18.0.0
