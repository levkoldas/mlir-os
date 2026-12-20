// A malformed input of r0-gen ucd (VALUE); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.value && cp -r %S/Inputs/ucd %t.value && echo "0042 ; Foo" >> %t.value/LineBreak.txt
// RUN: not r0-gen ucd %t.value %S/Inputs/ucd-layout.mlir -o %t.bad 2>&1 | FileCheck %s --check-prefix=VALUE
// VALUE: LineBreak.txt:6: unknown lb value 'Foo'
