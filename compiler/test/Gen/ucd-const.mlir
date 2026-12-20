// A malformed input of r0-gen ucd (CONST); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.const && cp -r %S/Inputs/ucd %t.const && echo "0042 ; EN" >> %t.const/DerivedBidiClass.txt
// RUN: not r0-gen ucd %t.const %S/Inputs/ucd-layout.mlir -o %t.bad 2>&1 | FileCheck %s --check-prefix=CONST
// CONST: missing layout.const @UCD_BC_EN
// CONST: DerivedBidiClass.txt:5: no layout constant for BC value 'EN'
