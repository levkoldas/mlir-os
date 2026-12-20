// A malformed input of r0-gen ucdtest (ORD); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.ord && cp -r %S/Inputs/ucd %t.ord && echo "0061 202A;0;0;0 x;1" >> %t.ord/BidiCharacterTest.txt
// RUN: not r0-gen ucdtest %t.ord -o %t.bad 2>&1 | FileCheck %s --check-prefix=ORD
// ORD: BidiCharacterTest.txt:4: bad order index '1'
