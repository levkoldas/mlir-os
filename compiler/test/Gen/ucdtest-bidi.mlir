// A malformed input of r0-gen ucdtest (BIDI); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.bidi && cp -r %S/Inputs/ucd %t.bidi && echo "0061;0;0;0 0;0" >> %t.bidi/BidiCharacterTest.txt
// RUN: not r0-gen ucdtest %t.bidi -o %t.bad 2>&1 | FileCheck %s --check-prefix=BIDI
// BIDI: BidiCharacterTest.txt:4: one level per code point expected
