// A malformed input of r0-gen ucdtest (MARK); one file per case so lit runs the cases concurrently.
// RUN: rm -rf %t.lb && cp -r %S/Inputs/ucd %t.lb && echo "× 0041 ×" >> %t.lb/LineBreakTest.txt && echo "0041 ×" >> %t.lb/WordBreakTest.txt
// RUN: not r0-gen ucdtest %t.lb -o %t.bad 2>&1 | FileCheck %s --check-prefix=MARK
// MARK: WordBreakTest.txt:3: expected ÷ or ×, got '0041'
