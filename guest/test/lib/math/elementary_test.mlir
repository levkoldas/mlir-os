// f64 elementary functions of the math dialect, lowered libm-free by the
// compiler pass ring0-lower-math (compiler/lib/Conversion/LowerMath.cpp).
// Each table holds (x, f(x)) bit patterns; expected values come from glibc
// 2.44 libm, whose exp, exp2, log, log2, sin, cos, tanh and sqrt are within
// 1 ulp (sqrt correctly rounded).  The lowering must agree within 1 ulp
// (tan, expanded to sin/cos, within 2; sqrt exactly), with the same sign;
// NaN must give NaN.  The inputs
// include subnormals, overflow and underflow thresholds, +-0, +-inf, NaN and
// huge sin/cos arguments (6381956970095103 * 2^797 is the double closest to
// a multiple of pi/2, needing the full Payne-Hanek reduction).
module {
  // exp: -745.0, -700.5, -20.25, -1.0, -1e-10, 0.5, 1.0, 2.302585092994046, 10.0, 88.7, 300.3, 709.7, 0.0, -0.0, inf, -inf, nan, 710.0, -746.0
  llvm.mlir.global internal constant @el_exp_cases(dense<[-4573607731734249472, 1, -4573999157873737728, 55449777393420802, -4596978950894256128, 4475333236920666683, -4616189618054758400, 4600298746774613816, -4766078479767192133, 4607182418799116688, 4602678819172646912, 4610103999673009820, 4607182418800017408, 4613303445314885481, 4612367379483415830, 4621819117588971521, 4621819117588971520, 4671783802770883936, 4635942124545428685, 5183439786081234524, 4643990549660749005, 6558061047419211583, 4649453803036842394, 9218153404534156820, 0, 4607182418800017408, -9223372036854775808, 4607182418800017408, 9218868437227405312, 9218868437227405312, -4503599627370496, 0, 9221120237041090560, 9221120237041090560, 4649456441864749056, 9218868437227405312, -4573598935641227264, 0]> : tensor<38xi64>) : !llvm.array<38 x i64>
  // exp2: -1074.0, -1022.5, -10.3, -1.0, 0.0, 0.5, 1.0, 3.0, 10.0, 52.7, 1023.5, 1024.0, -1076.0, inf, -inf, nan
  llvm.mlir.global internal constant @el_exp2_cases(dense<[-4570933719455498240, 1, -4571166815920586752, 3184525836262886, -4601384034279777894, 4560455342450692922, -4616189618054758400, 4602678819172646912, 0, 4607182418800017408, 4602678819172646912, 4609047870845172685, 4607182418800017408, 4611686018427387904, 4613937818241073152, 4620693217682128896, 4621819117588971520, 4652218415073722368, 4632613682945825178, 4844182118975034188, 4652214017027211264, 9216230289645190093, 4652218415073722368, 9218868437227405312, -4570924923362476032, 0, 9218868437227405312, 9218868437227405312, -4503599627370496, 0, 9221120237041090560, 9221120237041090560]> : tensor<32xi64>) : !llvm.array<32 x i64>
  // log: 5e-324, 1e-310, 1e-300, 0.1, 0.5, 0.999999, 1.0000001, 1.0, 2.0, 2.718281828459045, 10.0, 10000000000.0, 1.7e+308, 0.0, -0.0, -1.0, inf, -inf, nan
  llvm.mlir.global internal constant @el_log_cases(dense<[1, -4573612656913714749, 20240225330731, -4573882157708241656, 118622047889322841, -4574084695234936907, 4591870180066957722, -4611004657371359979, 4602678819172646912, -4618953502541334033, 4607182409792818153, -4706042841385348560, 4607182419250377371, 4502148214114968722, 4607182418800017408, 0, 4611686018427387904, 4604418534313441775, 4613303445314885481, 4607182418800017408, 4621819117588971520, 4612367379483415830, 4756540486875873280, 4627174418536376923, 9218378953502702454, 4649454039096651656, 0, -4503599627370496, -9223372036854775808, -4503599627370496, -4616189618054758400, -2251799813685248, 9218868437227405312, 9218868437227405312, -4503599627370496, -2251799813685248, 9221120237041090560, 9221120237041090560]> : tensor<38xi64>) : !llvm.array<38 x i64>
  // log2: 5e-324, 1e-300, 0.1, 0.5, 0.75, 1.0, 1.5, 2.0, 8.0, 1000.0, 1.0715086071862673e+301, 1.7e+308, 0.0, -2.0, inf, nan
  llvm.mlir.global internal constant @el_log2_cases(dense<[1, -4570933719455498240, 118622047889322841, -4571394824475079799, 4591870180066957722, -4608709300989615247, 4602678819172646912, -4616189618054758400, 4604930618986332160, -4622223766028481954, 4607182418800017408, 0, 4609434218613702656, 4603444093345823441, 4611686018427387904, 4607182418800017408, 4620693217682128896, 4613937818241073152, 4652007308841189376, 4621799855853615765, 9110782046170513408, 4652007308841189376, 9218378953502702454, 4652217706002822474, 0, -4503599627370496, -4611686018427387904, -2251799813685248, 9218868437227405312, 9218868437227405312, 9221120237041090560, 9221120237041090560]> : tensor<32xi64>) : !llvm.array<32 x i64>
  // sin: 1e-300, 1e-08, 0.5, 0.7853981633974483, 1.0, 2.0, 3.141592653589793, 10.0, 100.0, 1000000.0, 1e+22, 5.319372648326541e+255, 1.7e+308, -5.5, 0.0, -0.0, inf, -inf, nan
  llvm.mlir.global internal constant @el_sin_cases(dense<[118622047889322841, 118622047889322841, 4487126258331716666, 4487126258331716666, 4602678819172646912, 4602308182625945072, 4605249457297304856, 4604544271217802188, 4607182418800017408, 4605754516372524270, 4611686018427387904, 4606365442650518598, 4614256656552045848, 4368955796522032135, 4621819117588971520, -4620296710764933294, 4636737291354636288, -4620635881084269128, 4696837146684686336, -4623395494513026969, 4936209963552724370, -4617520874450586729, 8432616859780293119, 4607182418800017408, 9218378953502702454, -4619835227145539467, -4605493568939753472, 4604530161839943767, 0, 0, -9223372036854775808, -9223372036854775808, 9218868437227405312, -2251799813685248, -4503599627370496, -2251799813685248, 9221120237041090560, 9221120237041090560]> : tensor<38xi64>) : !llvm.array<38 x i64>
  // cos: 1e-300, 1e-08, 0.5, 0.7853981633974483, 1.0, 2.0, 3.141592653589793, 10.0, 100.0, 1000000.0, 1e+22, 5.319372648326541e+255, 1.7e+308, -5.5, 0.0, -0.0, inf, -inf, nan
  llvm.mlir.global internal constant @el_cos_cases(dense<[118622047889322841, 4607182418800017408, 4487126258331716666, 4607182418800017408, 4602678819172646912, 4606079780542709072, 4605249457297304856, 4604544271217802189, 4607182418800017408, 4603041830072026764, 4611686018427387904, -4622203781984849403, 4614256656552045848, -4616189618054758400, 4621819117588971520, -4617639132858127585, 4636737291354636288, 4605942297449095135, 4696837146684686336, 4606612732610269996, 4936209963552724370, 4602887919370356980, 8432616859780293119, -4890545363570941393, 9218378953502702454, 4605412828910829027, -4605493568939753472, 4604558349408130120, 0, 4607182418800017408, -9223372036854775808, 4607182418800017408, 9218868437227405312, -2251799813685248, -4503599627370496, -2251799813685248, 9221120237041090560, 9221120237041090560]> : tensor<38xi64>) : !llvm.array<38 x i64>
  // tanh: 1e-300, 1e-08, 0.1, 0.5, 0.6249, 0.625, 1.0, 5.0, 19.0, 25.0, -3.0, 0.0, -0.0, inf, -inf, nan
  llvm.mlir.global internal constant @el_tanh_cases(dense<[118622047889322841, 118622047889322841, 4487126258331716666, 4487126258331716666, 4591870180066957722, 4591846256558424378, 4602678819172646912, 4601996382546856691, 4603803818359564062, 4603169986040789099, 4603804719079489536, 4603170609751101333, 4607182418800017408, 4605035049859216276, 4617315517961601024, 4607181600984719121, 4626041242239631360, 4607182418800017407, 4627730092099895296, 4607182418800017408, -4609434218613702656, -4616234160873665792, 0, 0, -9223372036854775808, -9223372036854775808, 9218868437227405312, 4607182418800017408, -4503599627370496, -4616189618054758400, 9221120237041090560, 9221120237041090560]> : tensor<32xi64>) : !llvm.array<32 x i64>
  // tan: 1e-08, 0.5, 1.0, 1.5, 2.0, 100.0, 1e+22, -0.7
  llvm.mlir.global internal constant @el_tan_cases(dense<[4487126258331716666, 4487126258331716666, 4602678819172646912, 4603095874924660554, 4607182418800017408, 4609692760021066662, 4609434218613702656, 4624128011757193079, 4611686018427387904, -4611269345697771272, 4636737291354636288, -4619907664570524360, 4936209963552724370, -4613357852672216489, -4618891777831180698, -4617610158036715346]> : tensor<16xi64>) : !llvm.array<16 x i64>
  // sqrt: 5e-324, 0.25, 2.0, 1e+300, 0.0, -0.0, inf, -1.0, nan
  llvm.mlir.global internal constant @el_sqrt_cases(dense<[1, 2188749418902061056, 4598175219545276416, 4602678819172646912, 4611686018427387904, 4609047870845172685, 9094988921128908188, 6850974717710472879, 0, 0, -9223372036854775808, -9223372036854775808, 9218868437227405312, 9218868437227405312, -4616189618054758400, -2251799813685248, 9221120237041090560, 9221120237041090560]> : tensor<18xi64>) : !llvm.array<18 x i64>

  func.func private @el_exp(%x: f64) -> f64 {
    %r = math.exp %x : f64
    return %r : f64
  }
  func.func private @el_exp2(%x: f64) -> f64 {
    %r = math.exp2 %x : f64
    return %r : f64
  }
  func.func private @el_log(%x: f64) -> f64 {
    %r = math.log %x : f64
    return %r : f64
  }
  func.func private @el_log2(%x: f64) -> f64 {
    %r = math.log2 %x : f64
    return %r : f64
  }
  func.func private @el_sin(%x: f64) -> f64 {
    %r = math.sin %x : f64
    return %r : f64
  }
  func.func private @el_cos(%x: f64) -> f64 {
    %r = math.cos %x : f64
    return %r : f64
  }
  func.func private @el_tanh(%x: f64) -> f64 {
    %r = math.tanh %x : f64
    return %r : f64
  }
  func.func private @el_tan(%x: f64) -> f64 {
    %r = math.tan %x : f64
    return %r : f64
  }
  func.func private @el_sqrt(%x: f64) -> f64 {
    %r = math.sqrt %x : f64
    return %r : f64
  }

  // got is within tol ulp of want with the same sign, or both are NaN.
  func.func private @el_close(%got: f64, %want: f64, %tol: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %g = arith.bitcast %got : f64 to i64
    %w = arith.bitcast %want : f64 to i64
    %gn = arith.cmpf uno, %got, %got : f64
    %wn = arith.cmpf uno, %want, %want : f64
    %nans = arith.andi %gn, %wn : i1
    %sx = arith.xori %g, %w : i64
    %same = arith.cmpi sge, %sx, %c0 : i64
    %d = arith.subi %g, %w : i64
    %nd = arith.subi %c0, %d : i64
    %neg = arith.cmpi slt, %d, %c0 : i64
    %ad = arith.select %neg, %nd, %d : i64
    %near = arith.cmpi ule, %ad, %tol : i64
    %numeric = arith.andi %same, %near : i1
    %anynan = arith.ori %gn, %wn : i1
    %t = arith.constant true
    %nonan = arith.xori %anynan, %t : i1
    %finite_ok = arith.andi %numeric, %nonan : i1
    %ok = arith.ori %nans, %finite_ok : i1
    return %ok : i1
  }

  // Applies fn to every x of a table of count (x, f(x)) pairs; 0 when all
  // agree, else 1 + index of the first failing pair.
  func.func private @el_run(%table: !llvm.ptr, %count: i64, %fn: !llvm.ptr, %tol: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %r = scf.for %i = %c0 to %count step %c1 iter_args(%first = %c0) -> (i64) : i64 {
      %k = arith.muli %i, %c2 : i64
      %px = llvm.getelementptr %table[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %py = llvm.getelementptr %px[1] : (!llvm.ptr) -> !llvm.ptr, f64
      %x = llvm.load %px : !llvm.ptr -> f64
      %want = llvm.load %py : !llvm.ptr -> f64
      %got = llvm.call %fn(%x) : !llvm.ptr, (f64) -> f64
      %ok = func.call @el_close(%got, %want, %tol) : (f64, f64, i64) -> i1
      %none = arith.cmpi eq, %first, %c0 : i64
      %t = arith.constant true
      %fail = arith.xori %ok, %t : i1
      %record = arith.andi %fail, %none : i1
      %idx = arith.addi %i, %c1 : i64
      %next = arith.select %record, %idx, %first : i64
      scf.yield %next : i64
    }
    return %r : i64
  }

  func.func @test_elementary_exp() -> i64 attributes {test.pure} {
    %t = llvm.mlir.addressof @el_exp_cases : !llvm.ptr
    %n = arith.constant 19 : i64
    %tol = arith.constant 1 : i64
    %fp = work.fn_addr @el_exp
    %r = func.call @el_run(%t, %n, %fp, %tol) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_elementary_exp2() -> i64 attributes {test.pure} {
    %t = llvm.mlir.addressof @el_exp2_cases : !llvm.ptr
    %n = arith.constant 16 : i64
    %tol = arith.constant 1 : i64
    %fp = work.fn_addr @el_exp2
    %r = func.call @el_run(%t, %n, %fp, %tol) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_elementary_log() -> i64 attributes {test.pure} {
    %t = llvm.mlir.addressof @el_log_cases : !llvm.ptr
    %n = arith.constant 19 : i64
    %tol = arith.constant 1 : i64
    %fp = work.fn_addr @el_log
    %r = func.call @el_run(%t, %n, %fp, %tol) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_elementary_log2() -> i64 attributes {test.pure} {
    %t = llvm.mlir.addressof @el_log2_cases : !llvm.ptr
    %n = arith.constant 16 : i64
    %tol = arith.constant 1 : i64
    %fp = work.fn_addr @el_log2
    %r = func.call @el_run(%t, %n, %fp, %tol) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_elementary_sin() -> i64 attributes {test.pure} {
    %t = llvm.mlir.addressof @el_sin_cases : !llvm.ptr
    %n = arith.constant 19 : i64
    %tol = arith.constant 1 : i64
    %fp = work.fn_addr @el_sin
    %r = func.call @el_run(%t, %n, %fp, %tol) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_elementary_cos() -> i64 attributes {test.pure} {
    %t = llvm.mlir.addressof @el_cos_cases : !llvm.ptr
    %n = arith.constant 19 : i64
    %tol = arith.constant 1 : i64
    %fp = work.fn_addr @el_cos
    %r = func.call @el_run(%t, %n, %fp, %tol) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_elementary_tanh() -> i64 attributes {test.pure} {
    %t = llvm.mlir.addressof @el_tanh_cases : !llvm.ptr
    %n = arith.constant 16 : i64
    %tol = arith.constant 1 : i64
    %fp = work.fn_addr @el_tanh
    %r = func.call @el_run(%t, %n, %fp, %tol) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_elementary_tan() -> i64 attributes {test.pure} {
    %t = llvm.mlir.addressof @el_tan_cases : !llvm.ptr
    %n = arith.constant 8 : i64
    %tol = arith.constant 2 : i64
    %fp = work.fn_addr @el_tan
    %r = func.call @el_run(%t, %n, %fp, %tol) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_elementary_sqrt() -> i64 attributes {test.pure} {
    %t = llvm.mlir.addressof @el_sqrt_cases : !llvm.ptr
    %n = arith.constant 9 : i64
    %tol = arith.constant 0 : i64
    %fp = work.fn_addr @el_sqrt
    %r = func.call @el_run(%t, %n, %fp, %tol) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
}
