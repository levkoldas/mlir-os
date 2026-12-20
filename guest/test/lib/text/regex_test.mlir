// regex tests (lib/text/regex.mlir).
//   conformance  405 (pattern, text, expected) cases: RE2 syntax and match
//                semantics hand-picked from RE2's documented syntax
//                (anchors, classes and their quirks: []a], [a-], \s
//                without \v, . without \n, a{ and a{,3} literal,
//                counts up to 1000, lazy forms, empty alternatives and
//                loops, UTF-8 as bytes) and its error cases (a**, *a, (a,
//                a), [b-a], a{2,1}, a{1001}, \q, groups deeper than 64,
//                programs above 16384 instructions -> -E2BIG), plus 300
//                random patterns over . [] [^] \d \w * + ? {m,n} | ( ) ^ $
//                whose PartialMatch answers come from Python's re (same
//                semantics for this subset).  Fails with 1 + case.
//   pathological (a?){n}a{n} against a^n for n = 30 and 100 (Cox's
//                exponential-backtracking example) and (x+x+)+y against
//                x^5000: answered within 1 s each (linear time; a
//                backtracker needs ~2^n steps).
//   fallback     [01]*1[01]{12}2 over 20000 random 0/1 bytes needs about
//                2^13 DFA states, more than the cache holds: the search
//                must report a cache flush (@regex::@flushes) and still
//                answer correctly through the Pike VM (0 without, 1 with
//                a final "2").
//   speed        prints "regex: <pattern> <MB/s>" over 1 MiB of text for
//                a few patterns (cached DFA throughput).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)
  llvm.func @putu64(i64)
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @re_compile(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @re_match(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @re_free(!llvm.ptr)
  llvm.mlir.global internal constant @re_pat("aaaabcabca*a+a+a?bab*cab*cab+c^abc^abcabc$abc$^$^$^$x*$^a*$^a*$a|ba|b(a|b)*c(?:a|b)+$^(?:a|b)+$..a.ca.c[abc][^abc][^abc][a-c]+[a-c]+$[]a][a-][\5C]][\5Cd-]\5Cd\5Cd\5CD\5Cw+\5CW\5Cs\5Cs\5CS[\5Cs][^\5Cd\5Cs]a{2}a{2}^a{2}$^a{2,}$^a{2,3}$^a{0,1}$^(ab){2}$a{,3}a{{a{x}x{1000}^x{1000}$a*?ba+?a??(a*)*(a*)+b(a|)*b()(|)a||a\5C.\5C.\5C*\5Cx41\5Cx4\5Ct\5Cncaf\C3\A9^.$^..$[\C3][\A9](?:x|y)za***aa|*(aa)[a[b-a]a{2,1}a{1001}\5Cq(?x)a+*x{2}{3}\5Ca{1,2}{3}((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((x))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))(?:(?:x{30}){30}){30}(?:(?:[a-c])*[ab]b)+(a|b)[0-9a]a[0-9a][ab](x|\5CW)\5C.a(\5CW|1)a\5CD[0-9a]x(?:^[^\5Cd])*?(?:(?:\5Cd0){0}){1,}?\5CD(?:(?:[a-c])?){1}?(?:(\5CD|\5Cd)\5CD[^a])+(?:(?:1)+){0,2}(?:^c)?([0-9a]|[a-c])^[a-c]$(?:(a|\5CD)x\5Cd(?:\5Cw)?){0,}x(?:[^a]$){0,}?\5C.1b1(\5Cw|([0-9a](?:ab|c)|(?:.)?)$)[0-9a](?:((?:[^\5Cd])*?|(?:\5Cw)??)(?:[ab][^\5Cd]){2}?){1,4}^(?:(?:\5CW\5Cd)??)+?x\5Cw[^a](?:\5C.){3,}?[ab](?:(\5CD|(?:.\5CD){3}?))+c(?:(?:(a|b))+){2,}(?:(?:[a-c])?){0,}?$[^a]^\5Cd(?:(?:(?:ab|c)0[ab])?){3,3}(?:\5Cw){3,}?$(?:(?:c\5CW(a|b)c){3}?)?[a-c]\5CD.\5Cw\5CWc(?:\5CW){0,3}?b[a-c]\5CW(?:(^\5Cd|b)){2,}?[0-9a]^(?:1)+(?:ab|c)$(\5CD|[a-c])0(?:a$(?:\5Cd)?\5C.){0}[^\5Cd](?:ab|c)\5CD\5C.\5CDb(?:ab|c)c(?:a$b)?(?:\5Cd[^a]ca([0-9a]|[0-9a]))*\5CW[a-c]\5CD(?:(?:(?:[a-c]){3}){2}){3}((?:((?:[^\5Cd]){1,}|[^\5Cd])){0,1}|[ab])\5Cwx\5C.[0-9a]^(?:(?:[0-9a]c)+){2,}(?:[0-9a]){3}?(?:(?:1){1,3}?){2,4}c[ab]\5CWc$.(?:(?:(?:(?:[a-c])*?){1}?){2,}?){0}(?:ab|c)xcb1(?:([0-9a]|1)){1}?((?:ab|c)|b[a-c])\5Cd\5Cd$^0\5C.(a|b)$b.$((?:\5CW)??|1)$(?:(?:x){1,4}?(a|b)){1}\5Cw(ac|\5C.$)(?:\5Cd\5CD){2}?(?:(a|b)(a|b)x){3,}?$\5C.(c|\5CD)[ab]^(a|b)(?:[^\5Cd]){3}[^\5Cd]c(?:^\5Cdb)+$(?:0(?:ab|c)(a|b)$){1,}?[ab](?:.\5CD){2,}?\5CD$(?:[a-c]$){2,}(a|b)^\5CD(?:\5CW){1}?[^a]ac(((\5CD|.)|c)|[0-9a].(?:ab|c)[^a])(?:(?:c\5Cw)+)*c(x|(?:[ab][a-c](?:1)?){3,}?)(?:ab|c)[^\5Cd]x[a-c][^a]a\5C.\5Cw\5CW^(?:[^a])+?(?:.)??0c(?:(1|[^\5Cd])){1,}\5Cw(?:(?:[^\5Cd])+){0,0}$[0-9a](?:a(?:\5CW)*?)+?(?:\5CD$)*^\5Cw\5CD(c|[0-9a])(?:(?:[a-c]){2,4})?([ab]|\5C.)[^a]0[^a]b0(?:[ab]){0,}(?:[a-c]$)?(?:[^a]){1,}?[0-9a](?:[a-c])+([^\5Cd](a|b)|(?:ab|c)(a|b))(c|(?:[a-c])?)(?:1\5Cd){1,}?(?:(?:x(?:0)*){0,3})?(\5CW|(?:ab|c)$$)\5C.(?:c)*b\5CD(?:ab|c)\5CD$.(^[ab]|(?:0x)?)(.\5Cw|(?:\5CD){0,})1[^\5Cd](1|0)\5C.\5CD([0-9a]|(?:[ab]b)+((a|b)|\5C.)^1)(\5CD|(?:(?:\5CW$){2,})+)(\5C.|\5CW\5C.)(?:\5Cd)*(?:a[^a]){0}?(a|b)(?:((\5CW|\5Cd)(?:b)*?|(^c|a\5Cw)))+?((?:[^\5Cd]){2}?|(?:([a-c]|(?:[a-c]){3,}))*)[a-c](([ab]\5CD|(a|[a-c]))|\5CW.(a|b)$)(?:0)*([ab](?:ab|c)$\5C.|a)^\5Cd.0x$(?:^(?:b){3,}?){3,}?(?:\5Cdxx){2}?a^(?:[0-9a]\5Cw)??^a(a|b)xa^\5C.^a$((?:\5CW[ab]\5C.){3}?|(?:[^\5Cd])*?)(?:(?:a){1,2})*?(cx\5C.a|\5Cd)0(?:(?:ab|c))*(a|b)$(?:[a-c]){1}1\5C.(?:(?:[a-c])+)?(\5CD|c$(\5Cw|\5C.)$)(?:((a|b)|^b))+?(?:([^a]|\5Cd))??cb(a|b)(?:\5CD)??x(?:\5CW)*?$(?:a)*((a|b)|a$)[a-c][0-9a]\5C.(?:\5Cd){0,}?.((a|b)|(?:[^\5Cd]){1}?)((?:0)+|(?:^[ab]){1}?)(?:(?:\5C.){3,}){3,6}[ab][^\5Cd]([ab]\5Cw$|[0-9a])((?:0b)*|(1b|[ab]$))\5CD[ab](?:\5CW(a|0)0)+\5C.[^\5Cd]\5Cw.$(?:0){3,}^[^\5Cd]$[ab]a^0.$$\5C.b^\5Cd(?:(a|b)[a-c]){3}((?:\5Cd)??(?:0)??|0[^a]$)^c([ab]|.)((?:x\5CW)?|(?:(?:(a|b))+)+?)\5Cw\5Cw[a-c].(\5CD|^^[^a])[a-c](?:a(?:\5C.){3,}?)+?a(?:(a|b))*?x[^\5Cd](?:ab|c)[ab].b((a|b)|\5Cw)(?:\5CW){1,}[0-9a][a-c]$(?:\5C.)?(?:\5CD){2,}?[0-9a]\5C.\5C.(?:(?:\5CW\5C.){2}$)?(0|((?:1\5Cd)*|(\5C.|a)\5CD$))(?:(?:[ab])??^[^\5Cd]$)*?^([a-c][^a]|[^a]\5CW)(?:[0-9a]$(?:(a|b)){0,}?)?\5Cw([^\5Cd]|([^\5Cd]|x)x0)(?:1[a-c]\5C.){2,3}?a\5Cd([^\5Cd]|(?:a)?)a..\5C.a(a|b)((?:(^\5CW|(\5CW|\5Cw))){2}|a)[^\5Cd]$$\5C.[^\5Cd](?:ab|c)(?:\5Cd)+^.$(?:[0-9a])+?[0-9a](?:0)??c\5CD(?:(?:[0-9a]){1,}?){1,4}(?:\5C.)?c\5Cw(c[0-9a]|(a|b))[0-9a][^a][^a].[^a](\5CDa\5C..|(?:.){3}(a|b))$[0-9a](?:(?:[a-c]){1,3}?[ab])*?1^(?:x[^\5Cd]){0,2}?(?:[0-9a][ab])+?(?:(?:^.)??b){0,}?1(xb|(?:(?:\5C.){0}?)*?)(a|b)(?:x){3,5}?\5CD(?:[^a][^a]^[^a]$){2,}?((?:[^a])+?(?:(?:(a|b))*?)+|.)(?:c){0,3}\5Cw\5C.x^a(?:\5CD){2,3}([^a]\5C.|b)(?:1)*$(a|\5Cw(?:(?:c)*?){2}?)(?:ab|c)b\5CD^[0-9a]$^(?:[^a]){1}bx((?:(0|a)){0,}?$|[^a][a-c]\5Cdx)(?:(c|\5Cd))+?$(?:\5Cw0c)*?(a|b)[0-9a](?:c)??(?:(?:\5Cd(?:ab|c)){1}?){1}\5C.\5CW(?:(?:[0-9a][0-9a]([0-9a]|\5Cd))+?){0,2}?(?:(?:(?:c)?){3})*?(?:\5C.$){2}(?:(a|b)[^a])*(?:ab|c)(?:(a|b)){2,}(?:0)*(0|(?:ab|c))\5Cd(?:(\5C.|\5CD))*0(?:ab|c)(?:x){3,}?(?:[ab]\5C.c$)??\5Cw(?:\5CW){3,5}?[ab]$x(?:(?:b)+){1,3}(?:\5C.)+?(a|b)$[ab]\5CW(?:(.|1))*?\5Cw[^\5Cd][ab][0-9a](?:\5Cd){3}?([^\5Cd]\5Cw\5CW|c\5Cd[0-9a])(?:(a|b)1(?:\5CD)?){0,}$(b(?:(?:x){0}?){1,}?|[ab]\5CW[ab](?:.b)??)11(?:(b|\5CW))*?(?:^[a-c]\5C.c\5CW$)+?(?:[0-9a])??\5C.[a-c][^\5Cd](?:^(?:.){2,}?(?:(?:[ab]){2,}?){0,2}?)+?\5Cd(?:(?:\5CD(a|b)$)*?)*?\5CWa[^a]((?:[0-9a]){2,}|.^.[a-c](?:ab|c))((?:[a-c]1x){0,3}|c\5Cd[^\5Cd](\5Cw|(a|b))(?:a){2})^(?:\5CD(?:\5Cd){2,2}?)??((?:ab|c)|[^\5Cd](?:\5Cw)?.$(?:[ab])*?)[0-9a](a|b)\5Cw(?:\5CW){3,5}?\5CW\5CD(?:x){1,}.(?:(?:[ab])+){3}?[ab](?:^1){2}\5C.$a[ab]^^\5CD$c((?:ab|c)|(^a|^(?:\5CD){3}))0(?:a){1,2}?(a|b)(?:1)*^(?:[ab]1)?(?:.){2}b0(\5CW|(?:\5CD\5C.)??[^a])(?:1(?:ab|c)(?:a\5CD)+?)*?(?:\5Cw)+?(?:\5CW){1,3}?^(?:.)+c(?:(?:bb){3,}?){3,5}?1\5C.(?:[ab]$){0,2}?.b[0-9a]((?:(a|b)){0,0}|(?:(?:ab|c))+?)a(?:bc){2,}?.x\5Cd(?:((?:(a|b))*?|b0\5CD))?[^a](?:(?:\5C.)*?x1)??[a-c]\5CD[a-c][a-c](^(?:a){2,3}\5CD|1\5CD)\5C.((?:^[ab])+|b)\5Cd(?:(?:\5CD)??)?\5Cw(?:0)*?") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @re_txt("ababcxabcxabxbaabbacabbbcacabcdxabcxabcabcxaxxabcaaaaabbcababcabcaabca\0Axa\0Acabcxbxabcabcdzzbzzzbz]-]-x7x7  _ abca ba\0Bb   \091 2aaaaaaaaaaaaaaababa{,3}a{{a{x}xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxaabababzbba.*Ax\09\0Aun caf\C3\A9\C3\A9\C3\A9\C3\A9yzxa_0 _-._-._1_0ac-.a1xbxbba1  .1a1. c1_ 0a-a01__ax-1.bc.bx10-1.0-.b.1b_ _xb0_ x- 011  a0.-_0bc.c_ab__-a.b- xaca01c.0x00c.._._0 .a0.a.b._ 0-ca_ca-c0a10-a.c.b xx1__0-c01b_bxc- _bbccb__a0 _x.0c_ _c-x-ba1c01 1ba_c._c10c_a.ab1_c-0-cba.a0 1-_bb0xb-1a0xx_ _b1- cb1cb.0_x -.0 bb_ab-.x1bb.1b_-x.0--. 1b0.- 0cb.-.0x0c10bx1.x  .xxa- _b a-x0a- 1xa0100._0a..--b11c0bbb0a_1c1b.x_bbac0 ...c._0.-.cc _ c.0_bb.1c0cc0ca.- _x1- c-1-bxc-0b1 .0_a .  --_-10-__0_.c--bc  .0cc.cb0ca1bxc1-b1 _ -xccbb  b.-c0b0x1bca.aab._..1_-c0.abb1ba.00 x0_1 .b0bcc.a.-b1x0c_xx-..10.ac1_  -0 a--cc01-c .1x_xxb .c_cc1cx-1x_ 00xx x10.a .a0 .1.0x  x.1bxax_.a-a1cc .1ab1x0b0ab_ 0cbxcc.11a.x00.-xb.0cc-x-0.00_b0xb.c-xxx-bx-a1. .1xb1cx-1a-0_a.c  b-ccb_-1x_bb0x_x  c-0aaa_x0xxx0bc1c-xc0xx1cax .b10 x0.--bbx0ab.0-00-xa -0x0x1-xb.00ab1. axb0-x1xca.a0a010bab- -xa1c_ __ax011ax _0-xcc..aa0xcb_-.0 c0cx.b-c-01b . --11b_ -x. 1-.c_.11xa_x--0.00_-_c0xx1 b-cxx c_xx b -ca1x0aac__b0ba_0_0.1baa.a0b_b ac x0c _0.bb .1_bx00 0_0b-x_ax1.c0_ac0 bcabb_01c__1.-x 0xxa001.0-_x1c_1a01.0- a-a0x0b-ccaxc10 _xx-xc1xa 1a-b_1b.x_c.c-bx00ax c _bc1-ab-.-a0x c.a.x. -0b-000x  0c0x--cc 00a ---xb-1_xa   x-bb- 1_0aaxbb0b_11xbx_._bcx-0 x-b.---bbca _c b.bbc.aaaxb-_1.bbc00b--1-a -.a 0c1c._.b.-b x_---_bx0 _.xa1x.0xb._.ac 0.a.b_ccx10bb0_--c-10bx.1c _a---b b 0c0ac1x a0. c 0_--bbx1. . c_1acb cc xcba-11ax0-1 xb-0 b._1 -a0 aac 1-b -0.11.xba1_cbcb  .0_010  bb .x0aa_ca.bc _.xc1-_ 11c .bac1c.ac1 .1-0x00-c01 a.11_1a._bb-b-cxx_c_c-a1- _acc-cx_c --1x1b1. 0-a-01c11- b0 xccb1--1baxa ac_ 1-a1x._cx1-1_-1bba-x.1.0--ab0ba-x b1bxb0xab00cc.1c0x cbaccacx- _ ab._0.__1bc1b0...c_bax xc-_-.abx0.xa..0c-__aa_x _x-0a01--_0axc 1.x __c0cca_--abax  0c0cx0_c_ax0bc.ax0a .1a .x1aab 1.0xb--_01cxx axcb.1xc.c-.cabx.cbb-  -  .caxxb-.-..cc1b0x.x..0b-._0a0-b0_0xc00.__.x ") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @re_case(dense<[1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 3, 1, 3, 5, 1, 3, 3, 0, 2, 0, 1, 2, 0, 0, 2, 4, 1, 3, 1, 1, 4, 2, 1, 4, 5, 1, 4, 2, 0, 4, 4, 1, 4, 4, 0, 4, 4, 1, 4, 4, 0, 2, 0, 1, 2, 1, 0, 1, 1, 1, 1, 1, 1, 3, 3, 1, 4, 3, 1, 4, 3, 0, 3, 1, 1, 3, 1, 0, 7, 5, 1, 9, 4, 1, 10, 4, 0, 1, 1, 0, 1, 1, 1, 3, 3, 0, 3, 3, 1, 5, 3, 1, 6, 3, 0, 6, 4, 1, 6, 4, 1, 7, 4, 0, 4, 1, 1, 4, 1, 1, 4, 1, 1, 5, 1, 1, 2, 2, 1, 2, 1, 0, 2, 1, 0, 3, 4, 1, 2, 3, 0, 2, 3, 1, 2, 3, 0, 2, 3, 0, 4, 1, 1, 7, 3, 0, 4, 1, 0, 4, 2, 1, 6, 3, 0, 7, 4, 1, 8, 4, 0, 8, 0, 1, 9, 4, 1, 5, 5, 1, 2, 2, 1, 1, 1, 1, 4, 4, 1, 7, 999, 0, 9, 1000, 1, 4, 3, 1, 3, 1, 1, 3, 0, 1, 5, 0, 1, 6, 1, 1, 6, 2, 1, 2, 0, 1, 3, 1, 1, 2, 1, 1, 2, 1, 1, 2, 1, 0, 2, 1, 1, 2, 1, 1, 4, 1, 1, 3, 1, -22, 2, 1, 1, 2, 1, 1, 5, 8, 1, 3, 2, 0, 4, 2, 1, 6, 2, 1, 8, 2, 1, 3, 0, -22, 2, 0, -22, 3, 0, -22, 2, 0, -22, 2, 0, -22, 2, 0, -22, 5, 0, -22, 6, 0, -22, 7, 0, -22, 2, 0, -22, 4, 0, -22, 3, 0, -22, 7, 0, -22, 1, 0, -22, 9, 0, -22, 133, 1, -22, 21, 0, -7, 32, 6, 0, 6, 11, 1, 20, 11, 0, 2, 1, 1, 7, 8, 0, 12, 7, 1, 21, 7, 1, 18, 4, 1, 33, 4, 1, 28, 1, 0, 24, 6, 1, 20, 12, 0, 29, 0, 1, 6, 6, 1, 48, 9, 0, 17, 0, 1, 3, 8, 0, 4, 9, 1, 11, 2, 0, 4, 8, 0, 21, 2, 1, 1, 3, 0, 38, 1, 0, 7, 0, 0, 27, 8, 1, 12, 9, 1, 22, 8, 1, 5, 4, 1, 2, 11, 1, 19, 8, 0, 5, 0, 0, 18, 12, 0, 6, 0, 0, 27, 11, 0, 18, 10, 1, 5, 6, 1, 32, 11, 0, 28, 1, 1, 2, 9, 1, 5, 3, 1, 28, 10, 0, 37, 2, 1, 2, 12, 1, 1, 0, 0, 2, 2, 0, 6, 8, 1, 21, 2, 0, 41, 3, 0, 2, 10, 0, 1, 7, 1, 35, 2, 1, 47, 1, 0, 9, 1, 0, 9, 10, 0, 13, 1, 1, 23, 4, 0, 22, 0, 0, 21, 11, 0, 2, 7, 0, 10, 6, 1, 6, 11, 0, 12, 2, 0, 5, 1, 1, 1, 4, 0, 10, 0, 0, 24, 8, 0, 4, 5, 1, 15, 8, 1, 14, 10, 0, 5, 9, 1, 3, 4, 0, 10, 9, 1, 4, 3, 1, 1, 8, 0, 1, 3, 0, 45, 7, 1, 1, 10, 0, 28, 7, 0, 13, 10, 1, 1, 12, 1, 5, 1, 0, 7, 2, 0, 2, 1, 1, 13, 11, 0, 9, 1, 0, 17, 2, 1, 2, 11, 1, 20, 12, 1, 6, 5, 1, 15, 11, 0, 23, 12, 0, 19, 12, 1, 9, 1, 0, 4, 1, 1, 1, 6, 1, 4, 9, 1, 25, 1, 0, 13, 12, 1, 6, 7, 1, 10, 8, 1, 52, 5, 0, 21, 8, 1, 26, 8, 0, 8, 7, 1, 3, 12, 0, 16, 9, 1, 29, 11, 0, 2, 1, 1, 31, 2, 0, 21, 8, 1, 9, 3, 1, 25, 7, 1, 31, 2, 1, 42, 10, 1, 35, 10, 0, 6, 3, 1, 19, 4, 0, 7, 9, 0, 32, 0, 0, 1, 11, 1, 22, 0, 0, 1, 2, 1, 1, 9, 0, 6, 9, 0, 30, 0, 1, 26, 8, 1, 1, 5, 0, 34, 2, 0, 15, 5, 1, 15, 2, 0, 32, 5, 0, 1, 6, 0, 23, 3, 0, 6, 7, 1, 34, 11, 0, 1, 1, 1, 21, 2, 1, 22, 1, 1, 19, 7, 0, 9, 2, 0, 36, 4, 1, 2, 10, 1, 4, 9, 0, 13, 11, 0, 2, 0, 0, 5, 10, 1, 20, 3, 0, 5, 3, 0, 5, 10, 0, 2, 2, 0, 1, 12, 0, 20, 11, 0, 26, 2, 0, 8, 3, 1, 31, 10, 1, 5, 10, 1, 12, 4, 1, 5, 7, 1, 18, 2, 0, 12, 6, 1, 1, 7, 1, 5, 12, 1, 8, 0, 0, 38, 1, 0, 7, 5, 1, 17, 3, 0, 2, 1, 0, 2, 12, 1, 17, 3, 1, 24, 6, 1, 23, 1, 1, 45, 8, 0, 2, 9, 1, 37, 9, 0, 1, 0, 0, 2, 1, 1, 20, 0, 0, 5, 4, 1, 24, 7, 1, 7, 6, 0, 2, 0, 0, 5, 8, 1, 8, 12, 0, 10, 11, 0, 12, 12, 1, 40, 2, 0, 7, 8, 1, 1, 8, 0, 23, 4, 0, 4, 12, 1, 5, 2, 1, 4, 6, 1, 23, 8, 0, 31, 1, 0, 1, 4, 1, 33, 7, 0, 18, 8, 1, 22, 9, 0, 5, 7, 1, 11, 4, 0, 2, 1, 1, 23, 0, 0, 30, 4, 1, 10, 1, 1, 2, 12, 1, 2, 8, 1, 24, 2, 0, 7, 10, 1, 21, 12, 1, 8, 11, 0, 11, 8, 0, 12, 2, 1, 1, 7, 1, 1, 9, 1, 30, 0, 1, 23, 12, 1, 5, 9, 1, 6, 6, 1, 32, 6, 0, 2, 4, 0, 2, 3, 1, 39, 8, 1, 19, 7, 1, 10, 5, 0, 55, 5, 0, 12, 4, 1, 1, 10, 1, 8, 1, 0, 10, 0, 0, 14, 7, 1, 2, 0, 0, 17, 6, 0, 1, 7, 1, 15, 10, 1, 33, 8, 0, 5, 4, 1, 4, 0, 0, 6, 5, 1, 31, 6, 0, 22, 1, 1, 40, 3, 0, 1, 11, 1, 1, 4, 1, 12, 5, 1, 18, 4, 0, 14, 10, 1, 5, 8, 1, 5, 11, 1, 40, 7, 1, 2, 10, 1, 20, 9, 1, 2, 1, 1, 1, 5, 0, 4, 8, 1, 33, 3, 0, 45, 2, 1, 21, 8, 1, 35, 7, 1, 27, 0, 0, 2, 5, 1, 9, 3, 0, 1, 2, 1, 21, 7, 0, 9, 11, 0, 3, 5, 0, 1, 8, 1, 4, 7, 0, 5, 1, 1, 1, 12, 1, 26, 7, 0, 1, 8, 1, 11, 4, 1, 5, 0, 0, 6, 12, 1, 19, 10, 1, 1, 2, 0, 1, 6, 0, 19, 7, 1, 24, 11, 1, 20, 11, 1, 7, 7, 1, 22, 2, 0, 1, 7, 0, 2, 4, 1, 54, 0, 0, 1, 8, 1, 11, 5, 0, 1, 8, 1, 1, 4, 0, 2, 2, 0, 23, 2, 1, 4, 8, 1, 33, 8, 0, 19, 12, 0, 2, 7, 1, 14, 9, 1, 2, 9, 1, 13, 6, 1, 2, 1, 1, 7, 9, 1]> : tensor<1215xi64>) {addr_space = 0 : i32} : !llvm.array<1215 x i64>
  llvm.mlir.global internal constant @p_fb("[01]*1[01]{12}2\00")
  llvm.mlir.global internal constant @p_xy("(x+x+)+y\00")
  llvm.mlir.global internal constant @p_s0("[0-9]+x[0-9]+\00")
  llvm.mlir.global internal constant @p_s1("(foo|bar|baz)[a-z]*qux\00")
  llvm.mlir.global internal constant @p_s2("\\w+@\\w+\\.com\00")
  llvm.mlir.global internal constant @p_s3("(a?){30}a{30}\00")
  llvm.mlir.global internal constant @m_re("regex: \00")
  llvm.mlir.global internal constant @m_mbs(" MB/s\00")
  llvm.mlir.global internal constant @m_sp(" \00")
  llvm.mlir.global internal constant @abc("abcdefghij klmnopqrstuvwxyz0123456789\00")

  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  // 1/0 match, or the compile error.
  func.func private @run(%p: !llvm.ptr, %pl: i64, %t: !llvm.ptr, %tl: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %re = llvm.call @re_compile(%p, %pl, %errp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %bad = llvm.icmp "eq" %re, %null : !llvm.ptr
    %r = scf.if %bad -> (i64) {
      %e = llvm.load %errp : !llvm.ptr -> i64
      scf.yield %e : i64
    } else {
      %m = llvm.call @re_match(%re, %t, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      // A second search runs on the warm cache and must agree.
      %m2 = llvm.call @re_match(%re, %t, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @re_free(%re) : (!llvm.ptr) -> ()
      %same = arith.cmpi eq, %m, %m2 : i64
      %c99 = arith.constant 99 : i64
      %x = arith.select %same, %m, %c99 : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @test_regex_conformance() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %n = arith.constant 405 : i64
    %pats = llvm.mlir.addressof @re_pat : !llvm.ptr
    %txts = llvm.mlir.addressof @re_txt : !llvm.ptr
    %tab = llvm.mlir.addressof @re_case : !llvm.ptr
    %r:3 = scf.for %i = %c0 to %n step %c1 iter_args(%po = %c0, %to = %c0, %acc = %c0) -> (i64, i64, i64) : i64 {
      %b = arith.muli %i, %c3 : i64
      %pl = func.call @ld64(%tab, %b) : (!llvm.ptr, i64) -> i64
      %b1 = arith.addi %b, %c1 : i64
      %tl = func.call @ld64(%tab, %b1) : (!llvm.ptr, i64) -> i64
      %b2 = arith.addi %b, %c2 : i64
      %want = func.call @ld64(%tab, %b2) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %pats[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t = llvm.getelementptr %txts[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %got = func.call @run(%p, %pl, %t, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %got, %want : i64
      %code = arith.addi %i, %c1 : i64
      %a = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
      %po1 = arith.addi %po, %pl : i64
      %to1 = arith.addi %to, %tl : i64
      scf.yield %po1, %to1, %a : i64, i64, i64
    }
    return %r#2 : i64
  }

  // (a?){n}a{n} (as (?:a?) groups) against a^n, built at run time.
  func.func private @pathological(%n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %a = arith.constant 97 : i8
    %ql = arith.constant 40 : i8
    %qm = arith.constant 63 : i8
    %qc = arith.constant 58 : i8
    %qr = arith.constant 41 : i8
    %sz = arith.muli %n, %c8 : i64
    %pat = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    // "(?:a?)" n times, then "a" n times.
    scf.for %i = %c0 to %n step %c1 : i64 {
      %o = arith.muli %i, %c6 : i64
      %p0 = llvm.getelementptr %pat[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %ql, %p0 : i8, !llvm.ptr
      %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %qm, %p1 : i8, !llvm.ptr
      %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %qc, %p2 : i8, !llvm.ptr
      %p3 = llvm.getelementptr %p0[3] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %a, %p3 : i8, !llvm.ptr
      %p4 = llvm.getelementptr %p0[4] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %qm, %p4 : i8, !llvm.ptr
      %p5 = llvm.getelementptr %p0[5] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %qr, %p5 : i8, !llvm.ptr
    }
    %head = arith.muli %n, %c6 : i64
    %tail = llvm.getelementptr %pat[%head] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    "llvm.intr.memset"(%tail, %a, %n) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %plen = arith.muli %n, %c7 : i64
    %tb = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%tb, %a, %n) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %m = func.call @run(%pat, %plen, %tb, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%pat) : (!llvm.ptr) -> ()
    llvm.call @free(%tb) : (!llvm.ptr) -> ()
    return %m : i64
  }

  // Fails with 1, 2 (n = 30, 100 no match), 3 ((x+x+)+y matched), 11..13
  // (slower than 1 s).
  func.func @test_regex_pathological() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c30 = arith.constant 30 : i64
    %c100 = arith.constant 100 : i64
    %c5000 = arith.constant 5000 : i64
    %sec = arith.constant 1000000000 : i64
    %x = arith.constant 120 : i8
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %m30 = func.call @pathological(%c30) : (i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %m100 = func.call @pathological(%c100) : (i64) -> i64
    %t2 = llvm.call @monotonic_ns() : () -> i64
    %tb = llvm.call @alloc(%c5000) : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%tb, %x, %c5000) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %pxy = llvm.mlir.addressof @p_xy : !llvm.ptr
    %lxy = llvm.call @strlen(%pxy) : (!llvm.ptr) -> i64
    %mxy = func.call @run(%pxy, %lxy, %tb, %c5000) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %t3 = llvm.call @monotonic_ns() : () -> i64
    llvm.call @free(%tb) : (!llvm.ptr) -> ()
    %k1 = arith.cmpi eq, %m30, %c1 : i64
    %k2 = arith.cmpi eq, %m100, %c1 : i64
    %k3 = arith.cmpi eq, %mxy, %c0 : i64
    %d1 = arith.subi %t1, %t0 : i64
    %d2 = arith.subi %t2, %t1 : i64
    %d3 = arith.subi %t3, %t2 : i64
    %f1 = arith.cmpi ult, %d1, %sec : i64
    %f2 = arith.cmpi ult, %d2, %sec : i64
    %f3 = arith.cmpi ult, %d3, %sec : i64
    %a1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
    %a2 = func.call @t_expect(%a1, %k2, %c2) : (i64, i1, i64) -> i64
    %a3 = func.call @t_expect(%a2, %k3, %c3) : (i64, i1, i64) -> i64
    %a4 = func.call @t_expect(%a3, %f1, %c11) : (i64, i1, i64) -> i64
    %a5 = func.call @t_expect(%a4, %f2, %c12) : (i64, i1, i64) -> i64
    %a6 = func.call @t_expect(%a5, %f3, %c13) : (i64, i1, i64) -> i64
    return %a6 : i64
  }

  // Fails with 1 (no flush), 2 (matched without the 2), 3 (missed with it).
  func.func @test_regex_fallback() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %n = arith.constant 20000 : i64
    %n1 = arith.constant 20001 : i64
    %c48 = arith.constant 48 : i64
    %c63 = arith.constant 63 : i64
    %two = arith.constant 50 : i8
    %seed = arith.constant 88172645463325252 : i64
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %tb = llvm.call @alloc(%n1) : (i64) -> !llvm.ptr
    %s = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %a = arith.shli %x, %c13 : i64
      %x1 = arith.xori %x, %a : i64
      %b = arith.shrui %x1, %c7 : i64
      %x2 = arith.xori %x1, %b : i64
      %c = arith.shli %x2, %c17 : i64
      %x3 = arith.xori %x2, %c : i64
      %bit = arith.shrui %x3, %c63 : i64
      %ch = arith.addi %bit, %c48 : i64
      %ch8 = arith.trunci %ch : i64 to i8
      %p = llvm.getelementptr %tb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %ch8, %p : i8, !llvm.ptr
      scf.yield %x3 : i64
    }
    %pend = llvm.getelementptr %tb[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %two, %pend : i8, !llvm.ptr
    // A 1 thirteen bytes before the 2, so the longer text matches.
    %one = arith.constant 49 : i8
    %i13 = arith.subi %n, %c13 : i64
    %p13 = llvm.getelementptr %tb[%i13] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %one, %p13 : i8, !llvm.ptr
    %pf = llvm.mlir.addressof @p_fb : !llvm.ptr
    %lf = llvm.call @strlen(%pf) : (!llvm.ptr) -> i64
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %re = llvm.call @re_compile(%pf, %lf, %errp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %m0 = llvm.call @re_match(%re, %tb, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %fl = layout.load %re, @regex::@flushes : !llvm.ptr -> i64
    %m1 = llvm.call @re_match(%re, %tb, %n1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @re_free(%re) : (!llvm.ptr) -> ()
    llvm.call @free(%tb) : (!llvm.ptr) -> ()
    %k1 = arith.cmpi sgt, %fl, %c0 : i64
    %k2 = arith.cmpi eq, %m0, %c0 : i64
    %k3 = arith.cmpi eq, %m1, %c1 : i64
    %a1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
    %a2 = func.call @t_expect(%a1, %k2, %c2) : (i64, i1, i64) -> i64
    %a3 = func.call @t_expect(%a2, %k3, %c3) : (i64, i1, i64) -> i64
    return %a3 : i64
  }

  func.func private @speed(%pat: !llvm.ptr, %buf: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c1000 = arith.constant 1000 : i64
    %nl = arith.constant 10 : i8
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pl = llvm.call @strlen(%pat) : (!llvm.ptr) -> i64
    %re = llvm.call @re_compile(%pat, %pl, %errp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %w = llvm.call @re_match(%re, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %s = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %m = llvm.call @re_match(%re, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %a1 = arith.addi %a, %m : i64
      scf.yield %a1 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    llvm.call @re_free(%re) : (!llvm.ptr) -> ()
    %dt0 = arith.subi %t1, %t0 : i64
    %dt = arith.maxsi %dt0, %c1 : i64
    %bytes = arith.muli %n, %c4 : i64
    %sc = arith.muli %bytes, %c1000 : i64
    %mbs = arith.divui %sc, %dt : i64
    %m1 = llvm.mlir.addressof @m_re : !llvm.ptr
    %m2 = llvm.mlir.addressof @m_sp : !llvm.ptr
    %m3 = llvm.mlir.addressof @m_mbs : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @puts(%pat) : (!llvm.ptr) -> ()
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%mbs) : (i64) -> ()
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  func.func @test_regex_speed() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c37 = arith.constant 37 : i64
    %mib = arith.constant 1048576 : i64
    %abc = llvm.mlir.addressof @abc : !llvm.ptr
    %buf = llvm.call @alloc(%mib) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %mib step %c1 : i64 {
      %a = arith.muli %i, %c7 : i64
      %b = arith.divui %i, %c13 : i64
      %c = arith.addi %a, %b : i64
      %j = arith.remui %c, %c37 : i64
      %p = llvm.getelementptr %abc[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %p : !llvm.ptr -> i8
      %q = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %ch, %q : i8, !llvm.ptr
    }
    %p0 = llvm.mlir.addressof @p_s0 : !llvm.ptr
    %p1 = llvm.mlir.addressof @p_s1 : !llvm.ptr
    %p2 = llvm.mlir.addressof @p_s2 : !llvm.ptr
    %p3 = llvm.mlir.addressof @p_s3 : !llvm.ptr
    func.call @speed(%p0, %buf, %mib) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @speed(%p1, %buf, %mib) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @speed(%p2, %buf, %mib) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @speed(%p3, %buf, %mib) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
