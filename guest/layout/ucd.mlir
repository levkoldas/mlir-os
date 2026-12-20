// Packed Unicode 18.0.0 character properties: the record `ucd_props(cp)`
// returns (guest/lib/text/ucd.mlir), built by `r0-gen ucd` from the UCD
// files in guest/lib/text/ucd/.  Field P of a record r is
//   (r >> @UCD_<P>_SHIFT) & @UCD_<P>_MASK
// and its values are the constants @UCD_<P>_<v>, v the property value's
// short alias in PropertyValueAliases.txt (UAX #44 §5.8.2); CCC is the raw
// Canonical_Combining_Class and EXTPICT the Extended_Pictographic bit.
// `r0-gen ucd` reads this file: it is the single definition of the field
// positions and value numbers, and the generator fails on a UCD value that
// has no constant here or does not fit its field.  The GC values follow the
// UCD order (letters, marks, numbers, punctuation, symbols, separators,
// other), so `GC <= @UCD_GC_Lo` tests for a letter and
// `@UCD_GC_Nd <= GC <= @UCD_GC_No` for a number.  Ranges the segmentation
// rules test (lib/text/segment.mlir): GCB CN, CR, LF and WB CR, LF, NL are
// consecutive (the controls and newlines of GB4/GB5 and WB3a/WB3b), and so
// are WB Extend, ZWJ, FO (the characters WB4 ignores).
module {
  // General_Category
  layout.const @UCD_GC_SHIFT = 0
  layout.const @UCD_GC_MASK = 31
  layout.const @UCD_GC_Lu = 0
  layout.const @UCD_GC_Ll = 1
  layout.const @UCD_GC_Lt = 2
  layout.const @UCD_GC_Lm = 3
  layout.const @UCD_GC_Lo = 4
  layout.const @UCD_GC_Mn = 5
  layout.const @UCD_GC_Mc = 6
  layout.const @UCD_GC_Me = 7
  layout.const @UCD_GC_Nd = 8
  layout.const @UCD_GC_Nl = 9
  layout.const @UCD_GC_No = 10
  layout.const @UCD_GC_Pc = 11
  layout.const @UCD_GC_Pd = 12
  layout.const @UCD_GC_Ps = 13
  layout.const @UCD_GC_Pe = 14
  layout.const @UCD_GC_Pi = 15
  layout.const @UCD_GC_Pf = 16
  layout.const @UCD_GC_Po = 17
  layout.const @UCD_GC_Sm = 18
  layout.const @UCD_GC_Sc = 19
  layout.const @UCD_GC_Sk = 20
  layout.const @UCD_GC_So = 21
  layout.const @UCD_GC_Zs = 22
  layout.const @UCD_GC_Zl = 23
  layout.const @UCD_GC_Zp = 24
  layout.const @UCD_GC_Cc = 25
  layout.const @UCD_GC_Cf = 26
  layout.const @UCD_GC_Cs = 27
  layout.const @UCD_GC_Co = 28
  layout.const @UCD_GC_Cn = 29

  // Bidi_Class
  layout.const @UCD_BC_SHIFT = 5
  layout.const @UCD_BC_MASK = 31
  layout.const @UCD_BC_L = 0
  layout.const @UCD_BC_R = 1
  layout.const @UCD_BC_AL = 2
  layout.const @UCD_BC_EN = 3
  layout.const @UCD_BC_ES = 4
  layout.const @UCD_BC_ET = 5
  layout.const @UCD_BC_AN = 6
  layout.const @UCD_BC_CS = 7
  layout.const @UCD_BC_NSM = 8
  layout.const @UCD_BC_BN = 9
  layout.const @UCD_BC_B = 10
  layout.const @UCD_BC_S = 11
  layout.const @UCD_BC_WS = 12
  layout.const @UCD_BC_ON = 13
  layout.const @UCD_BC_LRE = 14
  layout.const @UCD_BC_LRO = 15
  layout.const @UCD_BC_RLE = 16
  layout.const @UCD_BC_RLO = 17
  layout.const @UCD_BC_PDF = 18
  layout.const @UCD_BC_LRI = 19
  layout.const @UCD_BC_RLI = 20
  layout.const @UCD_BC_FSI = 21
  layout.const @UCD_BC_PDI = 22

  // Line_Break
  layout.const @UCD_LB_SHIFT = 10
  layout.const @UCD_LB_MASK = 63
  layout.const @UCD_LB_BK = 0
  layout.const @UCD_LB_CR = 1
  layout.const @UCD_LB_LF = 2
  layout.const @UCD_LB_CM = 3
  layout.const @UCD_LB_NL = 4
  layout.const @UCD_LB_SG = 5
  layout.const @UCD_LB_WJ = 6
  layout.const @UCD_LB_ZW = 7
  layout.const @UCD_LB_GL = 8
  layout.const @UCD_LB_SP = 9
  layout.const @UCD_LB_ZWJ = 10
  layout.const @UCD_LB_B2 = 11
  layout.const @UCD_LB_BA = 12
  layout.const @UCD_LB_BB = 13
  layout.const @UCD_LB_HY = 14
  layout.const @UCD_LB_HH = 15
  layout.const @UCD_LB_CB = 16
  layout.const @UCD_LB_CL = 17
  layout.const @UCD_LB_CP = 18
  layout.const @UCD_LB_EX = 19
  layout.const @UCD_LB_IN = 20
  layout.const @UCD_LB_NS = 21
  layout.const @UCD_LB_OP = 22
  layout.const @UCD_LB_QU = 23
  layout.const @UCD_LB_IS = 24
  layout.const @UCD_LB_NU = 25
  layout.const @UCD_LB_PO = 26
  layout.const @UCD_LB_PR = 27
  layout.const @UCD_LB_SY = 28
  layout.const @UCD_LB_AI = 29
  layout.const @UCD_LB_AK = 30
  layout.const @UCD_LB_AL = 31
  layout.const @UCD_LB_AP = 32
  layout.const @UCD_LB_AS = 33
  layout.const @UCD_LB_CJ = 34
  layout.const @UCD_LB_EB = 35
  layout.const @UCD_LB_EM = 36
  layout.const @UCD_LB_H2 = 37
  layout.const @UCD_LB_H3 = 38
  layout.const @UCD_LB_HL = 39
  layout.const @UCD_LB_ID = 40
  layout.const @UCD_LB_JL = 41
  layout.const @UCD_LB_JV = 42
  layout.const @UCD_LB_JT = 43
  layout.const @UCD_LB_RI = 44
  layout.const @UCD_LB_SA = 45
  layout.const @UCD_LB_VF = 46
  layout.const @UCD_LB_VI = 47
  layout.const @UCD_LB_XX = 48

  // Grapheme_Cluster_Break
  layout.const @UCD_GCB_SHIFT = 16
  layout.const @UCD_GCB_MASK = 15
  layout.const @UCD_GCB_XX = 0
  layout.const @UCD_GCB_CN = 1
  layout.const @UCD_GCB_CR = 2
  layout.const @UCD_GCB_LF = 3
  layout.const @UCD_GCB_EX = 4
  layout.const @UCD_GCB_ZWJ = 5
  layout.const @UCD_GCB_RI = 6
  layout.const @UCD_GCB_PP = 7
  layout.const @UCD_GCB_SM = 8
  layout.const @UCD_GCB_L = 9
  layout.const @UCD_GCB_V = 10
  layout.const @UCD_GCB_T = 11
  layout.const @UCD_GCB_LV = 12
  layout.const @UCD_GCB_LVT = 13

  // Word_Break
  layout.const @UCD_WB_SHIFT = 20
  layout.const @UCD_WB_MASK = 31
  layout.const @UCD_WB_XX = 0
  layout.const @UCD_WB_CR = 1
  layout.const @UCD_WB_LF = 2
  layout.const @UCD_WB_NL = 3
  layout.const @UCD_WB_Extend = 4
  layout.const @UCD_WB_ZWJ = 5
  layout.const @UCD_WB_FO = 6
  layout.const @UCD_WB_RI = 7
  layout.const @UCD_WB_KA = 8
  layout.const @UCD_WB_HL = 9
  layout.const @UCD_WB_LE = 10
  layout.const @UCD_WB_SQ = 11
  layout.const @UCD_WB_DQ = 12
  layout.const @UCD_WB_MB = 13
  layout.const @UCD_WB_ML = 14
  layout.const @UCD_WB_MN = 15
  layout.const @UCD_WB_NU = 16
  layout.const @UCD_WB_EX = 17
  layout.const @UCD_WB_WSegSpace = 18

  // East_Asian_Width
  layout.const @UCD_EA_SHIFT = 25
  layout.const @UCD_EA_MASK = 7
  layout.const @UCD_EA_N = 0
  layout.const @UCD_EA_A = 1
  layout.const @UCD_EA_F = 2
  layout.const @UCD_EA_H = 3
  layout.const @UCD_EA_Na = 4
  layout.const @UCD_EA_W = 5

  // Joining_Type
  layout.const @UCD_JT_SHIFT = 28
  layout.const @UCD_JT_MASK = 7
  layout.const @UCD_JT_U = 0
  layout.const @UCD_JT_C = 1
  layout.const @UCD_JT_D = 2
  layout.const @UCD_JT_R = 3
  layout.const @UCD_JT_L = 4
  layout.const @UCD_JT_T = 5

  // Bidi_Paired_Bracket_Type
  layout.const @UCD_BPT_SHIFT = 31
  layout.const @UCD_BPT_MASK = 3
  layout.const @UCD_BPT_n = 0
  layout.const @UCD_BPT_o = 1
  layout.const @UCD_BPT_c = 2

  // Indic_Conjunct_Break
  layout.const @UCD_INCB_SHIFT = 33
  layout.const @UCD_INCB_MASK = 3
  layout.const @UCD_INCB_None = 0
  layout.const @UCD_INCB_Linker = 1
  layout.const @UCD_INCB_Consonant = 2
  layout.const @UCD_INCB_Extend = 3

  // Extended_Pictographic (1 = Yes)
  layout.const @UCD_EXTPICT_SHIFT = 35
  layout.const @UCD_EXTPICT_MASK = 1

  // Canonical_Combining_Class (raw 0..254)
  layout.const @UCD_CCC_SHIFT = 36
  layout.const @UCD_CCC_MASK = 255

  // Script
  layout.const @UCD_SC_SHIFT = 44
  layout.const @UCD_SC_MASK = 255
  layout.const @UCD_SC_Adlm = 0
  layout.const @UCD_SC_Aghb = 1
  layout.const @UCD_SC_Ahom = 2
  layout.const @UCD_SC_Arab = 3
  layout.const @UCD_SC_Armi = 4
  layout.const @UCD_SC_Armn = 5
  layout.const @UCD_SC_Avst = 6
  layout.const @UCD_SC_Bali = 7
  layout.const @UCD_SC_Bamu = 8
  layout.const @UCD_SC_Bass = 9
  layout.const @UCD_SC_Batk = 10
  layout.const @UCD_SC_Beng = 11
  layout.const @UCD_SC_Berf = 12
  layout.const @UCD_SC_Bhks = 13
  layout.const @UCD_SC_Bopo = 14
  layout.const @UCD_SC_Brah = 15
  layout.const @UCD_SC_Brai = 16
  layout.const @UCD_SC_Bugi = 17
  layout.const @UCD_SC_Buhd = 18
  layout.const @UCD_SC_Cakm = 19
  layout.const @UCD_SC_Cans = 20
  layout.const @UCD_SC_Cari = 21
  layout.const @UCD_SC_Cham = 22
  layout.const @UCD_SC_Cher = 23
  layout.const @UCD_SC_Chrs = 24
  layout.const @UCD_SC_Copt = 25
  layout.const @UCD_SC_Cpmn = 26
  layout.const @UCD_SC_Cprt = 27
  layout.const @UCD_SC_Cyrl = 28
  layout.const @UCD_SC_Deva = 29
  layout.const @UCD_SC_Diak = 30
  layout.const @UCD_SC_Dogr = 31
  layout.const @UCD_SC_Dsrt = 32
  layout.const @UCD_SC_Dupl = 33
  layout.const @UCD_SC_Egyp = 34
  layout.const @UCD_SC_Elba = 35
  layout.const @UCD_SC_Elym = 36
  layout.const @UCD_SC_Ethi = 37
  layout.const @UCD_SC_Gara = 38
  layout.const @UCD_SC_Geor = 39
  layout.const @UCD_SC_Glag = 40
  layout.const @UCD_SC_Gong = 41
  layout.const @UCD_SC_Gonm = 42
  layout.const @UCD_SC_Goth = 43
  layout.const @UCD_SC_Gran = 44
  layout.const @UCD_SC_Grek = 45
  layout.const @UCD_SC_Gujr = 46
  layout.const @UCD_SC_Gukh = 47
  layout.const @UCD_SC_Guru = 48
  layout.const @UCD_SC_Hang = 49
  layout.const @UCD_SC_Hani = 50
  layout.const @UCD_SC_Hano = 51
  layout.const @UCD_SC_Hatr = 52
  layout.const @UCD_SC_Hebr = 53
  layout.const @UCD_SC_Hira = 54
  layout.const @UCD_SC_Hluw = 55
  layout.const @UCD_SC_Hmng = 56
  layout.const @UCD_SC_Hmnp = 57
  layout.const @UCD_SC_Hrkt = 58
  layout.const @UCD_SC_Hung = 59
  layout.const @UCD_SC_Ital = 60
  layout.const @UCD_SC_Java = 61
  layout.const @UCD_SC_Jurc = 62
  layout.const @UCD_SC_Kali = 63
  layout.const @UCD_SC_Kana = 64
  layout.const @UCD_SC_Kawi = 65
  layout.const @UCD_SC_Khar = 66
  layout.const @UCD_SC_Khmr = 67
  layout.const @UCD_SC_Khoj = 68
  layout.const @UCD_SC_Kits = 69
  layout.const @UCD_SC_Knda = 70
  layout.const @UCD_SC_Krai = 71
  layout.const @UCD_SC_Kthi = 72
  layout.const @UCD_SC_Lana = 73
  layout.const @UCD_SC_Laoo = 74
  layout.const @UCD_SC_Latn = 75
  layout.const @UCD_SC_Lepc = 76
  layout.const @UCD_SC_Limb = 77
  layout.const @UCD_SC_Lina = 78
  layout.const @UCD_SC_Linb = 79
  layout.const @UCD_SC_Lisu = 80
  layout.const @UCD_SC_Lyci = 81
  layout.const @UCD_SC_Lydi = 82
  layout.const @UCD_SC_Mahj = 83
  layout.const @UCD_SC_Maka = 84
  layout.const @UCD_SC_Mand = 85
  layout.const @UCD_SC_Mani = 86
  layout.const @UCD_SC_Marc = 87
  layout.const @UCD_SC_Medf = 88
  layout.const @UCD_SC_Mend = 89
  layout.const @UCD_SC_Merc = 90
  layout.const @UCD_SC_Mero = 91
  layout.const @UCD_SC_Mlym = 92
  layout.const @UCD_SC_Modi = 93
  layout.const @UCD_SC_Mong = 94
  layout.const @UCD_SC_Mroo = 95
  layout.const @UCD_SC_Mtei = 96
  layout.const @UCD_SC_Mult = 97
  layout.const @UCD_SC_Mymr = 98
  layout.const @UCD_SC_Nagm = 99
  layout.const @UCD_SC_Nand = 100
  layout.const @UCD_SC_Narb = 101
  layout.const @UCD_SC_Nbat = 102
  layout.const @UCD_SC_Newa = 103
  layout.const @UCD_SC_Nkoo = 104
  layout.const @UCD_SC_Nshu = 105
  layout.const @UCD_SC_Ogam = 106
  layout.const @UCD_SC_Olck = 107
  layout.const @UCD_SC_Onao = 108
  layout.const @UCD_SC_Orkh = 109
  layout.const @UCD_SC_Orya = 110
  layout.const @UCD_SC_Osge = 111
  layout.const @UCD_SC_Osma = 112
  layout.const @UCD_SC_Ougr = 113
  layout.const @UCD_SC_Palm = 114
  layout.const @UCD_SC_Pauc = 115
  layout.const @UCD_SC_Pcun = 116
  layout.const @UCD_SC_Perm = 117
  layout.const @UCD_SC_Phag = 118
  layout.const @UCD_SC_Phli = 119
  layout.const @UCD_SC_Phlp = 120
  layout.const @UCD_SC_Phnx = 121
  layout.const @UCD_SC_Plrd = 122
  layout.const @UCD_SC_Prti = 123
  layout.const @UCD_SC_Rjng = 124
  layout.const @UCD_SC_Rohg = 125
  layout.const @UCD_SC_Runr = 126
  layout.const @UCD_SC_Samr = 127
  layout.const @UCD_SC_Sarb = 128
  layout.const @UCD_SC_Saur = 129
  layout.const @UCD_SC_Seal = 130
  layout.const @UCD_SC_Sgnw = 131
  layout.const @UCD_SC_Shaw = 132
  layout.const @UCD_SC_Shrd = 133
  layout.const @UCD_SC_Sidd = 134
  layout.const @UCD_SC_Sidt = 135
  layout.const @UCD_SC_Sind = 136
  layout.const @UCD_SC_Sinh = 137
  layout.const @UCD_SC_Sogd = 138
  layout.const @UCD_SC_Sogo = 139
  layout.const @UCD_SC_Sora = 140
  layout.const @UCD_SC_Soyo = 141
  layout.const @UCD_SC_Sund = 142
  layout.const @UCD_SC_Sunu = 143
  layout.const @UCD_SC_Sylo = 144
  layout.const @UCD_SC_Syrc = 145
  layout.const @UCD_SC_Tagb = 146
  layout.const @UCD_SC_Takr = 147
  layout.const @UCD_SC_Tale = 148
  layout.const @UCD_SC_Talu = 149
  layout.const @UCD_SC_Taml = 150
  layout.const @UCD_SC_Tang = 151
  layout.const @UCD_SC_Tavt = 152
  layout.const @UCD_SC_Tayo = 153
  layout.const @UCD_SC_Telu = 154
  layout.const @UCD_SC_Tfng = 155
  layout.const @UCD_SC_Tglg = 156
  layout.const @UCD_SC_Thaa = 157
  layout.const @UCD_SC_Thai = 158
  layout.const @UCD_SC_Tibt = 159
  layout.const @UCD_SC_Tirh = 160
  layout.const @UCD_SC_Tnsa = 161
  layout.const @UCD_SC_Todr = 162
  layout.const @UCD_SC_Tols = 163
  layout.const @UCD_SC_Toto = 164
  layout.const @UCD_SC_Tutg = 165
  layout.const @UCD_SC_Ugar = 166
  layout.const @UCD_SC_Vaii = 167
  layout.const @UCD_SC_Vith = 168
  layout.const @UCD_SC_Wara = 169
  layout.const @UCD_SC_Wcho = 170
  layout.const @UCD_SC_Xpeo = 171
  layout.const @UCD_SC_Xsux = 172
  layout.const @UCD_SC_Yezi = 173
  layout.const @UCD_SC_Yiii = 174
  layout.const @UCD_SC_Zanb = 175
  layout.const @UCD_SC_Zinh = 176
  layout.const @UCD_SC_Zyyy = 177
  layout.const @UCD_SC_Zzzz = 178
}
