// Keyboard layout, key names and dead-key composition for the native UI
// event model (io/ui.mlir, spec §17.3).
//
// Layout: US as xkeyboard-config builds it for evdev key codes (Linux
// input-event-codes.h) from symbols/pc (pc105), us, keypad(x11) and
// inet(evdev): every key of that layout that types text, by its plain and
// shifted level (Latin-1 tables of UI_KEYMAP_CODES = 192 codes):
//   the main block (codes 2..53, space 57), Backspace 0x08, Tab 0x09,
//   Return and KP_Enter 0x0A, KEY_102ND (86, the ISO key left of Z: < >)
//   keypad digits and KP_Decimal (71..83 but 74, 78): typed when NumLock
//     xor Shift (xkb's KEYPAD key type: Shift inverts NumLock); otherwise
//     the key acts as the navigation key of its legend (ui_key_nav: KP_7
//     Home, KP_8 Up, KP_9 Page_Up, KP_4 Left, KP_6 Right, KP_1 End, KP_2
//     Down, KP_3 Page_Down, KP_0 Insert, KP_Decimal Delete; KP_5 is
//     KP_Begin, which acts as no other key) and types nothing
//   keypad operators * / - + = (55, 98, 74, 78, 117) at every level,
//   KEY_KPCOMMA (121) '.' (keypad(x11) gives <KPPT> KP_Decimal),
//   KEY_KPPLUSMINUS (118) U+00B1, KEY_KPLEFTPAREN / RIGHTPAREN (179, 180)
// Caps lock inverts shift for letters only (xkb's ALPHABETIC type); ctrl +
// letter is the C0 control character (Ctrl-C 0x03).  Every other key
// types nothing: Escape, Delete, arrows, Home / End / Page_Up / Page_Down
// / Insert, F1..F24, modifiers and locks, media and volume keys arrive as
// key events only.  Dead keys on AltGr (right alt, KEY_RIGHTALT 100),
// modelled on the X11 xkeyboard-config layout us(altgr-intl), whose plain
// and shifted levels are exactly US:
//   AltGr + `          dead grave        AltGr + Shift + `   dead tilde
//   AltGr + '          dead acute        AltGr + Shift + '   dead diaeresis
//   AltGr + 6          dead circumflex   (with or without shift)
// AltGr on any other key types what the key types without it.
//
// Modifier keys (ui_key_mod): Shift_L / Shift_R, Control_L / Control_R,
// Alt_L (UI_MOD_ALT), Alt_R (UI_MOD_ALTGR), Super_L / Super_R
// (KEY_LEFTMETA / KEY_RIGHTMETA, UI_MOD_LMETA / RMETA) and the locks
// Caps_Lock (UI_MOD_CAPS) and Num_Lock (UI_MOD_NUM) of xkeyboard-config's
// pc modifier_map.  Modifier and lock keys do not autorepeat (io/ui.mlir).
//
// Key names (ui_key_name / ui_key_lookup), for key bindings: the xkb
// keysym name of a key's plain level in this layout ("a", "1", "space",
// "Return", "BackSpace", "Escape", "Left", "Page_Up", "F5", "KP_7",
// "Super_L", "XF86AudioRaiseVolume", ...; libxkbcommon xkb_keysym_get_name
// spells them so), for 141 codes; names are distinct ignoring ASCII case,
// and lookup ignores ASCII case as xkb_keysym_from_name with
// XKB_KEYSYM_CASE_INSENSITIVE does.  A keypad digit key held while NumLock
// is off reaches the UI as its navigation key (ui_key_nav), so a binding
// names "Home", not "KP_7", for it.
//
// Composition (the dead-key sequences of ISO/IEC 9995-3 as implemented by
// X11 Compose and Windows US-International, restricted to precomposed
// Latin-1, ISO/IEC 8859-1 / Unicode U+00C0..U+00FF): a dead key followed
// by a letter that has a precomposed Latin-1 form with that accent gives
// that character (table below, generated from the Unicode character
// names "LATIN {CAPITAL,SMALL} LETTER x WITH <accent>"):
//   grave       ÀÈÌÒÙ àèìòù           acute       ÁÉÍÓÚÝ áéíóúý
//   circumflex  ÂÊÎÔÛ âêîôû           tilde       ÃÑÕ ãñõ
//   diaeresis   ÄËÏÖÜ äëïöüÿ
// A dead key followed by space gives the accent's ASCII spacing character
// (` ' ^ ~ ").  What ui.mlir does with other sequences is documented there.
//
//   ui_keymap(code, mods) -> code point (> 0), 0 (the key types nothing),
//       or UI_DEAD_BASE + accent (a dead key; accents UI_ACC_* 1..5)
//   ui_key_nav(code, mods) -> the code of the navigation key a keypad key
//       acts as (NumLock xor Shift clear), else code
//   ui_key_mod(code) -> the UI_MOD_* bit of a modifier or lock key, else 0
//   ui_key_name(code) -> NUL-terminated name, null for a key without one
//   ui_key_lookup(name, len) -> code | -ENOENT
//   ui_compose(accent, cp) -> the composed code point, the spacing
//       character for cp = space, 0 when the pair does not compose
//   ui_accent_char(accent) -> the accent's ASCII spacing character
// Modifier bits: UI_MOD_* (guest/layout/vinput.mlir).  Every call is O(1)
// on constant tables (2 x 192 keymap bytes, 13 keypad bytes, 260
// composition bytes, 256 name offsets and 899 name bytes) except
// ui_key_lookup, a scan of the 256 name slots comparing at most len bytes
// each (O(256 len); bindings are parsed once, xkbcommon's binary search
// would only pay off for its 2400 keysym names).
module {
  // US layout, evdev codes 0..191: plain and shifted level, Latin-1.
  llvm.mlir.global internal constant @keymap("\00\00\31\32\33\34\35\36\37\38\39\30\2D\3D\08\09\71\77\65\72\74\79\75\69\6F\70\5B\5D\0A\00\61\73\64\66\67\68\6A\6B\6C\3B\27\60\00\5C\7A\78\63\76\62\6E\6D\2C\2E\2F\00\2A\00\20\00\00\00\00\00\00\00\00\00\00\00\00\00\37\38\39\2D\34\35\36\2B\31\32\33\30\2E\00\00\3C\00\00\00\00\00\00\00\00\00\0A\00\2F\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\3D\B1\00\00\2E\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\28\29\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @keymap_shift("\00\00\21\40\23\24\25\5E\26\2A\28\29\5F\2B\08\09\51\57\45\52\54\59\55\49\4F\50\7B\7D\0A\00\41\53\44\46\47\48\4A\4B\4C\3A\22\7E\00\7C\5A\58\43\56\42\4E\4D\3C\3E\3F\00\2A\00\20\00\00\00\00\00\00\00\00\00\00\00\00\00\37\38\39\2D\34\35\36\2B\31\32\33\30\2E\00\00\3E\00\00\00\00\00\00\00\00\00\0A\00\2F\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\3D\B1\00\00\2E\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\28\29\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  // Keypad codes 71..83: the navigation key a NumLock-dependent key acts
  // as without NumLock (255: KP_5, none), 0 for the operators 74 and 78.
  llvm.mlir.global internal constant @keypad("\66\67\68\00\69\FF\6A\00\6B\6C\6D\6E\6F") {addr_space = 0 : i32}
  // Key names: offset of code's name in @names (0: none).
  llvm.mlir.global internal constant @name_off(dense<[0, 1, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 34, 40, 50, 54, 56, 58, 60, 62, 64, 66, 68, 70, 72, 74, 86, 99, 106, 116, 118, 120, 122, 124, 126, 128, 130, 132, 134, 144, 155, 161, 169, 179, 181, 183, 185, 187, 189, 191, 193, 199, 206, 212, 220, 232, 238, 244, 254, 257, 260, 263, 266, 269, 272, 275, 278, 281, 285, 294, 306, 311, 316, 321, 333, 338, 343, 348, 355, 360, 365, 370, 375, 0, 0, 386, 391, 395, 0, 0, 0, 0, 0, 0, 0, 399, 408, 418, 428, 434, 0, 440, 445, 448, 456, 461, 467, 471, 476, 486, 493, 0, 500, 514, 535, 556, 569, 578, 588, 0, 594, 0, 0, 0, 607, 615, 623, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 628, 0, 643, 0, 0, 0, 0, 0, 0, 0, 653, 0, 0, 0, 0, 661, 0, 0, 670, 679, 0, 0, 0, 691, 705, 719, 733, 0, 0, 0, 0, 0, 747, 0, 0, 0, 0, 0, 0, 760, 770, 0, 0, 781, 785, 789, 793, 797, 801, 805, 809, 813, 817, 821, 825, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 829, 0, 0, 0, 0, 0, 0, 840, 862, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 882, 0, 0, 0, 0, 0, 0, 0]> : tensor<256xi16>) {addr_space = 0 : i32} : !llvm.array<256 x i16>
  llvm.mlir.global internal constant @names("\00Escape\001\002\003\004\005\006\007\008\009\000\00minus\00equal\00BackSpace\00Tab\00q\00w\00e\00r\00t\00y\00u\00i\00o\00p\00bracketleft\00bracketright\00Return\00Control_L\00a\00s\00d\00f\00g\00h\00j\00k\00l\00semicolon\00apostrophe\00grave\00Shift_L\00backslash\00z\00x\00c\00v\00b\00n\00m\00comma\00period\00slash\00Shift_R\00KP_Multiply\00Alt_L\00space\00Caps_Lock\00F1\00F2\00F3\00F4\00F5\00F6\00F7\00F8\00F9\00F10\00Num_Lock\00Scroll_Lock\00KP_7\00KP_8\00KP_9\00KP_Subtract\00KP_4\00KP_5\00KP_6\00KP_Add\00KP_1\00KP_2\00KP_3\00KP_0\00KP_Decimal\00less\00F11\00F12\00KP_Enter\00Control_R\00KP_Divide\00Print\00Alt_R\00Home\00Up\00Page_Up\00Left\00Right\00End\00Down\00Page_Down\00Insert\00Delete\00XF86AudioMute\00XF86AudioLowerVolume\00XF86AudioRaiseVolume\00XF86PowerOff\00KP_Equal\00plusminus\00Pause\00KP_Separator\00Super_L\00Super_R\00Menu\00XF86Calculator\00XF86Sleep\00XF86WWW\00XF86Mail\00XF86Back\00XF86Forward\00XF86AudioNext\00XF86AudioPlay\00XF86AudioPrev\00XF86AudioStop\00XF86HomePage\00parenleft\00parenright\00F13\00F14\00F15\00F16\00F17\00F18\00F19\00F20\00F21\00F22\00F23\00F24\00XF86Search\00XF86MonBrightnessDown\00XF86MonBrightnessUp\00XF86AudioMicMute\00") {addr_space = 0 : i32}
  // Composition: accent a (1..5) row of 52 bytes, A..Z then a..z; the
  // Latin-1 code point, 0 where the letter has no such form.
  llvm.mlir.global internal constant @compose("\C0\00\00\00\C8\00\00\00\CC\00\00\00\00\00\D2\00\00\00\00\00\D9\00\00\00\00\00\E0\00\00\00\E8\00\00\00\EC\00\00\00\00\00\F2\00\00\00\00\00\F9\00\00\00\00\00\C1\00\00\00\C9\00\00\00\CD\00\00\00\00\00\D3\00\00\00\00\00\DA\00\00\00\DD\00\E1\00\00\00\E9\00\00\00\ED\00\00\00\00\00\F3\00\00\00\00\00\FA\00\00\00\FD\00\C2\00\00\00\CA\00\00\00\CE\00\00\00\00\00\D4\00\00\00\00\00\DB\00\00\00\00\00\E2\00\00\00\EA\00\00\00\EE\00\00\00\00\00\F4\00\00\00\00\00\FB\00\00\00\00\00\C3\00\00\00\00\00\00\00\00\00\00\00\00\D1\D5\00\00\00\00\00\00\00\00\00\00\00\E3\00\00\00\00\00\00\00\00\00\00\00\00\F1\F5\00\00\00\00\00\00\00\00\00\00\00\C4\00\00\00\CB\00\00\00\CF\00\00\00\00\00\D6\00\00\00\00\00\DC\00\00\00\00\00\E4\00\00\00\EB\00\00\00\EF\00\00\00\00\00\F6\00\00\00\00\00\FC\00\00\00\FF\00") {addr_space = 0 : i32}
  // Spacing character of accents 0..5 (0: none).
  llvm.mlir.global internal constant @spacing("\00\60\27\5E\7E\22") {addr_space = 0 : i32}

  // The dead key of AltGr + code (with shift), 0 for none.
  func.func private @altgr_dead(%code: i64, %shift: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %grave = layout.constant @UI_ACC_GRAVE
    %acute = layout.constant @UI_ACC_ACUTE
    %circ = layout.constant @UI_ACC_CIRCUMFLEX
    %tilde = layout.constant @UI_ACC_TILDE
    %diae = layout.constant @UI_ACC_DIAERESIS
    %ci = arith.index_cast %code : i64 to index
    %r = scf.index_switch %ci -> i64
    case 41 {
      %v = arith.select %shift, %tilde, %grave : i64
      scf.yield %v : i64
    }
    case 40 {
      %v = arith.select %shift, %diae, %acute : i64
      scf.yield %v : i64
    }
    case 7 {
      scf.yield %circ : i64
    }
    default {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Keypad entry of code: the navigation code (1..254), 255 (NumLock
  // dependent without one), 0 (not NumLock dependent).
  func.func private @keypad_of(%code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c71 = arith.constant 71 : i64
    %c13 = arith.constant 13 : i64
    %k = arith.subi %code, %c71 : i64
    %in = arith.cmpi ult, %k, %c13 : i64
    %r = scf.if %in -> (i64) {
      %t = llvm.mlir.addressof @keypad : !llvm.ptr
      %p = llvm.getelementptr %t[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %v = arith.extui %b : i8 to i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // NumLock xor Shift: a NumLock-dependent keypad key types its digit.
  func.func private @numpad_on(%mods: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %mshift = layout.constant @UI_MOD_SHIFT
    %mnum = layout.constant @UI_MOD_NUM
    %sb = arith.andi %mods, %mshift : i64
    %nb = arith.andi %mods, %mnum : i64
    %shift = arith.cmpi ne, %sb, %c0 : i64
    %num = arith.cmpi ne, %nb, %c0 : i64
    %on = arith.xori %shift, %num : i1
    return %on : i1
  }

  func.func @ui_keymap(%code: i64, %mods: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c31 = arith.constant 31 : i64
    %ca = arith.constant 97 : i64
    %cz = arith.constant 122 : i64
    %ncodes = layout.constant @UI_KEYMAP_CODES
    %mshift = layout.constant @UI_MOD_SHIFT
    %mcaps = layout.constant @UI_MOD_CAPS
    %mctrl = layout.constant @UI_MOD_CTRL
    %maltgr = layout.constant @UI_MOD_ALTGR
    %base = layout.constant @UI_DEAD_BASE
    %inmap = arith.cmpi ult, %code, %ncodes : i64
    %r = scf.if %inmap -> (i64) {
      %sb = arith.andi %mods, %mshift : i64
      %shift = arith.cmpi ne, %sb, %c0 : i64
      %gb = arith.andi %mods, %maltgr : i64
      %altgr = arith.cmpi ne, %gb, %c0 : i64
      %dead = scf.if %altgr -> (i64) {
        %d = func.call @altgr_dead(%code, %shift) : (i64, i1) -> i64
        scf.yield %d : i64
      } else {
        scf.yield %c0 : i64
      }
      %isdead = arith.cmpi ne, %dead, %c0 : i64
      %v = scf.if %isdead -> (i64) {
        %dk = arith.addi %base, %dead : i64
        scf.yield %dk : i64
      } else {
        %km = llvm.mlir.addressof @keymap : !llvm.ptr
        %ks = llvm.mlir.addressof @keymap_shift : !llvm.ptr
        %pp = llvm.getelementptr %km[%code] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %sp = llvm.getelementptr %ks[%code] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p8 = llvm.load %pp : !llvm.ptr -> i8
        %s8 = llvm.load %sp : !llvm.ptr -> i8
        %plain = arith.extui %p8 : i8 to i64
        %shifted = arith.extui %s8 : i8 to i64
        %cb = arith.andi %mods, %mcaps : i64
        %caps = arith.cmpi ne, %cb, %c0 : i64
        %ctlb = arith.andi %mods, %mctrl : i64
        %ctrl = arith.cmpi ne, %ctlb, %c0 : i64
        %ge = arith.cmpi uge, %plain, %ca : i64
        %le = arith.cmpi ule, %plain, %cz : i64
        %letter = arith.andi %ge, %le : i1
        %capl = arith.andi %caps, %letter : i1
        %up = arith.xori %shift, %capl : i1
        %ch = arith.select %up, %shifted, %plain : i64
        %ctl = arith.andi %plain, %c31 : i64
        %isctl = arith.andi %ctrl, %letter : i1
        %t = arith.select %isctl, %ctl, %ch : i64
        // A NumLock-dependent keypad key types only with NumLock xor Shift.
        %kp = func.call @keypad_of(%code) : (i64) -> i64
        %dep = arith.cmpi ne, %kp, %c0 : i64
        %on = func.call @numpad_on(%mods) : (i64) -> i1
        %true = arith.constant true
        %off = arith.xori %on, %true : i1
        %mute = arith.andi %dep, %off : i1
        %u = arith.select %mute, %c0, %t : i64
        scf.yield %u : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @ui_key_nav(%code: i64, %mods: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c255 = arith.constant 255 : i64
    %kp = func.call @keypad_of(%code) : (i64) -> i64
    %some = arith.cmpi ne, %kp, %c0 : i64
    %none = arith.cmpi eq, %kp, %c255 : i64
    %true = arith.constant true
    %hasnav = arith.xori %none, %true : i1
    %nav = arith.andi %some, %hasnav : i1
    %on = func.call @numpad_on(%mods) : (i64) -> i1
    %off = arith.xori %on, %true : i1
    %use = arith.andi %nav, %off : i1
    %r = arith.select %use, %kp, %code : i64
    return %r : i64
  }

  func.func @ui_key_mod(%code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ci = arith.index_cast %code : i64 to index
    %r = scf.index_switch %ci -> i64
    case 42 {
      %b = layout.constant @UI_MOD_LSHIFT
      scf.yield %b : i64
    }
    case 54 {
      %b = layout.constant @UI_MOD_RSHIFT
      scf.yield %b : i64
    }
    case 58 {
      %b = layout.constant @UI_MOD_CAPS
      scf.yield %b : i64
    }
    case 29 {
      %b = layout.constant @UI_MOD_LCTRL
      scf.yield %b : i64
    }
    case 97 {
      %b = layout.constant @UI_MOD_RCTRL
      scf.yield %b : i64
    }
    case 56 {
      %b = layout.constant @UI_MOD_ALT
      scf.yield %b : i64
    }
    case 100 {
      %b = layout.constant @UI_MOD_ALTGR
      scf.yield %b : i64
    }
    case 125 {
      %b = layout.constant @UI_MOD_LMETA
      scf.yield %b : i64
    }
    case 126 {
      %b = layout.constant @UI_MOD_RMETA
      scf.yield %b : i64
    }
    case 69 {
      %b = layout.constant @UI_MOD_NUM
      scf.yield %b : i64
    }
    default {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  //===-- key names ---------------------------------------------------------===//

  // Offset of code's name in @names, 0 for none.
  func.func private @name_of(%code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %n = layout.constant @UI_KEY_NAMES
    %in = arith.cmpi ult, %code, %n : i64
    %r = scf.if %in -> (i64) {
      %t = llvm.mlir.addressof @name_off : !llvm.ptr
      %p = llvm.getelementptr %t[%code] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %o = llvm.load %p : !llvm.ptr -> i16
      %v = arith.extui %o : i16 to i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @ui_key_name(%code: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %o = func.call @name_of(%code) : (i64) -> i64
    %has = arith.cmpi ne, %o, %c0 : i64
    %b = llvm.mlir.addressof @names : !llvm.ptr
    %p = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = arith.select %has, %p, %null : !llvm.ptr
    return %r : !llvm.ptr
  }

  // ASCII upper case folded to lower case.
  func.func private @fold(%c: i8) -> i8 {
    %ua = arith.constant 65 : i8
    %uz = arith.constant 90 : i8
    %d = arith.constant 32 : i8
    %ge = arith.cmpi uge, %c, %ua : i8
    %le = arith.cmpi ule, %c, %uz : i8
    %up = arith.andi %ge, %le : i1
    %lc = arith.addi %c, %d : i8
    %r = arith.select %up, %lc, %c : i8
    return %r : i8
  }

  // The name at offset o is name[0, len) ignoring ASCII case.
  func.func private @name_is(%o: i64, %name: !llvm.ptr, %len: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = arith.constant 0 : i8
    %true_init = arith.constant true
    %b = llvm.mlir.addressof @names : !llvm.ptr
    %s = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    // Compares up to len bytes; the name's NUL ends a shorter one first.
    %r:2 = scf.while (%i = %c0, %same = %true_init) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi ult, %i, %len : i64
      %go = arith.andi %more, %same : i1
      scf.condition(%go) %i, %same : i64, i1
    } do {
    ^bb0(%i2: i64, %s2: i1):
      %pa = llvm.getelementptr %s[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pb = llvm.getelementptr %name[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %a = llvm.load %pa : !llvm.ptr -> i8
      %bb = llvm.load %pb : !llvm.ptr -> i8
      %fa = func.call @fold(%a) : (i8) -> i8
      %fb = func.call @fold(%bb) : (i8) -> i8
      %eq = arith.cmpi eq, %fa, %fb : i8
      %live = arith.cmpi ne, %a, %z : i8
      %ok = arith.andi %eq, %live : i1
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3, %ok : i64, i1
    }
    %pe = llvm.getelementptr %s[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %e = scf.if %r#1 -> (i1) {
      %t = llvm.load %pe : !llvm.ptr -> i8
      %end = arith.cmpi eq, %t, %z : i8
      scf.yield %end : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %e : i1
  }

  func.func @ui_key_lookup(%name: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %n = layout.constant @UI_KEY_NAMES
    %r = scf.for %code = %c0 to %n step %c1 iter_args(%found = %enoent) -> (i64) : i64 {
      %open = arith.cmpi slt, %found, %c0 : i64
      %o = func.call @name_of(%code) : (i64) -> i64
      %named = arith.cmpi ne, %o, %c0 : i64
      %look = arith.andi %open, %named : i1
      %x = scf.if %look -> (i64) {
        %m = func.call @name_is(%o, %name, %len) : (i64, !llvm.ptr, i64) -> i1
        %v = arith.select %m, %code, %found : i64
        scf.yield %v : i64
      } else {
        scf.yield %found : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  //===-- composition -------------------------------------------------------===//

  func.func @ui_accent_char(%accent: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %ok = arith.cmpi ule, %accent, %c5 : i64
    %r = scf.if %ok -> (i64) {
      %t = llvm.mlir.addressof @spacing : !llvm.ptr
      %p = llvm.getelementptr %t[%accent] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %v = arith.extui %b : i8 to i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @ui_compose(%accent: i64, %cp: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c26 = arith.constant 26 : i64
    %c52 = arith.constant 52 : i64
    %c65 = arith.constant 65 : i64
    %c90 = arith.constant 90 : i64
    %c97 = arith.constant 97 : i64
    %c122 = arith.constant 122 : i64
    %sp = arith.constant 32 : i64
    %a1 = arith.cmpi uge, %accent, %c1 : i64
    %a5 = arith.cmpi ule, %accent, %c5 : i64
    %aok = arith.andi %a1, %a5 : i1
    %u0 = arith.cmpi uge, %cp, %c65 : i64
    %u1 = arith.cmpi ule, %cp, %c90 : i64
    %upper = arith.andi %u0, %u1 : i1
    %l0 = arith.cmpi uge, %cp, %c97 : i64
    %l1 = arith.cmpi ule, %cp, %c122 : i64
    %lower = arith.andi %l0, %l1 : i1
    %letter = arith.ori %upper, %lower : i1
    %space = arith.cmpi eq, %cp, %sp : i64
    %look = arith.andi %aok, %letter : i1
    %r = scf.if %look -> (i64) {
      %ui = arith.subi %cp, %c65 : i64
      %li0 = arith.subi %cp, %c97 : i64
      %li = arith.addi %li0, %c26 : i64
      %col = arith.select %upper, %ui, %li : i64
      %row0 = arith.subi %accent, %c1 : i64
      %row = arith.muli %row0, %c52 : i64
      %i = arith.addi %row, %col : i64
      %t = llvm.mlir.addressof @compose : !llvm.ptr
      %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %v = arith.extui %b : i8 to i64
      scf.yield %v : i64
    } else {
      %sa = arith.andi %aok, %space : i1
      %v = scf.if %sa -> (i64) {
        %ch = func.call @ui_accent_char(%accent) : (i64) -> i64
        scf.yield %ch : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }
}
