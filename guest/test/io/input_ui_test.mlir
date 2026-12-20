// The native UI event model (io/ui.mlir), its keymap and dead-key
// composition (io/uikeymap.mlir) and the evdev frame assembly
// (io/uidev.mlir), driven with synthetic events on test-owned evdev
// states (no device; verify case `base`, where no input device feeds the
// UI and nothing else reads the character queue).  Each event-checking
// step's failure code is its base plus 1 + the index of the first
// mismatching event (n + 1: an event too many).
//
// Shared with guest/test/virtio/vinputio_test.mlir:
//   t_ui_check(target, want, n) -> 0 | 1 + index of the first mismatch |
//       n + 1: the target's queued events against n rows {type, code,
//       value (text: its UTF-8 bytes, little endian), dx, dy, mods} (i32)
//   t_ui_chars(want, n, source) -> the same for the character queue
//       holding exactly the n bytes of want from source
//   t_ui_drain()                    empties the character queue
//
//   test_ui_keymap      every printable US key (keypad with and without
//                       NumLock, shift / caps interplay), keypad
//                       navigation codes, modifier bits, composition
//   test_ui_key_names   key names round-trip through ui_key_lookup
//   test_ui_compose     dead-key sequences into the character queue
//   test_ui_focus       focus, text input, target limits, atomic UTF-8
//   test_ui_mods        seat modifiers across two keyboards incl. Meta,
//                       caps / num lock reports, keypad keys by NumLock
//   test_ui_repeat      software key repeat: delay, period, release,
//                       modifiers do not repeat, focus change ends it
//   test_ui_route       a focused target gets every key, text, motion,
//                       button (click counts) and wheel event; the console
//                       gets the text again after the target closes
//   test_uidev_frames   frames applied at SYN_REPORT, motion and wheel
//                       coalescing with button and key order kept,
//                       SYN_DROPPED and overflow resynchronization, axis
//                       totals, clamping, absolute normalization
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @uidev_event(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @uidev_key(!llvm.ptr, i64) -> i64
  llvm.func @uidev_axis(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @ui_keymap(i64, i64) -> i64
  llvm.func @ui_key_nav(i64, i64) -> i64
  llvm.func @ui_key_mod(i64) -> i64
  llvm.func @ui_key_name(i64) -> !llvm.ptr
  llvm.func @ui_key_lookup(!llvm.ptr, i64) -> i64
  llvm.func @ui_key(i64, i64, i64) -> i64
  llvm.func @ui_mods() -> i64
  llvm.func @ui_button(i64, i64, i64)
  llvm.func @ui_wheel(i64, i64, i64)
  llvm.func @ui_pointer_rel(i64, i64, i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @ui_compose(i64, i64) -> i64
  llvm.func @ui_accent_char(i64) -> i64
  llvm.func @ui_target_open() -> i64
  llvm.func @ui_target_close(i64) -> i64
  llvm.func @ui_focus(i64) -> i64
  llvm.func @ui_text_input(i64, i64) -> i64
  llvm.func @ui_event_next(i64, !llvm.ptr, i64) -> i64
  llvm.func @ui_pointer_abs(i64, i64, i64)
  llvm.func @ui_pointer(!llvm.ptr) -> i64
  llvm.func @input_read_event(i64) -> i64
  llvm.func @input_push(i64, i64)
  llvm.func @input_dropped() -> i64
  llvm.mlir.global internal constant @km_rows(dense<[0, 2, 0, 49, 0, 2, 1, 33, 0, 2, 4, 49, 0, 2, 5, 33, 0, 2, 512, 49, 0, 3, 0, 50, 0, 3, 1, 64, 0, 3, 4, 50, 0, 3, 5, 64, 0, 3, 512, 50, 0, 4, 0, 51, 0, 4, 1, 35, 0, 4, 4, 51, 0, 4, 5, 35, 0, 4, 512, 51, 0, 5, 0, 52, 0, 5, 1, 36, 0, 5, 4, 52, 0, 5, 5, 36, 0, 5, 512, 52, 0, 6, 0, 53, 0, 6, 1, 37, 0, 6, 4, 53, 0, 6, 5, 37, 0, 6, 512, 53, 0, 7, 0, 54, 0, 7, 1, 94, 0, 7, 4, 54, 0, 7, 5, 94, 0, 7, 512, 54, 0, 8, 0, 55, 0, 8, 1, 38, 0, 8, 4, 55, 0, 8, 5, 38, 0, 8, 512, 55, 0, 9, 0, 56, 0, 9, 1, 42, 0, 9, 4, 56, 0, 9, 5, 42, 0, 9, 512, 56, 0, 10, 0, 57, 0, 10, 1, 40, 0, 10, 4, 57, 0, 10, 5, 40, 0, 10, 512, 57, 0, 11, 0, 48, 0, 11, 1, 41, 0, 11, 4, 48, 0, 11, 5, 41, 0, 11, 512, 48, 0, 12, 0, 45, 0, 12, 1, 95, 0, 12, 4, 45, 0, 12, 5, 95, 0, 12, 512, 45, 0, 13, 0, 61, 0, 13, 1, 43, 0, 13, 4, 61, 0, 13, 5, 43, 0, 13, 512, 61, 0, 16, 0, 113, 0, 16, 1, 81, 0, 16, 4, 81, 0, 16, 5, 113, 0, 16, 512, 113, 0, 17, 0, 119, 0, 17, 1, 87, 0, 17, 4, 87, 0, 17, 5, 119, 0, 17, 512, 119, 0, 18, 0, 101, 0, 18, 1, 69, 0, 18, 4, 69, 0, 18, 5, 101, 0, 18, 512, 101, 0, 19, 0, 114, 0, 19, 1, 82, 0, 19, 4, 82, 0, 19, 5, 114, 0, 19, 512, 114, 0, 20, 0, 116, 0, 20, 1, 84, 0, 20, 4, 84, 0, 20, 5, 116, 0, 20, 512, 116, 0, 21, 0, 121, 0, 21, 1, 89, 0, 21, 4, 89, 0, 21, 5, 121, 0, 21, 512, 121, 0, 22, 0, 117, 0, 22, 1, 85, 0, 22, 4, 85, 0, 22, 5, 117, 0, 22, 512, 117, 0, 23, 0, 105, 0, 23, 1, 73, 0, 23, 4, 73, 0, 23, 5, 105, 0, 23, 512, 105, 0, 24, 0, 111, 0, 24, 1, 79, 0, 24, 4, 79, 0, 24, 5, 111, 0, 24, 512, 111, 0, 25, 0, 112, 0, 25, 1, 80, 0, 25, 4, 80, 0, 25, 5, 112, 0, 25, 512, 112, 0, 26, 0, 91, 0, 26, 1, 123, 0, 26, 4, 91, 0, 26, 5, 123, 0, 26, 512, 91, 0, 27, 0, 93, 0, 27, 1, 125, 0, 27, 4, 93, 0, 27, 5, 125, 0, 27, 512, 93, 0, 30, 0, 97, 0, 30, 1, 65, 0, 30, 4, 65, 0, 30, 5, 97, 0, 30, 512, 97, 0, 31, 0, 115, 0, 31, 1, 83, 0, 31, 4, 83, 0, 31, 5, 115, 0, 31, 512, 115, 0, 32, 0, 100, 0, 32, 1, 68, 0, 32, 4, 68, 0, 32, 5, 100, 0, 32, 512, 100, 0, 33, 0, 102, 0, 33, 1, 70, 0, 33, 4, 70, 0, 33, 5, 102, 0, 33, 512, 102, 0, 34, 0, 103, 0, 34, 1, 71, 0, 34, 4, 71, 0, 34, 5, 103, 0, 34, 512, 103, 0, 35, 0, 104, 0, 35, 1, 72, 0, 35, 4, 72, 0, 35, 5, 104, 0, 35, 512, 104, 0, 36, 0, 106, 0, 36, 1, 74, 0, 36, 4, 74, 0, 36, 5, 106, 0, 36, 512, 106, 0, 37, 0, 107, 0, 37, 1, 75, 0, 37, 4, 75, 0, 37, 5, 107, 0, 37, 512, 107, 0, 38, 0, 108, 0, 38, 1, 76, 0, 38, 4, 76, 0, 38, 5, 108, 0, 38, 512, 108, 0, 39, 0, 59, 0, 39, 1, 58, 0, 39, 4, 59, 0, 39, 5, 58, 0, 39, 512, 59, 0, 40, 0, 39, 0, 40, 1, 34, 0, 40, 4, 39, 0, 40, 5, 34, 0, 40, 512, 39, 0, 41, 0, 96, 0, 41, 1, 126, 0, 41, 4, 96, 0, 41, 5, 126, 0, 41, 512, 96, 0, 43, 0, 92, 0, 43, 1, 124, 0, 43, 4, 92, 0, 43, 5, 124, 0, 43, 512, 92, 0, 44, 0, 122, 0, 44, 1, 90, 0, 44, 4, 90, 0, 44, 5, 122, 0, 44, 512, 122, 0, 45, 0, 120, 0, 45, 1, 88, 0, 45, 4, 88, 0, 45, 5, 120, 0, 45, 512, 120, 0, 46, 0, 99, 0, 46, 1, 67, 0, 46, 4, 67, 0, 46, 5, 99, 0, 46, 512, 99, 0, 47, 0, 118, 0, 47, 1, 86, 0, 47, 4, 86, 0, 47, 5, 118, 0, 47, 512, 118, 0, 48, 0, 98, 0, 48, 1, 66, 0, 48, 4, 66, 0, 48, 5, 98, 0, 48, 512, 98, 0, 49, 0, 110, 0, 49, 1, 78, 0, 49, 4, 78, 0, 49, 5, 110, 0, 49, 512, 110, 0, 50, 0, 109, 0, 50, 1, 77, 0, 50, 4, 77, 0, 50, 5, 109, 0, 50, 512, 109, 0, 51, 0, 44, 0, 51, 1, 60, 0, 51, 4, 44, 0, 51, 5, 60, 0, 51, 512, 44, 0, 52, 0, 46, 0, 52, 1, 62, 0, 52, 4, 46, 0, 52, 5, 62, 0, 52, 512, 46, 0, 53, 0, 47, 0, 53, 1, 63, 0, 53, 4, 47, 0, 53, 5, 63, 0, 53, 512, 47, 0, 86, 0, 60, 0, 86, 1, 62, 0, 86, 4, 60, 0, 86, 5, 62, 0, 86, 512, 60, 0, 57, 0, 32, 0, 57, 1, 32, 0, 57, 4, 32, 0, 57, 5, 32, 0, 57, 512, 32, 0, 14, 0, 8, 0, 14, 1, 8, 0, 15, 0, 9, 0, 15, 1, 9, 0, 28, 0, 10, 0, 28, 1, 10, 0, 96, 0, 10, 0, 96, 1, 10, 0, 71, 512, 55, 0, 71, 1, 55, 0, 71, 0, 0, 0, 71, 513, 0, 0, 72, 512, 56, 0, 72, 1, 56, 0, 72, 0, 0, 0, 72, 513, 0, 0, 73, 512, 57, 0, 73, 1, 57, 0, 73, 0, 0, 0, 73, 513, 0, 0, 75, 512, 52, 0, 75, 1, 52, 0, 75, 0, 0, 0, 75, 513, 0, 0, 76, 512, 53, 0, 76, 1, 53, 0, 76, 0, 0, 0, 76, 513, 0, 0, 77, 512, 54, 0, 77, 1, 54, 0, 77, 0, 0, 0, 77, 513, 0, 0, 79, 512, 49, 0, 79, 1, 49, 0, 79, 0, 0, 0, 79, 513, 0, 0, 80, 512, 50, 0, 80, 1, 50, 0, 80, 0, 0, 0, 80, 513, 0, 0, 81, 512, 51, 0, 81, 1, 51, 0, 81, 0, 0, 0, 81, 513, 0, 0, 82, 512, 48, 0, 82, 1, 48, 0, 82, 0, 0, 0, 82, 513, 0, 0, 83, 512, 46, 0, 83, 1, 46, 0, 83, 0, 0, 0, 83, 513, 0, 0, 55, 0, 42, 0, 55, 1, 42, 0, 55, 512, 42, 0, 55, 513, 42, 0, 98, 0, 47, 0, 98, 1, 47, 0, 98, 512, 47, 0, 98, 513, 47, 0, 74, 0, 45, 0, 74, 1, 45, 0, 74, 512, 45, 0, 74, 513, 45, 0, 78, 0, 43, 0, 78, 1, 43, 0, 78, 512, 43, 0, 78, 513, 43, 0, 117, 0, 61, 0, 117, 1, 61, 0, 117, 512, 61, 0, 117, 513, 61, 0, 121, 0, 46, 0, 121, 1, 46, 0, 121, 512, 46, 0, 121, 513, 46, 0, 179, 0, 40, 0, 179, 1, 40, 0, 179, 512, 40, 0, 179, 513, 40, 0, 180, 0, 41, 0, 180, 1, 41, 0, 180, 512, 41, 0, 180, 513, 41, 0, 118, 0, 177, 0, 118, 512, 177, 0, 46, 8, 3, 0, 44, 8, 26, 0, 30, 9, 1, 0, 2, 8, 49, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 29, 0, 0, 0, 29, 1, 0, 0, 42, 0, 0, 0, 42, 1, 0, 0, 54, 0, 0, 0, 54, 1, 0, 0, 56, 0, 0, 0, 56, 1, 0, 0, 58, 0, 0, 0, 58, 1, 0, 0, 59, 0, 0, 0, 59, 1, 0, 0, 68, 0, 0, 0, 68, 1, 0, 0, 69, 0, 0, 0, 69, 1, 0, 0, 70, 0, 0, 0, 70, 1, 0, 0, 87, 0, 0, 0, 87, 1, 0, 0, 88, 0, 0, 0, 88, 1, 0, 0, 97, 0, 0, 0, 97, 1, 0, 0, 100, 0, 0, 0, 100, 1, 0, 0, 102, 0, 0, 0, 102, 1, 0, 0, 103, 0, 0, 0, 103, 1, 0, 0, 104, 0, 0, 0, 104, 1, 0, 0, 105, 0, 0, 0, 105, 1, 0, 0, 106, 0, 0, 0, 106, 1, 0, 0, 107, 0, 0, 0, 107, 1, 0, 0, 108, 0, 0, 0, 108, 1, 0, 0, 109, 0, 0, 0, 109, 1, 0, 0, 110, 0, 0, 0, 110, 1, 0, 0, 111, 0, 0, 0, 111, 1, 0, 0, 113, 0, 0, 0, 113, 1, 0, 0, 114, 0, 0, 0, 114, 1, 0, 0, 115, 0, 0, 0, 115, 1, 0, 0, 116, 0, 0, 0, 116, 1, 0, 0, 119, 0, 0, 0, 119, 1, 0, 0, 125, 0, 0, 0, 125, 1, 0, 0, 126, 0, 0, 0, 126, 1, 0, 0, 127, 0, 0, 0, 127, 1, 0, 0, 183, 0, 0, 0, 183, 1, 0, 0, 194, 0, 0, 0, 194, 1, 0, 0, 224, 0, 0, 0, 224, 1, 0, 0, 248, 0, 0, 0, 248, 1, 0, 0, 600, 0, 0, 0, 600, 1, 0, 0, 40, 64, 1114114, 0, 40, 65, 1114117, 0, 41, 64, 1114113, 0, 41, 66, 1114116, 0, 7, 64, 1114115, 0, 7, 65, 1114115, 0, 30, 64, 97, 0, 86, 64, 60, 1, 2, 101, 233, 1, 2, 69, 201, 1, 5, 121, 255, 1, 5, 89, 0, 1, 4, 78, 209, 1, 1, 98, 0, 1, 3, 32, 94, 1, 5, 32, 34, 1, 1, 32, 96, 1, 0, 97, 0, 1, 6, 97, 0, 1, 2, 49, 0, 1, 3, 111, 244, 2, 71, 0, 102, 2, 71, 512, 71, 2, 71, 513, 102, 2, 71, 1, 71, 2, 72, 0, 103, 2, 72, 512, 72, 2, 72, 513, 103, 2, 72, 1, 72, 2, 73, 0, 104, 2, 73, 512, 73, 2, 73, 513, 104, 2, 73, 1, 73, 2, 75, 0, 105, 2, 75, 512, 75, 2, 75, 513, 105, 2, 75, 1, 75, 2, 77, 0, 106, 2, 77, 512, 77, 2, 77, 513, 106, 2, 77, 1, 77, 2, 79, 0, 107, 2, 79, 512, 79, 2, 79, 513, 107, 2, 79, 1, 79, 2, 80, 0, 108, 2, 80, 512, 80, 2, 80, 513, 108, 2, 80, 1, 80, 2, 81, 0, 109, 2, 81, 512, 81, 2, 81, 513, 109, 2, 81, 1, 81, 2, 82, 0, 110, 2, 82, 512, 82, 2, 82, 513, 110, 2, 82, 1, 82, 2, 83, 0, 111, 2, 83, 512, 83, 2, 83, 513, 111, 2, 83, 1, 83, 2, 76, 0, 76, 2, 74, 0, 74, 2, 78, 0, 78, 2, 55, 0, 55, 2, 30, 0, 30, 2, 105, 0, 105, 3, 42, 0, 1, 3, 54, 0, 2, 3, 58, 0, 4, 3, 29, 0, 8, 3, 97, 0, 16, 3, 56, 0, 32, 3, 100, 0, 64, 3, 125, 0, 128, 3, 126, 0, 256, 3, 69, 0, 512, 3, 30, 0, 0, 3, 70, 0, 0, 3, 1, 0, 0]> : tensor<1964xi32>) {addr_space = 0 : i32} : !llvm.array<1964 x i32>
  llvm.mlir.global internal constant @ks(dense<[1, 100, 1, 0, 0, 0, 1, 40, 1, 0, 0, 0, 1, 40, 0, 0, 0, 0, 1, 100, 0, 0, 0, 0, 1, 18, 1, 0, 0, 0, 1, 18, 0, 0, 0, 0, 1, 42, 1, 0, 0, 0, 1, 100, 1, 0, 0, 0, 1, 40, 1, 0, 0, 0, 1, 40, 0, 0, 0, 0, 1, 100, 0, 0, 0, 0, 1, 42, 0, 0, 0, 0, 1, 22, 1, 0, 0, 0, 1, 22, 0, 0, 0, 0, 1, 100, 1, 0, 0, 0, 1, 41, 1, 0, 0, 0, 1, 41, 0, 0, 0, 0, 1, 100, 0, 0, 0, 0, 1, 57, 1, 0, 0, 0, 1, 57, 0, 0, 0, 0, 1, 100, 1, 0, 0, 0, 1, 7, 1, 0, 0, 0, 1, 7, 0, 0, 0, 0, 1, 100, 0, 0, 0, 0, 1, 45, 1, 0, 0, 0, 1, 45, 0, 0, 0, 0, 1, 100, 1, 0, 0, 0, 1, 40, 1, 0, 0, 0, 1, 40, 0, 0, 0, 0, 1, 100, 0, 0, 0, 0, 1, 42, 1, 0, 0, 0, 1, 18, 1, 0, 0, 0, 1, 18, 0, 0, 0, 0, 1, 42, 0, 0, 0, 0, 1, 100, 1, 0, 0, 0, 1, 40, 1, 0, 0, 0, 1, 40, 0, 0, 0, 0, 1, 100, 0, 0, 0, 0, 1, 28, 1, 0, 0, 0, 1, 28, 0, 0, 0, 0, 1, 100, 1, 0, 0, 0, 1, 40, 1, 0, 0, 0, 1, 40, 0, 0, 0, 0, 1, 100, 0, 0, 0, 0, 1, 100, 1, 0, 0, 0, 1, 41, 1, 0, 0, 0, 1, 41, 0, 0, 0, 0, 1, 100, 0, 0, 0, 0, 1, 30, 1, 0, 0, 0, 1, 30, 0, 0, 0, 0]> : tensor<300xi32>) {addr_space = 0 : i32} : !llvm.array<300 x i32>
  llvm.mlir.global internal constant @kb(dense<[-61, -87, -61, -68, 96, 94, 120, -61, -119, 10, 39, -61, -96]> : tensor<13xi8>) {addr_space = 0 : i32} : !llvm.array<13 x i8>
  llvm.mlir.global internal constant @q0s(dense<[1, 16, 1, 0, 0, 0, 1, 16, 0, 0, 0, 0]> : tensor<12xi32>) {addr_space = 0 : i32} : !llvm.array<12 x i32>
  llvm.mlir.global internal constant @q0w(dense<[1, 16, 1, 0, 0, 0, 2, 1, 113, 0, 0, 0, 1, 16, 0, 0, 0, 0]> : tensor<18xi32>) {addr_space = 0 : i32} : !llvm.array<18 x i32>
  llvm.mlir.global internal constant @w0s(dense<[1, 17, 1, 0, 0, 0, 1, 17, 0, 0, 0, 0]> : tensor<12xi32>) {addr_space = 0 : i32} : !llvm.array<12 x i32>
  llvm.mlir.global internal constant @w0w(dense<[1, 17, 1, 0, 0, 0, 1, 17, 0, 0, 0, 0]> : tensor<12xi32>) {addr_space = 0 : i32} : !llvm.array<12 x i32>
  llvm.mlir.global internal constant @d0s(dense<[1, 100, 1, 0, 0, 0, 1, 40, 1, 0, 0, 0, 1, 40, 0, 0, 0, 0, 1, 100, 0, 0, 0, 0]> : tensor<24xi32>) {addr_space = 0 : i32} : !llvm.array<24 x i32>
  llvm.mlir.global internal constant @d0w(dense<[1, 100, 1, 0, 0, 64, 1, 40, 1, 0, 0, 64, 1, 40, 0, 0, 0, 64, 1, 100, 0, 0, 0, 0]> : tensor<24xi32>) {addr_space = 0 : i32} : !llvm.array<24 x i32>
  llvm.mlir.global internal constant @es(dense<[1, 18, 1, 0, 0, 0, 1, 18, 0, 0, 0, 0]> : tensor<12xi32>) {addr_space = 0 : i32} : !llvm.array<12 x i32>
  llvm.mlir.global internal constant @eb(dense<[101]> : tensor<1xi8>) {addr_space = 0 : i32} : !llvm.array<1 x i8>
  llvm.mlir.global internal constant @us(dense<[1, 100, 1, 0, 0, 0, 1, 40, 1, 0, 0, 0, 1, 40, 0, 0, 0, 0, 1, 100, 0, 0, 0, 0, 1, 18, 1, 0, 0, 0, 1, 18, 0, 0, 0, 0]> : tensor<36xi32>) {addr_space = 0 : i32} : !llvm.array<36 x i32>
  llvm.mlir.global internal constant @ub(dense<[120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120]> : tensor<255xi8>) {addr_space = 0 : i32} : !llvm.array<255 x i8>
  llvm.mlir.global internal constant @f0s(dense<[2, 0, 5, 2, 1, -3]> : tensor<6xi32>) {addr_space = 0 : i32} : !llvm.array<6 x i32>
  llvm.mlir.global internal constant @f1s(dense<[0, 0, 0]> : tensor<3xi32>) {addr_space = 0 : i32} : !llvm.array<3 x i32>
  llvm.mlir.global internal constant @f1w(dense<[3, 0, 0, 5, -3, 0]> : tensor<6xi32>) {addr_space = 0 : i32} : !llvm.array<6 x i32>
  llvm.mlir.global internal constant @f2s(dense<[2, 0, 2, 0, 0, 0, 2, 0, 2, 0, 0, 0, 2, 0, 2, 0, 0, 0, 2, 0, 2, 0, 0, 0, 1, 272, 1, 0, 0, 0, 2, 0, 1, 2, 1, 1, 0, 0, 0, 2, 0, 1, 2, 1, 1, 0, 0, 0, 1, 272, 0, 0, 0, 0, 2, 8, 1, 0, 0, 0, 2, 8, 1, 0, 0, 0, 2, 8, -3, 0, 0, 0, 2, 6, 1, 0, 0, 0, 2, 0, 3, 1, 273, 1, 0, 0, 0, 1, 273, 0, 0, 0, 0]> : tensor<93xi32>) {addr_space = 0 : i32} : !llvm.array<93 x i32>
  llvm.mlir.global internal constant @f2w(dense<[3, 0, 0, 8, 0, 0, 4, 272, 1, 1, 0, 0, 3, 0, 0, 2, 2, 0, 4, 272, 0, 1, 0, 0, 5, 0, 0, 1, -1, 0, 3, 0, 0, 3, 0, 0, 4, 273, 1, 1, 0, 0, 4, 273, 0, 1, 0, 0]> : tensor<48xi32>) {addr_space = 0 : i32} : !llvm.array<48 x i32>
  llvm.mlir.global internal constant @f3s(dense<[1, 30, 1, 0, 0, 0, 1, 30, 2, 0, 0, 0, 1, 30, 0, 0, 0, 0, 1, 30, 0, 0, 0, 0, 1, 42, 1, 1, 30, 1, 0, 0, 0, 1, 30, 0, 1, 42, 0, 0, 0, 0]> : tensor<42xi32>) {addr_space = 0 : i32} : !llvm.array<42 x i32>
  llvm.mlir.global internal constant @f3w(dense<[1, 30, 1, 0, 0, 0, 2, 1, 97, 0, 0, 0, 1, 30, 0, 0, 0, 0, 1, 42, 1, 0, 0, 1, 1, 30, 1, 0, 0, 1, 2, 1, 65, 0, 0, 1, 1, 30, 0, 0, 0, 1, 1, 42, 0, 0, 0, 0]> : tensor<48xi32>) {addr_space = 0 : i32} : !llvm.array<48 x i32>
  llvm.mlir.global internal constant @f4s(dense<[1, 48, 1, 0, 0, 0, 1, 29, 1, 0, 0, 0, 2, 0, 4, 0, 3, 0]> : tensor<18xi32>) {addr_space = 0 : i32} : !llvm.array<18 x i32>
  llvm.mlir.global internal constant @f4w(dense<[1, 48, 1, 0, 0, 0, 2, 1, 98, 0, 0, 0, 1, 29, 1, 0, 0, 8, 1, 29, 0, 0, 0, 0, 1, 48, 0, 0, 0, 0]> : tensor<30xi32>) {addr_space = 0 : i32} : !llvm.array<30 x i32>
  llvm.mlir.global internal constant @f5s(dense<[2, 0, 7, 0, 0, 0]> : tensor<6xi32>) {addr_space = 0 : i32} : !llvm.array<6 x i32>
  llvm.mlir.global internal constant @f6s(dense<[2, 0, 1, 0, 0, 0, 1, 48, 2, 0, 0, 0, 1, 48, 0, 0, 0, 0]> : tensor<18xi32>) {addr_space = 0 : i32} : !llvm.array<18 x i32>
  llvm.mlir.global internal constant @f6w(dense<[3, 0, 0, 1, 0, 0, 1, 48, 1, 0, 0, 0, 2, 1, 98, 0, 0, 0, 1, 48, 0, 0, 0, 0]> : tensor<24xi32>) {addr_space = 0 : i32} : !llvm.array<24 x i32>
  llvm.mlir.global internal constant @f7s(dense<[2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 0, 0, 0]> : tensor<102xi32>) {addr_space = 0 : i32} : !llvm.array<102 x i32>
  llvm.mlir.global internal constant @f8s(dense<[2, 1, 2, 0, 0, 0]> : tensor<6xi32>) {addr_space = 0 : i32} : !llvm.array<6 x i32>
  llvm.mlir.global internal constant @f8w(dense<[3, 0, 0, 0, 2, 0]> : tensor<6xi32>) {addr_space = 0 : i32} : !llvm.array<6 x i32>
  llvm.mlir.global internal constant @f9s(dense<[2, 0, -5000, 0, 0, 0]> : tensor<6xi32>) {addr_space = 0 : i32} : !llvm.array<6 x i32>
  llvm.mlir.global internal constant @f9w(dense<[3, 0, 0, -338, 0, 0]> : tensor<6xi32>) {addr_space = 0 : i32} : !llvm.array<6 x i32>
  llvm.mlir.global internal constant @f10s(dense<[2, 0, 100000, 2, 1, 100000, 0, 0, 0]> : tensor<9xi32>) {addr_space = 0 : i32} : !llvm.array<9 x i32>
  llvm.mlir.global internal constant @f10w(dense<[3, 0, 0, 639, 239, 0]> : tensor<6xi32>) {addr_space = 0 : i32} : !llvm.array<6 x i32>
  llvm.mlir.global internal constant @a0s(dense<[3, 0, 32767, 3, 1, 0, 0, 0, 0]> : tensor<9xi32>) {addr_space = 0 : i32} : !llvm.array<9 x i32>
  llvm.mlir.global internal constant @a0w(dense<[3, 0, 0, 0, -479, 0]> : tensor<6xi32>) {addr_space = 0 : i32} : !llvm.array<6 x i32>
  llvm.mlir.global internal constant @a1s(dense<[3, 0, 16384, 3, 1, 16384, 0, 0, 0]> : tensor<9xi32>) {addr_space = 0 : i32} : !llvm.array<9 x i32>
  llvm.mlir.global internal constant @a1w(dense<[3, 0, 0, -320, 239, 0]> : tensor<6xi32>) {addr_space = 0 : i32} : !llvm.array<6 x i32>

llvm.mlir.global internal constant @mod_steps(dense<[0, 125, 1, 0, 1, 126, 1, 0, 0, 125, 0, 0, 1, 126, 0, 0, 0, 42, 1, 0, 1, 30, 1, 0, 1, 30, 0, 0, 1, 42, 1, 0, 0, 42, 0, 0, 1, 42, 0, 0, 0, 56, 1, 0, 0, 97, 1, 0, 0, 100, 1, 0, 0, 56, 0, 0, 0, 97, 0, 0, 0, 100, 0, 0, 0, 58, 1, 262148, 0, 58, 0, 0, 1, 30, 1, 0, 1, 30, 0, 0, 0, 58, 1, 4, 0, 58, 0, 0, 0, 69, 1, 33554944, 0, 69, 0, 0, 0, 71, 1, 0, 0, 71, 0, 0, 0, 42, 1, 0, 0, 72, 1, 0, 0, 72, 0, 0, 0, 42, 0, 0, 0, 69, 1, 512, 0, 69, 0, 0, 0, 75, 1, 0, 1, 69, 1, 33554944, 1, 69, 0, 0, 0, 75, 0, 0, 0, 69, 1, 512, 0, 69, 0, 0, 0, 83, 1, 0, 0, 83, 0, 0]> : tensor<160xi32>) {addr_space = 0 : i32} : !llvm.array<160 x i32>
  llvm.mlir.global internal constant @mod_want(dense<[1, 125, 1, 0, 0, 128, 1, 126, 1, 0, 0, 384, 1, 125, 0, 0, 0, 256, 1, 126, 0, 0, 0, 0, 1, 42, 1, 0, 0, 1, 1, 30, 1, 0, 0, 1, 2, 1, 65, 0, 0, 1, 1, 30, 0, 0, 0, 1, 1, 42, 1, 0, 0, 1, 1, 42, 0, 0, 0, 1, 1, 42, 0, 0, 0, 0, 1, 56, 1, 0, 0, 32, 1, 97, 1, 0, 0, 48, 1, 100, 1, 0, 0, 112, 1, 56, 0, 0, 0, 80, 1, 97, 0, 0, 0, 64, 1, 100, 0, 0, 0, 0, 1, 58, 1, 0, 0, 4, 1, 58, 0, 0, 0, 4, 1, 30, 1, 0, 0, 4, 2, 1, 65, 0, 0, 4, 1, 30, 0, 0, 0, 4, 1, 58, 1, 0, 0, 0, 1, 58, 0, 0, 0, 0, 1, 69, 1, 0, 0, 512, 1, 69, 0, 0, 0, 512, 1, 71, 1, 0, 0, 512, 2, 1, 55, 0, 0, 512, 1, 71, 0, 0, 0, 512, 1, 42, 1, 0, 0, 513, 1, 103, 1, 0, 0, 513, 1, 103, 0, 0, 0, 513, 1, 42, 0, 0, 0, 512, 1, 69, 1, 0, 0, 0, 1, 69, 0, 0, 0, 0, 1, 105, 1, 0, 0, 0, 1, 69, 1, 0, 0, 512, 1, 69, 0, 0, 0, 512, 1, 105, 0, 0, 0, 512, 1, 69, 1, 0, 0, 0, 1, 69, 0, 0, 0, 0, 1, 111, 1, 0, 0, 0, 1, 111, 0, 0, 0, 0]> : tensor<258xi32>) {addr_space = 0 : i32} : !llvm.array<258 x i32>
  llvm.mlir.global internal constant @route_want(dense<[1, 125, 1, 0, 0, 128, 1, 46, 1, 0, 0, 128, 2, 1, 99, 0, 0, 128, 1, 46, 0, 0, 0, 128, 1, 125, 0, 0, 0, 0, 1, 103, 1, 0, 0, 0, 1, 103, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 3, 0, 0, 3, -2, 0, 4, 272, 1, 1, 0, 0, 4, 272, 0, 1, 0, 0, 4, 272, 1, 2, 0, 0, 4, 272, 0, 2, 0, 0, 5, 0, 0, 0, -1, 0, 1, 30, 1, 0, 0, 0, 1, 30, 0, 0, 0, 0]> : tensor<102xi32>) {addr_space = 0 : i32} : !llvm.array<102 x i32>
  llvm.mlir.global internal constant @nm_left("Left\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nm_f5("F5\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nm_return("Return\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nm_returnx("Returnx\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nm_space("space\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nm_a("a\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nm_super("Super_L\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nm_volup("XF86AudioRaiseVolume\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nm_f24("F24\00") {addr_space = 0 : i32}

  // Plays n (type, code, value) triples of tab into the evdev state st.
  func.func private @play(%st: !llvm.ptr, %tab: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %o = arith.muli %i, %c3 : i64
      %p0 = llvm.getelementptr %tab[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i32
      %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i32
      %t32 = llvm.load %p0 : !llvm.ptr -> i32
      %c32 = llvm.load %p1 : !llvm.ptr -> i32
      %v32 = llvm.load %p2 : !llvm.ptr -> i32
      %t = arith.extsi %t32 : i32 to i64
      %c = arith.extsi %c32 : i32 to i64
      %v = arith.extsi %v32 : i32 to i64
      %led = llvm.call @uidev_event(%st, %t, %c, %v) : (!llvm.ptr, i64, i64, i64) -> i64
    }
    return
  }

  // Event ev equals the {type, code, value, dx, dy, mods} row w; a text
  // event's value is its UTF-8 bytes, little endian.
  func.func private @match(%ev: !llvm.ptr, %w: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %ttext = layout.constant @UI_EV_TEXT
    %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
    %m16 = layout.load %ev, @ui_event::@mods : !llvm.ptr -> i16
    %code = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
    %val = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
    %dx = layout.load %ev, @ui_event::@dx : !llvm.ptr -> i32
    %dy = layout.load %ev, @ui_event::@dy : !llvm.ptr -> i32
    %tp = layout.addr %ev, @ui_event::@text[%c0] : !llvm.ptr
    %txt = llvm.load %tp {alignment = 1 : i64} : !llvm.ptr -> i32
    %type = arith.extui %t8 : i8 to i32
    %mods = arith.extui %m16 : i16 to i32
    %tt = arith.trunci %ttext : i64 to i32
    %istext = arith.cmpi eq, %type, %tt : i32
    %value = arith.select %istext, %txt, %val : i32
    %w1 = llvm.getelementptr %w[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %w2 = llvm.getelementptr %w[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %w3 = llvm.getelementptr %w[3] : (!llvm.ptr) -> !llvm.ptr, i32
    %w4 = llvm.getelementptr %w[4] : (!llvm.ptr) -> !llvm.ptr, i32
    %w5 = llvm.getelementptr %w[5] : (!llvm.ptr) -> !llvm.ptr, i32
    %e0 = llvm.load %w : !llvm.ptr -> i32
    %e1 = llvm.load %w1 : !llvm.ptr -> i32
    %e2 = llvm.load %w2 : !llvm.ptr -> i32
    %e3 = llvm.load %w3 : !llvm.ptr -> i32
    %e4 = llvm.load %w4 : !llvm.ptr -> i32
    %e5 = llvm.load %w5 : !llvm.ptr -> i32
    %k0 = arith.cmpi eq, %type, %e0 : i32
    %k1 = arith.cmpi eq, %code, %e1 : i32
    %k2 = arith.cmpi eq, %value, %e2 : i32
    %k3 = arith.cmpi eq, %dx, %e3 : i32
    %k4 = arith.cmpi eq, %dy, %e4 : i32
    %k5 = arith.cmpi eq, %mods, %e5 : i32
    %a0 = arith.andi %k0, %k1 : i1
    %a1 = arith.andi %a0, %k2 : i1
    %a2 = arith.andi %a1, %k3 : i1
    %a3 = arith.andi %a2, %k4 : i1
    %a4 = arith.andi %a3, %k5 : i1
    return %a4 : i1
  }

  // Target t's queued events against the n rows of want: 0, 1 + the index
  // of the first mismatch, or n + 1 when another event follows.
  func.func @t_ui_check(%t: i64, %want: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %clean = arith.cmpi eq, %acc, %c0 : i64
      %x = scf.if %clean -> (i64) {
        %got = llvm.call @ui_event_next(%t, %ev, %c0) : (i64, !llvm.ptr, i64) -> i64
        %have = arith.cmpi eq, %got, %c0 : i64
        %o = arith.muli %i, %c6 : i64
        %w = llvm.getelementptr %want[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %ok = scf.if %have -> (i1) {
          %m = func.call @match(%ev, %w) : (!llvm.ptr, !llvm.ptr) -> i1
          scf.yield %m : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %i1 = arith.addi %i, %c1 : i64
        %y = arith.select %ok, %c0, %i1 : i64
        scf.yield %y : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %x : i64
    }
    %done = arith.cmpi eq, %r, %c0 : i64
    %res = scf.if %done -> (i64) {
      %more = llvm.call @ui_event_next(%t, %ev, %c0) : (i64, !llvm.ptr, i64) -> i64
      %extra = arith.cmpi eq, %more, %c0 : i64
      %n1 = arith.addi %n, %c1 : i64
      %y = arith.select %extra, %n1, %c0 : i64
      scf.yield %y : i64
    } else {
      scf.yield %r : i64
    }
    return %res : i64
  }

  // The character queue holds exactly the n bytes of want from source
  // src: 0, 1 + the index of the first mismatch, or n + 1 for more.
  func.func @t_ui_chars(%want: !llvm.ptr, %n: i64, %src: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %clean = arith.cmpi eq, %acc, %c0 : i64
      %x = scf.if %clean -> (i64) {
        %e = llvm.call @input_read_event(%c0) : (i64) -> i64
        %p = llvm.getelementptr %want[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b8 = llvm.load %p : !llvm.ptr -> i8
        %b = arith.extui %b8 : i8 to i64
        %ss = arith.shli %src, %c8 : i64
        %exp = arith.ori %ss, %b : i64
        %ok = arith.cmpi eq, %e, %exp : i64
        %i1 = arith.addi %i, %c1 : i64
        %y = arith.select %ok, %c0, %i1 : i64
        scf.yield %y : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %x : i64
    }
    %done = arith.cmpi eq, %r, %c0 : i64
    %res = scf.if %done -> (i64) {
      %more = llvm.call @input_read_event(%c0) : (i64) -> i64
      %extra = arith.cmpi sge, %more, %c0 : i64
      %n1 = arith.addi %n, %c1 : i64
      %y = arith.select %extra, %n1, %c0 : i64
      scf.yield %y : i64
    } else {
      scf.yield %r : i64
    }
    return %res : i64
  }

  // Empties the character queue.
  func.func @t_ui_drain() {
    %c0 = arith.constant 0 : i64
    scf.while : () -> () {
      %e = llvm.call @input_read_event(%c0) : (i64) -> i64
      %got = arith.cmpi sge, %e, %c0 : i64
      scf.condition(%got)
    } do {
      scf.yield
    }
    return
  }

  // A zeroed evdev state for device index idx of kind kind; ABS_X and
  // ABS_Y range 0..32767.
  func.func private @new_dev(%idx: i64, %kind: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant 32767 : i64
    %sz = layout.size @uidev
    %st = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    layout.store %idx, %st, @uidev::@index : i64, !llvm.ptr
    layout.store %kind, %st, @uidev::@kind : i64, !llvm.ptr
    %r0 = layout.addr %st, @uidev::@absr[%c0] : !llvm.ptr
    %r1 = layout.addr %st, @uidev::@absr[%c1] : !llvm.ptr
    layout.store %max, %r0, @vin_abs::@max : i64, !llvm.ptr
    layout.store %max, %r1, @vin_abs::@max : i64, !llvm.ptr
    return %st : !llvm.ptr
  }

  // The US layout's text for every printable key: the main block and
  // KEY_102ND plain, shifted, with caps lock (letters only) and caps +
  // shift; Backspace, Tab, Return, KP_Enter; keypad digits and decimal
  // with NumLock xor Shift only, the keypad operators, =, ., ±, ( ) at
  // every level; ctrl + letter; no text from Escape, arrows, navigation,
  // function, modifier, lock and media keys; the AltGr dead keys;
  // composition of the dead keys with letters (precomposed Latin-1) and
  // space (the spacing accent); the navigation key of each keypad key
  // (NumLock off, or on with Shift); the modifier bit of each modifier and
  // lock key.  Rows {0 keymap | 1 compose | 2 nav | 3 mod, a, b, want};
  // the failing row is the code.
  func.func @test_ui_keymap() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %n = arith.constant 491 : i64
    %tab = llvm.mlir.addressof @km_rows : !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %c4 : i64
      %p0 = llvm.getelementptr %tab[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i32
      %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i32
      %p3 = llvm.getelementptr %p0[3] : (!llvm.ptr) -> !llvm.ptr, i32
      %f32 = llvm.load %p0 : !llvm.ptr -> i32
      %a32 = llvm.load %p1 : !llvm.ptr -> i32
      %b32 = llvm.load %p2 : !llvm.ptr -> i32
      %w32 = llvm.load %p3 : !llvm.ptr -> i32
      %f = arith.extsi %f32 : i32 to i64
      %a = arith.extsi %a32 : i32 to i64
      %b = arith.extsi %b32 : i32 to i64
      %w = arith.extsi %w32 : i32 to i64
      %fi = arith.index_cast %f : i64 to index
      %got = scf.index_switch %fi -> i64
      case 0 {
        %k = llvm.call @ui_keymap(%a, %b) : (i64, i64) -> i64
        scf.yield %k : i64
      }
      case 1 {
        %k = llvm.call @ui_compose(%a, %b) : (i64, i64) -> i64
        scf.yield %k : i64
      }
      case 2 {
        %k = llvm.call @ui_key_nav(%a, %b) : (i64, i64) -> i64
        scf.yield %k : i64
      }
      default {
        %k = llvm.call @ui_key_mod(%a) : (i64) -> i64
        scf.yield %k : i64
      }
      %ok = arith.cmpi eq, %got, %w : i64
      %i1 = arith.addi %i, %c1 : i64
      %bad = arith.select %ok, %c0, %i1 : i64
      %had = arith.cmpi ne, %acc, %c0 : i64
      %x = arith.select %had, %acc, %bad : i64
      scf.yield %x : i64
    }
    %ac = llvm.call @ui_accent_char(%c4) : (i64) -> i64
    %tilde = arith.constant 126 : i64
    %acok = arith.cmpi eq, %ac, %tilde : i64
    %e = arith.constant 1000 : i64
    %res = func.call @t_expect(%r, %acok, %e) : (i64, i1, i64) -> i64
    return %res : i64
  }

  // Dead-key composition (io/uikeymap.mlir, io/ui.mlir) typed on an
  // evdev keyboard state with the console focused: the character queue
  // receives each composed character's UTF-8 whole, in order:
  //   AltGr+' e -> é, AltGr+Shift+' u -> ü, AltGr+` space -> `,
  //   AltGr+6 x -> ^ x (no composition), AltGr+' Shift+e -> É (shift
  //   leaves the dead key pending), AltGr+' Enter -> newline (a control
  //   character cancels), AltGr+' AltGr+` a -> ' à (a second dead key).
  func.func @test_ui_compose() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %acc0 = arith.constant 0 : i64
    %kbd = arith.constant 1 : i64
    %st = func.call @new_dev(%c1, %kbd) : (i64, i64) -> !llvm.ptr
    %pf = llvm.call @ui_focus(%c0) : (i64) -> i64
    func.call @t_ui_drain() : () -> ()
    %ksp = llvm.mlir.addressof @ks : !llvm.ptr
    %ksn = arith.constant 100 : i64
    func.call @play(%st, %ksp, %ksn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %kbp = llvm.mlir.addressof @kb : !llvm.ptr
    %kbn = arith.constant 13 : i64
    %ksrc = arith.constant 1 : i64
    %kr = func.call @t_ui_chars(%kbp, %kbn, %ksrc) : (!llvm.ptr, i64, i64) -> i64
    %kok = arith.cmpi eq, %kr, %c0 : i64
    %kc0 = arith.constant 100 : i64
    %kc = arith.addi %kc0, %kr : i64
    %acc1 = func.call @t_expect(%acc0, %kok, %kc) : (i64, i1, i64) -> i64
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    return %acc1 : i64
  }

  // Focus and text input: a target with the focus receives the key and
  // text events and the console nothing; with text input off only keys;
  // moving the focus drops a pending dead key; closed and console targets
  // refuse target operations; at most three targets besides the console;
  // a composed character the character queue has no room for is dropped
  // whole (no stray UTF-8 lead byte).
  func.func @test_ui_focus() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %acc0 = arith.constant 0 : i64
    %kbd = arith.constant 1 : i64
    %st = func.call @new_dev(%c1, %kbd) : (i64, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @t_ui_drain() : () -> ()
    %t = llvm.call @ui_target_open() : () -> i64
    %prev = llvm.call @ui_focus(%t) : (i64) -> i64
    %topen = arith.cmpi sge, %t, %c1 : i64
    %tc = arith.constant 1 : i64
    %acc1 = func.call @t_expect(%acc0, %topen, %tc) : (i64, i1, i64) -> i64
    %pvw = arith.constant 0 : i64
    %pvok = arith.cmpi eq, %prev, %pvw : i64
    %pvc = arith.constant 2 : i64
    %acc2 = func.call @t_expect(%acc1, %pvok, %pvc) : (i64, i1, i64) -> i64
    %q0sp = llvm.mlir.addressof @q0s : !llvm.ptr
    %q0sn = arith.constant 4 : i64
    func.call @play(%st, %q0sp, %q0sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %q0wp = llvm.mlir.addressof @q0w : !llvm.ptr
    %q0wn = arith.constant 3 : i64
    %q0r = func.call @t_ui_check(%t, %q0wp, %q0wn) : (i64, !llvm.ptr, i64) -> i64
    %q0ok = arith.cmpi eq, %q0r, %c0 : i64
    %q0c0 = arith.constant 100 : i64
    %q0c = arith.addi %q0c0, %q0r : i64
    %acc3 = func.call @t_expect(%acc2, %q0ok, %q0c) : (i64, i1, i64) -> i64
    %e0 = func.call @t_ui_chars(%null, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %e0w = arith.constant 0 : i64
    %e0ok = arith.cmpi eq, %e0, %e0w : i64
    %e0c = arith.constant 200 : i64
    %acc4 = func.call @t_expect(%acc3, %e0ok, %e0c) : (i64, i1, i64) -> i64
    %to = llvm.call @ui_text_input(%t, %c0) : (i64, i64) -> i64
    %tow = arith.constant 0 : i64
    %took = arith.cmpi eq, %to, %tow : i64
    %toc = arith.constant 201 : i64
    %acc5 = func.call @t_expect(%acc4, %took, %toc) : (i64, i1, i64) -> i64
    %w0sp = llvm.mlir.addressof @w0s : !llvm.ptr
    %w0sn = arith.constant 4 : i64
    func.call @play(%st, %w0sp, %w0sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %w0wp = llvm.mlir.addressof @w0w : !llvm.ptr
    %w0wn = arith.constant 2 : i64
    %w0r = func.call @t_ui_check(%t, %w0wp, %w0wn) : (i64, !llvm.ptr, i64) -> i64
    %w0ok = arith.cmpi eq, %w0r, %c0 : i64
    %w0c0 = arith.constant 300 : i64
    %w0c = arith.addi %w0c0, %w0r : i64
    %acc6 = func.call @t_expect(%acc5, %w0ok, %w0c) : (i64, i1, i64) -> i64
    %ton = llvm.call @ui_text_input(%t, %c1) : (i64, i64) -> i64
    %tonw = arith.constant 0 : i64
    %tonok = arith.cmpi eq, %ton, %tonw : i64
    %tonc = arith.constant 400 : i64
    %acc7 = func.call @t_expect(%acc6, %tonok, %tonc) : (i64, i1, i64) -> i64
    %d0sp = llvm.mlir.addressof @d0s : !llvm.ptr
    %d0sn = arith.constant 8 : i64
    func.call @play(%st, %d0sp, %d0sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %d0wp = llvm.mlir.addressof @d0w : !llvm.ptr
    %d0wn = arith.constant 4 : i64
    %d0r = func.call @t_ui_check(%t, %d0wp, %d0wn) : (i64, !llvm.ptr, i64) -> i64
    %d0ok = arith.cmpi eq, %d0r, %c0 : i64
    %d0c0 = arith.constant 500 : i64
    %d0c = arith.addi %d0c0, %d0r : i64
    %acc8 = func.call @t_expect(%acc7, %d0ok, %d0c) : (i64, i1, i64) -> i64
    %back = llvm.call @ui_focus(%c0) : (i64) -> i64
    %backok = arith.cmpi eq, %back, %t : i64
    %backc = arith.constant 600 : i64
    %acc9 = func.call @t_expect(%acc8, %backok, %backc) : (i64, i1, i64) -> i64
    %esp = llvm.mlir.addressof @es : !llvm.ptr
    %esn = arith.constant 4 : i64
    func.call @play(%st, %esp, %esn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ebp = llvm.mlir.addressof @eb : !llvm.ptr
    %ebn = arith.constant 1 : i64
    %esrc = arith.constant 1 : i64
    %er = func.call @t_ui_chars(%ebp, %ebn, %esrc) : (!llvm.ptr, i64, i64) -> i64
    %eok = arith.cmpi eq, %er, %c0 : i64
    %ec0 = arith.constant 700 : i64
    %ec = arith.addi %ec0, %er : i64
    %acc10 = func.call @t_expect(%acc9, %eok, %ec) : (i64, i1, i64) -> i64
    %n0 = func.call @t_ui_check(%t, %null, %c0) : (i64, !llvm.ptr, i64) -> i64
    %n0w = arith.constant 0 : i64
    %n0ok = arith.cmpi eq, %n0, %n0w : i64
    %n0c = arith.constant 800 : i64
    %acc11 = func.call @t_expect(%acc10, %n0ok, %n0c) : (i64, i1, i64) -> i64
    %cl = llvm.call @ui_target_close(%t) : (i64) -> i64
    %clw = arith.constant 0 : i64
    %clok = arith.cmpi eq, %cl, %clw : i64
    %clc = arith.constant 900 : i64
    %acc12 = func.call @t_expect(%acc11, %clok, %clc) : (i64, i1, i64) -> i64
    %x1 = llvm.call @ui_event_next(%t, %ev, %c0) : (i64, !llvm.ptr, i64) -> i64
    %x1w = arith.constant -22 : i64
    %x1ok = arith.cmpi eq, %x1, %x1w : i64
    %x1c = arith.constant 901 : i64
    %acc13 = func.call @t_expect(%acc12, %x1ok, %x1c) : (i64, i1, i64) -> i64
    %x2 = llvm.call @ui_focus(%t) : (i64) -> i64
    %x2w = arith.constant -22 : i64
    %x2ok = arith.cmpi eq, %x2, %x2w : i64
    %x2c = arith.constant 902 : i64
    %acc14 = func.call @t_expect(%acc13, %x2ok, %x2c) : (i64, i1, i64) -> i64
    %x3 = llvm.call @ui_target_close(%c0) : (i64) -> i64
    %x3w = arith.constant -22 : i64
    %x3ok = arith.cmpi eq, %x3, %x3w : i64
    %x3c = arith.constant 903 : i64
    %acc15 = func.call @t_expect(%acc14, %x3ok, %x3c) : (i64, i1, i64) -> i64
    %nine = arith.constant 9 : i64
    %x4 = llvm.call @ui_text_input(%nine, %c1) : (i64, i64) -> i64
    %x4w = arith.constant -22 : i64
    %x4ok = arith.cmpi eq, %x4, %x4w : i64
    %x4c = arith.constant 904 : i64
    %acc16 = func.call @t_expect(%acc15, %x4ok, %x4c) : (i64, i1, i64) -> i64
    %x5 = llvm.call @ui_event_next(%c0, %ev, %c0) : (i64, !llvm.ptr, i64) -> i64
    %x5w = arith.constant -22 : i64
    %x5ok = arith.cmpi eq, %x5, %x5w : i64
    %x5c = arith.constant 905 : i64
    %acc17 = func.call @t_expect(%acc16, %x5ok, %x5c) : (i64, i1, i64) -> i64
    %oa = llvm.call @ui_target_open() : () -> i64
    %ob = llvm.call @ui_target_open() : () -> i64
    %oc = llvm.call @ui_target_open() : () -> i64
    %od = llvm.call @ui_target_open() : () -> i64
    %oab = arith.minsi %oa, %ob : i64
    %oabc = arith.minsi %oab, %oc : i64
    %three = arith.cmpi sge, %oabc, %c1 : i64
    %threec = arith.constant 1000 : i64
    %acc18 = func.call @t_expect(%acc17, %three, %threec) : (i64, i1, i64) -> i64
    %odw = arith.constant -16 : i64
    %odok = arith.cmpi eq, %od, %odw : i64
    %odc = arith.constant 1001 : i64
    %acc19 = func.call @t_expect(%acc18, %odok, %odc) : (i64, i1, i64) -> i64
    %ka = llvm.call @ui_target_close(%oa) : (i64) -> i64
    %kaw = arith.constant 0 : i64
    %kaok = arith.cmpi eq, %ka, %kaw : i64
    %kac = arith.constant 1002 : i64
    %acc20 = func.call @t_expect(%acc19, %kaok, %kac) : (i64, i1, i64) -> i64
    %kb = llvm.call @ui_target_close(%ob) : (i64) -> i64
    %kbw = arith.constant 0 : i64
    %kbok = arith.cmpi eq, %kb, %kbw : i64
    %kbc = arith.constant 1002 : i64
    %acc21 = func.call @t_expect(%acc20, %kbok, %kbc) : (i64, i1, i64) -> i64
    %kc = llvm.call @ui_target_close(%oc) : (i64) -> i64
    %kcw = arith.constant 0 : i64
    %kcok = arith.cmpi eq, %kc, %kcw : i64
    %kcc = arith.constant 1002 : i64
    %acc22 = func.call @t_expect(%acc21, %kcok, %kcc) : (i64, i1, i64) -> i64
    %d0 = llvm.call @input_dropped() : () -> i64
    %c255 = arith.constant 255 : i64
    %xch = arith.constant 120 : i64
    scf.for %i = %c0 to %c255 step %c1 : i64 {
      llvm.call @input_push(%xch, %c0) : (i64, i64) -> ()
    }
    %usp = llvm.mlir.addressof @us : !llvm.ptr
    %usn = arith.constant 12 : i64
    func.call @play(%st, %usp, %usn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ubp = llvm.mlir.addressof @ub : !llvm.ptr
    %ubn = arith.constant 255 : i64
    %usrc = arith.constant 0 : i64
    %ur = func.call @t_ui_chars(%ubp, %ubn, %usrc) : (!llvm.ptr, i64, i64) -> i64
    %uok = arith.cmpi eq, %ur, %c0 : i64
    %uc0 = arith.constant 1100 : i64
    %uc = arith.addi %uc0, %ur : i64
    %acc23 = func.call @t_expect(%acc22, %uok, %uc) : (i64, i1, i64) -> i64
    %d1 = llvm.call @input_dropped() : () -> i64
    %dd = arith.subi %d1, %d0 : i64
    %ddw = arith.constant 2 : i64
    %ddok = arith.cmpi eq, %dd, %ddw : i64
    %ddc = arith.constant 1400 : i64
    %acc24 = func.call @t_expect(%acc23, %ddok, %ddc) : (i64, i1, i64) -> i64
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    return %acc24 : i64
  }

  // Evdev frames from a keyboard-and-mouse state (device 3) and a tablet
  // state (device 2, range 0..32767), each step checked against the
  // events the focused test target received:
  //   REL_X 5, REL_Y -3 without SYN_REPORT: nothing; SYN_REPORT: motion
  //   four REL_X 2 frames, BTN_LEFT down, two REL_X 1 REL_Y 1 frames,
  //     BTN_LEFT up, REL_WHEEL 1, 1, -3 and REL_HWHEEL 1 frames, a frame
  //     with REL_X 3 and BTN_RIGHT down, BTN_RIGHT up: motion 8, left
  //     down, motion 2 2, left up, wheel -1 / 1, motion 3, right down, up
  //   A down, a device repeat, up, up again, shift+A, release: key events
  //     in order, text a, A; the device's repeat of the held key and a
  //     second release are no transitions
  //   B down, ctrl down, REL_X 4, SYN_DROPPED: ctrl and B released;
  //     REL_X 7 SYN_REPORT ignored; then REL_X 1 moves; a repeat of the
  //     released B is a press
  //   33 events in one frame: dropped like SYN_DROPPED
  //   REL_X far left / right and down: clamped to 0 / 639 and 479
  //   tablet ABS_X 32767, ABS_Y 0, then 16384, 16384: (639, 0), (319, 239)
  // then the REL_X / REL_Y / REL_WHEEL / REL_HWHEEL totals (the device's
  // motion, clamping aside), frames and
  // drops counted, B released in the key bitmap.
  func.func @test_uidev_frames() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %acc0 = arith.constant 0 : i64
    %kind = arith.constant 9 : i64
    %kabs = arith.constant 2 : i64
    %st = func.call @new_dev(%c3, %kind) : (i64, i64) -> !llvm.ptr
    %st2 = func.call @new_dev(%c2, %kabs) : (i64, i64) -> !llvm.ptr
    // The pointer at (319, 239) of the 640x480 display, before the
    // target has the focus (the console queues no events).
    %mid = arith.constant 32767 : i64
    llvm.call @ui_pointer_abs(%c3, %mid, %mid) : (i64, i64, i64) -> ()
    %t = llvm.call @ui_target_open() : () -> i64
    %prev = llvm.call @ui_focus(%t) : (i64) -> i64
    %topen = arith.cmpi sge, %t, %c1 : i64
    %tc = arith.constant 1 : i64
    %acc1 = func.call @t_expect(%acc0, %topen, %tc) : (i64, i1, i64) -> i64
    %pvw = arith.constant 0 : i64
    %pvok = arith.cmpi eq, %prev, %pvw : i64
    %pvc = arith.constant 2 : i64
    %acc2 = func.call @t_expect(%acc1, %pvok, %pvc) : (i64, i1, i64) -> i64
    %f0sp = llvm.mlir.addressof @f0s : !llvm.ptr
    %f0sn = arith.constant 2 : i64
    func.call @play(%st, %f0sp, %f0sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %f0wp = llvm.mlir.zero : !llvm.ptr
    %f0wn = arith.constant 0 : i64
    %f0r = func.call @t_ui_check(%t, %f0wp, %f0wn) : (i64, !llvm.ptr, i64) -> i64
    %f0ok = arith.cmpi eq, %f0r, %c0 : i64
    %f0c0 = arith.constant 1000 : i64
    %f0c = arith.addi %f0c0, %f0r : i64
    %acc3 = func.call @t_expect(%acc2, %f0ok, %f0c) : (i64, i1, i64) -> i64
    %f1sp = llvm.mlir.addressof @f1s : !llvm.ptr
    %f1sn = arith.constant 1 : i64
    func.call @play(%st, %f1sp, %f1sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %f1wp = llvm.mlir.addressof @f1w : !llvm.ptr
    %f1wn = arith.constant 1 : i64
    %f1r = func.call @t_ui_check(%t, %f1wp, %f1wn) : (i64, !llvm.ptr, i64) -> i64
    %f1ok = arith.cmpi eq, %f1r, %c0 : i64
    %f1c0 = arith.constant 1100 : i64
    %f1c = arith.addi %f1c0, %f1r : i64
    %acc4 = func.call @t_expect(%acc3, %f1ok, %f1c) : (i64, i1, i64) -> i64
    %f2sp = llvm.mlir.addressof @f2s : !llvm.ptr
    %f2sn = arith.constant 31 : i64
    func.call @play(%st, %f2sp, %f2sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %f2wp = llvm.mlir.addressof @f2w : !llvm.ptr
    %f2wn = arith.constant 8 : i64
    %f2r = func.call @t_ui_check(%t, %f2wp, %f2wn) : (i64, !llvm.ptr, i64) -> i64
    %f2ok = arith.cmpi eq, %f2r, %c0 : i64
    %f2c0 = arith.constant 1200 : i64
    %f2c = arith.addi %f2c0, %f2r : i64
    %acc5 = func.call @t_expect(%acc4, %f2ok, %f2c) : (i64, i1, i64) -> i64
    %f3sp = llvm.mlir.addressof @f3s : !llvm.ptr
    %f3sn = arith.constant 14 : i64
    func.call @play(%st, %f3sp, %f3sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %f3wp = llvm.mlir.addressof @f3w : !llvm.ptr
    %f3wn = arith.constant 8 : i64
    %f3r = func.call @t_ui_check(%t, %f3wp, %f3wn) : (i64, !llvm.ptr, i64) -> i64
    %f3ok = arith.cmpi eq, %f3r, %c0 : i64
    %f3c0 = arith.constant 1300 : i64
    %f3c = arith.addi %f3c0, %f3r : i64
    %acc6 = func.call @t_expect(%acc5, %f3ok, %f3c) : (i64, i1, i64) -> i64
    %f4sp = llvm.mlir.addressof @f4s : !llvm.ptr
    %f4sn = arith.constant 6 : i64
    func.call @play(%st, %f4sp, %f4sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %f4wp = llvm.mlir.addressof @f4w : !llvm.ptr
    %f4wn = arith.constant 5 : i64
    %f4r = func.call @t_ui_check(%t, %f4wp, %f4wn) : (i64, !llvm.ptr, i64) -> i64
    %f4ok = arith.cmpi eq, %f4r, %c0 : i64
    %f4c0 = arith.constant 1400 : i64
    %f4c = arith.addi %f4c0, %f4r : i64
    %acc7 = func.call @t_expect(%acc6, %f4ok, %f4c) : (i64, i1, i64) -> i64
    %f5sp = llvm.mlir.addressof @f5s : !llvm.ptr
    %f5sn = arith.constant 2 : i64
    func.call @play(%st, %f5sp, %f5sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %f5wp = llvm.mlir.zero : !llvm.ptr
    %f5wn = arith.constant 0 : i64
    %f5r = func.call @t_ui_check(%t, %f5wp, %f5wn) : (i64, !llvm.ptr, i64) -> i64
    %f5ok = arith.cmpi eq, %f5r, %c0 : i64
    %f5c0 = arith.constant 1500 : i64
    %f5c = arith.addi %f5c0, %f5r : i64
    %acc8 = func.call @t_expect(%acc7, %f5ok, %f5c) : (i64, i1, i64) -> i64
    %f6sp = llvm.mlir.addressof @f6s : !llvm.ptr
    %f6sn = arith.constant 6 : i64
    func.call @play(%st, %f6sp, %f6sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %f6wp = llvm.mlir.addressof @f6w : !llvm.ptr
    %f6wn = arith.constant 4 : i64
    %f6r = func.call @t_ui_check(%t, %f6wp, %f6wn) : (i64, !llvm.ptr, i64) -> i64
    %f6ok = arith.cmpi eq, %f6r, %c0 : i64
    %f6c0 = arith.constant 1600 : i64
    %f6c = arith.addi %f6c0, %f6r : i64
    %acc9 = func.call @t_expect(%acc8, %f6ok, %f6c) : (i64, i1, i64) -> i64
    %f7sp = llvm.mlir.addressof @f7s : !llvm.ptr
    %f7sn = arith.constant 34 : i64
    func.call @play(%st, %f7sp, %f7sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %f7wp = llvm.mlir.zero : !llvm.ptr
    %f7wn = arith.constant 0 : i64
    %f7r = func.call @t_ui_check(%t, %f7wp, %f7wn) : (i64, !llvm.ptr, i64) -> i64
    %f7ok = arith.cmpi eq, %f7r, %c0 : i64
    %f7c0 = arith.constant 1700 : i64
    %f7c = arith.addi %f7c0, %f7r : i64
    %acc10 = func.call @t_expect(%acc9, %f7ok, %f7c) : (i64, i1, i64) -> i64
    %f8sp = llvm.mlir.addressof @f8s : !llvm.ptr
    %f8sn = arith.constant 2 : i64
    func.call @play(%st, %f8sp, %f8sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %f8wp = llvm.mlir.addressof @f8w : !llvm.ptr
    %f8wn = arith.constant 1 : i64
    %f8r = func.call @t_ui_check(%t, %f8wp, %f8wn) : (i64, !llvm.ptr, i64) -> i64
    %f8ok = arith.cmpi eq, %f8r, %c0 : i64
    %f8c0 = arith.constant 1800 : i64
    %f8c = arith.addi %f8c0, %f8r : i64
    %acc11 = func.call @t_expect(%acc10, %f8ok, %f8c) : (i64, i1, i64) -> i64
    %f9sp = llvm.mlir.addressof @f9s : !llvm.ptr
    %f9sn = arith.constant 2 : i64
    func.call @play(%st, %f9sp, %f9sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %f9wp = llvm.mlir.addressof @f9w : !llvm.ptr
    %f9wn = arith.constant 1 : i64
    %f9r = func.call @t_ui_check(%t, %f9wp, %f9wn) : (i64, !llvm.ptr, i64) -> i64
    %f9ok = arith.cmpi eq, %f9r, %c0 : i64
    %f9c0 = arith.constant 1900 : i64
    %f9c = arith.addi %f9c0, %f9r : i64
    %acc12 = func.call @t_expect(%acc11, %f9ok, %f9c) : (i64, i1, i64) -> i64
    %f10sp = llvm.mlir.addressof @f10s : !llvm.ptr
    %f10sn = arith.constant 3 : i64
    func.call @play(%st, %f10sp, %f10sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %f10wp = llvm.mlir.addressof @f10w : !llvm.ptr
    %f10wn = arith.constant 1 : i64
    %f10r = func.call @t_ui_check(%t, %f10wp, %f10wn) : (i64, !llvm.ptr, i64) -> i64
    %f10ok = arith.cmpi eq, %f10r, %c0 : i64
    %f10c0 = arith.constant 2000 : i64
    %f10c = arith.addi %f10c0, %f10r : i64
    %acc13 = func.call @t_expect(%acc12, %f10ok, %f10c) : (i64, i1, i64) -> i64
    %a0sp = llvm.mlir.addressof @a0s : !llvm.ptr
    %a0sn = arith.constant 3 : i64
    func.call @play(%st2, %a0sp, %a0sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %a0wp = llvm.mlir.addressof @a0w : !llvm.ptr
    %a0wn = arith.constant 1 : i64
    %a0r = func.call @t_ui_check(%t, %a0wp, %a0wn) : (i64, !llvm.ptr, i64) -> i64
    %a0ok = arith.cmpi eq, %a0r, %c0 : i64
    %a0c0 = arith.constant 3000 : i64
    %a0c = arith.addi %a0c0, %a0r : i64
    %acc14 = func.call @t_expect(%acc13, %a0ok, %a0c) : (i64, i1, i64) -> i64
    %a1sp = llvm.mlir.addressof @a1s : !llvm.ptr
    %a1sn = arith.constant 3 : i64
    func.call @play(%st2, %a1sp, %a1sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %a1wp = llvm.mlir.addressof @a1w : !llvm.ptr
    %a1wn = arith.constant 1 : i64
    %a1r = func.call @t_ui_check(%t, %a1wp, %a1wn) : (i64, !llvm.ptr, i64) -> i64
    %a1ok = arith.cmpi eq, %a1r, %c0 : i64
    %a1c0 = arith.constant 3100 : i64
    %a1c = arith.addi %a1c0, %a1r : i64
    %acc15 = func.call @t_expect(%acc14, %a1ok, %a1c) : (i64, i1, i64) -> i64
    %out = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %evrel = arith.constant 2 : i64
    %evabs = arith.constant 3 : i64
    %rxk = arith.constant 0 : i64
    %rxe = llvm.call @uidev_axis(%st, %evrel, %rxk, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %rxv = llvm.load %out : !llvm.ptr -> i64
    %rxew = arith.constant 0 : i64
    %rxeok = arith.cmpi eq, %rxe, %rxew : i64
    %rxec = arith.constant 5001 : i64
    %acc16 = func.call @t_expect(%acc15, %rxeok, %rxec) : (i64, i1, i64) -> i64
    %rxvw = arith.constant 95019 : i64
    %rxvok = arith.cmpi eq, %rxv, %rxvw : i64
    %rxvc = arith.constant 5002 : i64
    %acc17 = func.call @t_expect(%acc16, %rxvok, %rxvc) : (i64, i1, i64) -> i64
    %ryk = arith.constant 1 : i64
    %rye = llvm.call @uidev_axis(%st, %evrel, %ryk, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ryv = llvm.load %out : !llvm.ptr -> i64
    %ryew = arith.constant 0 : i64
    %ryeok = arith.cmpi eq, %rye, %ryew : i64
    %ryec = arith.constant 5003 : i64
    %acc18 = func.call @t_expect(%acc17, %ryeok, %ryec) : (i64, i1, i64) -> i64
    %ryvw = arith.constant 100001 : i64
    %ryvok = arith.cmpi eq, %ryv, %ryvw : i64
    %ryvc = arith.constant 5004 : i64
    %acc19 = func.call @t_expect(%acc18, %ryvok, %ryvc) : (i64, i1, i64) -> i64
    %rwk = arith.constant 8 : i64
    %rwe = llvm.call @uidev_axis(%st, %evrel, %rwk, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %rwv = llvm.load %out : !llvm.ptr -> i64
    %rwew = arith.constant 0 : i64
    %rweok = arith.cmpi eq, %rwe, %rwew : i64
    %rwec = arith.constant 5005 : i64
    %acc20 = func.call @t_expect(%acc19, %rweok, %rwec) : (i64, i1, i64) -> i64
    %rwvw = arith.constant -1 : i64
    %rwvok = arith.cmpi eq, %rwv, %rwvw : i64
    %rwvc = arith.constant 5006 : i64
    %acc21 = func.call @t_expect(%acc20, %rwvok, %rwvc) : (i64, i1, i64) -> i64
    %rhk = arith.constant 6 : i64
    %rhe = llvm.call @uidev_axis(%st, %evrel, %rhk, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %rhv = llvm.load %out : !llvm.ptr -> i64
    %rhew = arith.constant 0 : i64
    %rheok = arith.cmpi eq, %rhe, %rhew : i64
    %rhec = arith.constant 5007 : i64
    %acc22 = func.call @t_expect(%acc21, %rheok, %rhec) : (i64, i1, i64) -> i64
    %rhvw = arith.constant 1 : i64
    %rhvok = arith.cmpi eq, %rhv, %rhvw : i64
    %rhvc = arith.constant 5008 : i64
    %acc23 = func.call @t_expect(%acc22, %rhvok, %rhvc) : (i64, i1, i64) -> i64
    %ax2 = llvm.call @uidev_axis(%st2, %evabs, %c0, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ax2v = llvm.load %out : !llvm.ptr -> i64
    %ax2vw = arith.constant 16384 : i64
    %ax2vok = arith.cmpi eq, %ax2v, %ax2vw : i64
    %ax2vc = arith.constant 5020 : i64
    %acc24 = func.call @t_expect(%acc23, %ax2vok, %ax2vc) : (i64, i1, i64) -> i64
    %bad = arith.constant 4 : i64
    %axb = llvm.call @uidev_axis(%st, %bad, %c0, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %axbw = arith.constant -22 : i64
    %axbok = arith.cmpi eq, %axb, %axbw : i64
    %axbc = arith.constant 5021 : i64
    %acc25 = func.call @t_expect(%acc24, %axbok, %axbc) : (i64, i1, i64) -> i64
    %kb = arith.constant 48 : i64
    %kbd = llvm.call @uidev_key(%st, %kb) : (!llvm.ptr, i64) -> i64
    %kbdw = arith.constant 0 : i64
    %kbdok = arith.cmpi eq, %kbd, %kbdw : i64
    %kbdc = arith.constant 5022 : i64
    %acc26 = func.call @t_expect(%acc25, %kbdok, %kbdc) : (i64, i1, i64) -> i64
    %drops = layout.load %st, @uidev::@drops : !llvm.ptr -> i64
    %dropsw = arith.constant 2 : i64
    %dropsok = arith.cmpi eq, %drops, %dropsw : i64
    %dropsc = arith.constant 5023 : i64
    %acc27 = func.call @t_expect(%acc26, %dropsok, %dropsc) : (i64, i1, i64) -> i64
    %frames = layout.load %st, @uidev::@frames : !llvm.ptr -> i64
    %framesw = arith.constant 29 : i64
    %framesok = arith.cmpi eq, %frames, %framesw : i64
    %framesc = arith.constant 5024 : i64
    %acc28 = func.call @t_expect(%acc27, %framesok, %framesc) : (i64, i1, i64) -> i64
    %gen = llvm.call @ui_pointer(%out) : (!llvm.ptr) -> i64
    %px = llvm.load %out : !llvm.ptr -> i64
    %pyp = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %py = llvm.load %pyp : !llvm.ptr -> i64
    %pxw = arith.constant 319 : i64
    %pxok = arith.cmpi eq, %px, %pxw : i64
    %pxc = arith.constant 5025 : i64
    %acc29 = func.call @t_expect(%acc28, %pxok, %pxc) : (i64, i1, i64) -> i64
    %pyw = arith.constant 239 : i64
    %pyok = arith.cmpi eq, %py, %pyw : i64
    %pyc = arith.constant 5026 : i64
    %acc30 = func.call @t_expect(%acc29, %pyok, %pyc) : (i64, i1, i64) -> i64
    %cl = llvm.call @ui_target_close(%t) : (i64) -> i64
    %clw = arith.constant 0 : i64
    %clok = arith.cmpi eq, %cl, %clw : i64
    %clc = arith.constant 5027 : i64
    %acc31 = func.call @t_expect(%acc30, %clok, %clc) : (i64, i1, i64) -> i64
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    llvm.call @free(%st2) : (!llvm.ptr) -> ()
    return %acc31 : i64
  }

  // Every named key's name looks up to its code, also upper-cased; 141
  // codes are named; spot checks of the names; a prefix, a longer string,
  // an empty one and an unknown code have none.
  func.func @test_ui_key_names() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %acc0 = arith.constant 0 : i64
    %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %r:2 = scf.for %code = %c0 to %c256 step %c1 iter_args(%acc = %acc0, %cnt = %c0) -> (i64, i64) : i64 {
      %p = llvm.call @ui_key_name(%code) : (i64) -> !llvm.ptr
      %has = llvm.icmp "ne" %p, %null : !llvm.ptr
      %x:2 = scf.if %has -> (i64, i64) {
        %n = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
        %back = llvm.call @ui_key_lookup(%p, %n) : (!llvm.ptr, i64) -> i64
        %e1c = arith.constant 1000 : i64
        %e1 = arith.addi %e1c, %code : i64
        %a1 = func.call @t_expect_eq(%acc, %back, %code, %e1) : (i64, i64, i64, i64) -> i64
        // Upper-cased copy.
        scf.for %i = %c0 to %n step %c1 : i64 {
          %s = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %d = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ch = llvm.load %s : !llvm.ptr -> i8
          %la = arith.constant 97 : i8
          %lz = arith.constant 122 : i8
          %ge = arith.cmpi uge, %ch, %la : i8
          %le = arith.cmpi ule, %ch, %lz : i8
          %low = arith.andi %ge, %le : i1
          %d32 = arith.constant 32 : i8
          %upc = arith.subi %ch, %d32 : i8
          %o = arith.select %low, %upc, %ch : i8
          llvm.store %o, %d : i8, !llvm.ptr
        }
        %up = llvm.call @ui_key_lookup(%buf, %n) : (!llvm.ptr, i64) -> i64
        %e2c = arith.constant 2000 : i64
        %e2 = arith.addi %e2c, %code : i64
        %a2 = func.call @t_expect_eq(%a1, %up, %code, %e2) : (i64, i64, i64, i64) -> i64
        %cnt1 = arith.addi %cnt, %c1 : i64
        scf.yield %a2, %cnt1 : i64, i64
      } else {
        scf.yield %acc, %cnt : i64, i64
      }
      scf.yield %x#0, %x#1 : i64, i64
    }
    %c141 = arith.constant 141 : i64
    %a3 = func.call @t_expect_eq(%r#0, %r#1, %c141, %c1) : (i64, i64, i64, i64) -> i64
    // Spot checks: {code, name}.
    %k105 = arith.constant 105 : i64
    %k63 = arith.constant 63 : i64
    %k28 = arith.constant 28 : i64
    %k57 = arith.constant 57 : i64
    %k30 = arith.constant 30 : i64
    %k125 = arith.constant 125 : i64
    %k115 = arith.constant 115 : i64
    %n105 = llvm.mlir.addressof @nm_left : !llvm.ptr
    %n63 = llvm.mlir.addressof @nm_f5 : !llvm.ptr
    %n28 = llvm.mlir.addressof @nm_return : !llvm.ptr
    %n57 = llvm.mlir.addressof @nm_space : !llvm.ptr
    %n30 = llvm.mlir.addressof @nm_a : !llvm.ptr
    %n125 = llvm.mlir.addressof @nm_super : !llvm.ptr
    %n115 = llvm.mlir.addressof @nm_volup : !llvm.ptr
    %s1 = func.call @name_is(%k105, %n105) : (i64, !llvm.ptr) -> i1
    %s2 = func.call @name_is(%k63, %n63) : (i64, !llvm.ptr) -> i1
    %s3 = func.call @name_is(%k28, %n28) : (i64, !llvm.ptr) -> i1
    %s4 = func.call @name_is(%k57, %n57) : (i64, !llvm.ptr) -> i1
    %s5 = func.call @name_is(%k30, %n30) : (i64, !llvm.ptr) -> i1
    %s6 = func.call @name_is(%k125, %n125) : (i64, !llvm.ptr) -> i1
    %s7 = func.call @name_is(%k115, %n115) : (i64, !llvm.ptr) -> i1
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %a4 = func.call @t_expect(%a3, %s1, %c2) : (i64, i1, i64) -> i64
    %a5 = func.call @t_expect(%a4, %s2, %c3) : (i64, i1, i64) -> i64
    %a6 = func.call @t_expect(%a5, %s3, %c4) : (i64, i1, i64) -> i64
    %a7 = func.call @t_expect(%a6, %s4, %c5) : (i64, i1, i64) -> i64
    %a8 = func.call @t_expect(%a7, %s5, %c6) : (i64, i1, i64) -> i64
    %a9 = func.call @t_expect(%a8, %s6, %c7) : (i64, i1, i64) -> i64
    %a10 = func.call @t_expect(%a9, %s7, %c8) : (i64, i1, i64) -> i64
    // Lookups: "Retur" and "Returnx" name nothing, nor does "".
    %enoent = arith.constant -2 : i64
    %l1 = llvm.call @ui_key_lookup(%n28, %c5) : (!llvm.ptr, i64) -> i64
    %c9 = arith.constant 9 : i64
    %a11 = func.call @t_expect_eq(%a10, %l1, %enoent, %c9) : (i64, i64, i64, i64) -> i64
    %rx = llvm.mlir.addressof @nm_returnx : !llvm.ptr
    %l2 = llvm.call @ui_key_lookup(%rx, %c7) : (!llvm.ptr, i64) -> i64
    %c10 = arith.constant 10 : i64
    %a12 = func.call @t_expect_eq(%a11, %l2, %enoent, %c10) : (i64, i64, i64, i64) -> i64
    %l3 = llvm.call @ui_key_lookup(%rx, %c0) : (!llvm.ptr, i64) -> i64
    %c11 = arith.constant 11 : i64
    %a13 = func.call @t_expect_eq(%a12, %l3, %enoent, %c11) : (i64, i64, i64, i64) -> i64
    %f24 = llvm.mlir.addressof @nm_f24 : !llvm.ptr
    %l4 = llvm.call @ui_key_lookup(%f24, %c3) : (!llvm.ptr, i64) -> i64
    %k194 = arith.constant 194 : i64
    %c12 = arith.constant 12 : i64
    %a14 = func.call @t_expect_eq(%a13, %l4, %k194, %c12) : (i64, i64, i64, i64) -> i64
    // No name for 0, 84 (unassigned) and past the table.
    %k84 = arith.constant 84 : i64
    %k1000 = arith.constant 1000 : i64
    %z0 = llvm.call @ui_key_name(%c0) : (i64) -> !llvm.ptr
    %z1 = llvm.call @ui_key_name(%k84) : (i64) -> !llvm.ptr
    %z2 = llvm.call @ui_key_name(%k1000) : (i64) -> !llvm.ptr
    %y0 = llvm.icmp "eq" %z0, %null : !llvm.ptr
    %y1 = llvm.icmp "eq" %z1, %null : !llvm.ptr
    %y2 = llvm.icmp "eq" %z2, %null : !llvm.ptr
    %y01 = arith.andi %y0, %y1 : i1
    %y = arith.andi %y01, %y2 : i1
    %c13 = arith.constant 13 : i64
    %a15 = func.call @t_expect(%a14, %y, %c13) : (i64, i1, i64) -> i64
    return %a15 : i64
  }

  // ui_key_name(code) equals the C string s.
  func.func private @name_is(%code: i64, %s: !llvm.ptr) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %z32 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %p = llvm.call @ui_key_name(%code) : (i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %p, %null : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
      %n1 = arith.addi %n, %c1 : i64
      %d = llvm.call @memcmp(%p, %s, %n1) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %d, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Key code down (value 1) or up (0) on evdev state st, then SYN_REPORT;
  // the frame's lock report.
  func.func private @key_frame(%st: !llvm.ptr, %code: i64, %value: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %evkey = layout.constant @EV_KEY
    %evsyn = layout.constant @EV_SYN
    %rep = layout.constant @SYN_REPORT
    %x = llvm.call @uidev_event(%st, %evkey, %code, %value) : (!llvm.ptr, i64, i64, i64) -> i64
    %r = llvm.call @uidev_event(%st, %evsyn, %rep, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }

  // Seat modifiers from two keyboards A and B (@mod_steps rows {keyboard,
  // code, value, lock report of the frame}): Super_L on A and Super_R on
  // B overlap (Meta bits 128, 256); Shift held on A shifts 'a' typed on B;
  // Shift_L held on both stays set until both released; Alt, right Ctrl
  // and AltGr; caps lock on (report 4 | 4 << 16) shifts B's 'a', off
  // again (report 4); NumLock on (512 | 512 << 16): KP_7 types 7, Shift +
  // KP_8 is Up (103) with no text; NumLock off: KP_4 is Left (105) and is
  // released as Left after B turned NumLock on again; NumLock off: KP_.
  // is Delete (111).  The focused target's events (@mod_want) carry the
  // seat's modifiers after each transition; at the end none is set.
  func.func @test_ui_mods() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %kbd = arith.constant 1 : i64
    %ia = arith.constant 6 : i64
    %ib = arith.constant 7 : i64
    %acc0 = arith.constant 0 : i64
    %sa = func.call @new_dev(%ia, %kbd) : (i64, i64) -> !llvm.ptr
    %sb = func.call @new_dev(%ib, %kbd) : (i64, i64) -> !llvm.ptr
    %t = llvm.call @ui_target_open() : () -> i64
    %prev = llvm.call @ui_focus(%t) : (i64) -> i64
    %m0 = llvm.call @ui_mods() : () -> i64
    %acc1 = func.call @t_expect_eq(%acc0, %m0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %tab = llvm.mlir.addressof @mod_steps : !llvm.ptr
    %n = arith.constant 40 : i64
    %acc2 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %acc1) -> (i64) : i64 {
      %o = arith.muli %i, %c4 : i64
      %p0 = llvm.getelementptr %tab[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i32
      %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i32
      %p3 = llvm.getelementptr %p0[3] : (!llvm.ptr) -> !llvm.ptr, i32
      %d32 = llvm.load %p0 : !llvm.ptr -> i32
      %k32 = llvm.load %p1 : !llvm.ptr -> i32
      %v32 = llvm.load %p2 : !llvm.ptr -> i32
      %w32 = llvm.load %p3 : !llvm.ptr -> i32
      %d = arith.extsi %d32 : i32 to i64
      %k = arith.extsi %k32 : i32 to i64
      %v = arith.extsi %v32 : i32 to i64
      %w = arith.extsi %w32 : i32 to i64
      %isb = arith.cmpi ne, %d, %c0 : i64
      %st = arith.select %isb, %sb, %sa : !llvm.ptr
      %rep = func.call @key_frame(%st, %k, %v) : (!llvm.ptr, i64, i64) -> i64
      %ec = arith.constant 100 : i64
      %e = arith.addi %ec, %i : i64
      %a = func.call @t_expect_eq(%acc, %rep, %w, %e) : (i64, i64, i64, i64) -> i64
      scf.yield %a : i64
    }
    %wp = llvm.mlir.addressof @mod_want : !llvm.ptr
    %wn = arith.constant 43 : i64
    %r = func.call @t_ui_check(%t, %wp, %wn) : (i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %c200 = arith.constant 200 : i64
    %rc = arith.addi %c200, %r : i64
    %acc3 = func.call @t_expect(%acc2, %ok, %rc) : (i64, i1, i64) -> i64
    %m1 = llvm.call @ui_mods() : () -> i64
    %acc4 = func.call @t_expect_eq(%acc3, %m1, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %back = llvm.call @ui_focus(%prev) : (i64) -> i64
    %cl = llvm.call @ui_target_close(%t) : (i64) -> i64
    %acc5 = func.call @t_expect_eq(%acc4, %cl, %c0, %c3) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%sa) : (!llvm.ptr) -> ()
    llvm.call @free(%sb) : (!llvm.ptr) -> ()
    return %acc5 : i64
  }

  // The next event of target t within timeout ns has type, code and value
  // (a text event's value: its UTF-8 bytes, little endian).
  func.func private @next_is(%t: i64, %type: i64, %code: i64, %value: i64, %timeout: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %ttext = layout.constant @UI_EV_TEXT
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %got = llvm.call @ui_event_next(%t, %ev, %timeout) : (i64, !llvm.ptr, i64) -> i64
    %have = arith.cmpi eq, %got, %c0 : i64
    %r = scf.if %have -> (i1) {
      %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
      %c32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
      %v32 = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
      %tp = layout.addr %ev, @ui_event::@text[%c0] : !llvm.ptr
      %txt = llvm.load %tp {alignment = 1 : i64} : !llvm.ptr -> i32
      %ty = arith.extui %t8 : i8 to i64
      %istext = arith.cmpi eq, %ty, %ttext : i64
      %vv = arith.select %istext, %txt, %v32 : i32
      %cd = arith.extui %c32 : i32 to i64
      %va = arith.extui %vv : i32 to i64
      %k0 = arith.cmpi eq, %ty, %type : i64
      %k1 = arith.cmpi eq, %cd, %code : i64
      %k2 = arith.cmpi eq, %va, %value : i64
      %k01 = arith.andi %k0, %k1 : i1
      %k = arith.andi %k01, %k2 : i1
      scf.yield %k : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Software key repeat on a focused target (key events from ui_key):
  // 'a' held: down, text a, then repeats (key value 2 with text a) no
  // earlier than UI_REPEAT_DELAY_NS + k UI_REPEAT_PERIOD_NS after the
  // press; released: up (after any repeat that was due), then nothing for
  // three periods.  'a' then 's' held, 'a' released: 's' repeats.  Shift
  // held past the delay does not repeat.  'b' held while the focus moves
  // to the console and back: no repeat reaches either; the target gets
  // its release.
  func.func @test_ui_repeat() -> i64 attributes {test.cases = "base", test.exclusive} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %dev = arith.constant 5 : i64
    %ka = arith.constant 30 : i64
    %ks = arith.constant 31 : i64
    %kb = arith.constant 48 : i64
    %kshift = arith.constant 42 : i64
    %ta = arith.constant 97 : i64
    %ts = arith.constant 115 : i64
    %tb = arith.constant 98 : i64
    %tkey = layout.constant @UI_EV_KEY
    %ttext = layout.constant @UI_EV_TEXT
    %delay = layout.constant @UI_REPEAT_DELAY_NS
    %period = layout.constant @UI_REPEAT_PERIOD_NS
    %wait = arith.constant 2000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %acc0 = arith.constant 0 : i64
    func.call @t_ui_drain() : () -> ()
    %t = llvm.call @ui_target_open() : () -> i64
    %prev = llvm.call @ui_focus(%t) : (i64) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %l0 = llvm.call @ui_key(%dev, %ka, %c1) : (i64, i64, i64) -> i64
    %d0 = func.call @next_is(%t, %tkey, %ka, %c1, %c0) : (i64, i64, i64, i64, i64) -> i1
    %x0 = func.call @next_is(%t, %ttext, %c1, %ta, %c0) : (i64, i64, i64, i64, i64) -> i1
    %dx0 = arith.andi %d0, %x0 : i1
    %acc1 = func.call @t_expect(%acc0, %dx0, %c1) : (i64, i1, i64) -> i64
    // Three repeats on the grid.
    %acc2 = scf.for %k = %c0 to %c3 step %c1 iter_args(%acc = %acc1) -> (i64) : i64 {
      %r = func.call @next_is(%t, %tkey, %ka, %c2, %wait) : (i64, i64, i64, i64, i64) -> i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %x = func.call @next_is(%t, %ttext, %c1, %ta, %c0) : (i64, i64, i64, i64, i64) -> i1
      %kp = arith.muli %k, %period : i64
      %d1 = arith.addi %t0, %delay : i64
      %due = arith.addi %d1, %kp : i64
      %late = arith.cmpi sge, %now, %due : i64
      %rx = arith.andi %r, %x : i1
      %ok = arith.andi %rx, %late : i1
      %c10 = arith.constant 10 : i64
      %e = arith.addi %c10, %k : i64
      %a = func.call @t_expect(%acc, %ok, %e) : (i64, i1, i64) -> i64
      scf.yield %a : i64
    }
    %l1 = llvm.call @ui_key(%dev, %ka, %c0) : (i64, i64, i64) -> i64
    // Up, after the repeats (with text) that came due meanwhile.
    %up = func.call @until_up(%t, %ka, %ta) : (i64, i64, i64) -> i1
    %c20 = arith.constant 20 : i64
    %acc3 = func.call @t_expect(%acc2, %up, %c20) : (i64, i1, i64) -> i64
    %three = arith.muli %period, %c3 : i64
    %none = func.call @quiet(%t, %three) : (i64, i64) -> i1
    %c21 = arith.constant 21 : i64
    %acc4 = func.call @t_expect(%acc3, %none, %c21) : (i64, i1, i64) -> i64
    // 'a' then 's': the newest key repeats, past the release of the other.
    %l2 = llvm.call @ui_key(%dev, %ka, %c1) : (i64, i64, i64) -> i64
    %l3 = llvm.call @ui_key(%dev, %ks, %c1) : (i64, i64, i64) -> i64
    %l4 = llvm.call @ui_key(%dev, %ka, %c0) : (i64, i64, i64) -> i64
    %s0 = func.call @next_is(%t, %tkey, %ka, %c1, %c0) : (i64, i64, i64, i64, i64) -> i1
    %s1 = func.call @next_is(%t, %ttext, %c1, %ta, %c0) : (i64, i64, i64, i64, i64) -> i1
    %s2 = func.call @next_is(%t, %tkey, %ks, %c1, %c0) : (i64, i64, i64, i64, i64) -> i1
    %s3 = func.call @next_is(%t, %ttext, %c1, %ts, %c0) : (i64, i64, i64, i64, i64) -> i1
    %s4 = func.call @next_is(%t, %tkey, %ka, %c0, %c0) : (i64, i64, i64, i64, i64) -> i1
    %s5 = func.call @next_is(%t, %tkey, %ks, %c2, %wait) : (i64, i64, i64, i64, i64) -> i1
    %s6 = func.call @next_is(%t, %ttext, %c1, %ts, %c0) : (i64, i64, i64, i64, i64) -> i1
    %s01 = arith.andi %s0, %s1 : i1
    %s23 = arith.andi %s2, %s3 : i1
    %s45 = arith.andi %s4, %s5 : i1
    %s03 = arith.andi %s01, %s23 : i1
    %s46 = arith.andi %s45, %s6 : i1
    %sall = arith.andi %s03, %s46 : i1
    %c30 = arith.constant 30 : i64
    %acc5 = func.call @t_expect(%acc4, %sall, %c30) : (i64, i1, i64) -> i64
    %l5 = llvm.call @ui_key(%dev, %ks, %c0) : (i64, i64, i64) -> i64
    %sup = func.call @until_up(%t, %ks, %ts) : (i64, i64, i64) -> i1
    %c31 = arith.constant 31 : i64
    %acc6 = func.call @t_expect(%acc5, %sup, %c31) : (i64, i1, i64) -> i64
    // Shift held past the delay: no repeat.
    %past0 = arith.muli %period, %c2 : i64
    %past = arith.addi %delay, %past0 : i64
    %l6 = llvm.call @ui_key(%dev, %kshift, %c1) : (i64, i64, i64) -> i64
    %h0 = func.call @next_is(%t, %tkey, %kshift, %c1, %c0) : (i64, i64, i64, i64, i64) -> i1
    %h1 = func.call @quiet(%t, %past) : (i64, i64) -> i1
    %l7 = llvm.call @ui_key(%dev, %kshift, %c0) : (i64, i64, i64) -> i64
    %h2 = func.call @next_is(%t, %tkey, %kshift, %c0, %c0) : (i64, i64, i64, i64, i64) -> i1
    %h01 = arith.andi %h0, %h1 : i1
    %h = arith.andi %h01, %h2 : i1
    %c40 = arith.constant 40 : i64
    %acc7 = func.call @t_expect(%acc6, %h, %c40) : (i64, i1, i64) -> i64
    // 'b' held across a focus change: no repeat anywhere.
    %l8 = llvm.call @ui_key(%dev, %kb, %c1) : (i64, i64, i64) -> i64
    %b0 = func.call @next_is(%t, %tkey, %kb, %c1, %c0) : (i64, i64, i64, i64, i64) -> i1
    %b1 = func.call @next_is(%t, %ttext, %c1, %tb, %c0) : (i64, i64, i64, i64, i64) -> i1
    %f0 = llvm.call @ui_focus(%c0) : (i64) -> i64
    %slept = func.call @quiet(%t, %past) : (i64, i64) -> i1
    %cq = func.call @t_ui_chars(%null, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %cqok = arith.cmpi eq, %cq, %c0 : i64
    %f1 = llvm.call @ui_focus(%t) : (i64) -> i64
    %l9 = llvm.call @ui_key(%dev, %kb, %c0) : (i64, i64, i64) -> i64
    %b2 = func.call @next_is(%t, %tkey, %kb, %c0, %c0) : (i64, i64, i64, i64, i64) -> i1
    %b3 = func.call @quiet(%t, %three) : (i64, i64) -> i1
    %b01 = arith.andi %b0, %b1 : i1
    %b23 = arith.andi %b2, %b3 : i1
    %bq = arith.andi %slept, %cqok : i1
    %bb = arith.andi %b01, %b23 : i1
    %ball = arith.andi %bb, %bq : i1
    %c50 = arith.constant 50 : i64
    %acc8 = func.call @t_expect(%acc7, %ball, %c50) : (i64, i1, i64) -> i64
    %back = llvm.call @ui_focus(%prev) : (i64) -> i64
    %cl = llvm.call @ui_target_close(%t) : (i64) -> i64
    return %acc8 : i64
  }

  // Events of target t up to the release of key code: only repeats of it
  // with its text tx before; false on anything else or none within 2 s.
  func.func private @until_up(%t: i64, %code: i64, %tx: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %pending = arith.constant 2 : i64
    %tkey = layout.constant @UI_EV_KEY
    %ttext = layout.constant @UI_EV_TEXT
    %wait = arith.constant 2000000000 : i64
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // State: 2 reading, 1 the release came, 0 anything else.
    %r = scf.while (%s = %pending) : (i64) -> i64 {
      %go = arith.cmpi eq, %s, %pending : i64
      scf.condition(%go) %s : i64
    } do {
    ^bb0(%s2: i64):
      %got = llvm.call @ui_event_next(%t, %ev, %wait) : (i64, !llvm.ptr, i64) -> i64
      %have = arith.cmpi eq, %got, %c0 : i64
      %t8 = layout.load %ev, @ui_event::@type : !llvm.ptr -> i8
      %c32 = layout.load %ev, @ui_event::@code : !llvm.ptr -> i32
      %v32 = layout.load %ev, @ui_event::@value : !llvm.ptr -> i32
      %tp = layout.addr %ev, @ui_event::@text[%c0] : !llvm.ptr
      %txt = llvm.load %tp {alignment = 1 : i64} : !llvm.ptr -> i32
      %ty = arith.extui %t8 : i8 to i64
      %cd = arith.extui %c32 : i32 to i64
      %va = arith.extui %v32 : i32 to i64
      %tv = arith.extui %txt : i32 to i64
      %iskey = arith.cmpi eq, %ty, %tkey : i64
      %istext = arith.cmpi eq, %ty, %ttext : i64
      %mine = arith.cmpi eq, %cd, %code : i64
      %kmine = arith.andi %iskey, %mine : i1
      %isup = arith.cmpi eq, %va, %c0 : i64
      %isrep = arith.cmpi eq, %va, %c2 : i64
      %rel = arith.andi %kmine, %isup : i1
      %rep = arith.andi %kmine, %isrep : i1
      %tok = arith.cmpi eq, %tv, %tx : i64
      %txtok = arith.andi %istext, %tok : i1
      %skip = arith.ori %rep, %txtok : i1
      %n0 = arith.select %skip, %pending, %c0 : i64
      %n1 = arith.select %rel, %c1, %n0 : i64
      %n = arith.select %have, %n1, %c0 : i64
      scf.yield %n : i64
    }
    %ok = arith.cmpi eq, %r, %c1 : i64
    return %ok : i1
  }

  // Target t gets no event for ns.
  func.func private @quiet(%t: i64, %ns: i64) -> i1 {
    %etimedout = arith.constant -110 : i64
    %esz = layout.size @ui_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %got = llvm.call @ui_event_next(%t, %ev, %ns) : (i64, !llvm.ptr, i64) -> i64
    %none = arith.cmpi eq, %got, %etimedout : i64
    return %none : i1
  }

  // What a desktop that owns the focus sees (@route_want): Super + c
  // (key events with Meta, text c), Up and Escape (key events only), a
  // relative motion, a double click of the left button (click counts 1,
  // 2: the right button pressed last, on the console), a wheel step; with
  // text input off 'a' gives key events only.  After the target closed,
  // 'a' reaches the console's character queue.
  func.func @test_ui_route() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %dev = arith.constant 9 : i64
    %kmeta = arith.constant 125 : i64
    %kc = arith.constant 46 : i64
    %kup = arith.constant 103 : i64
    %kesc = arith.constant 1 : i64
    %ka = arith.constant 30 : i64
    %left = arith.constant 272 : i64
    %right = arith.constant 273 : i64
    %mid = arith.constant 32767 : i64
    %acc0 = arith.constant 0 : i64
    func.call @t_ui_drain() : () -> ()
    // On the console: pointer to the center, the right button clicked.
    %pf = llvm.call @ui_focus(%c0) : (i64) -> i64
    llvm.call @ui_pointer_abs(%dev, %mid, %mid) : (i64, i64, i64) -> ()
    llvm.call @ui_button(%dev, %right, %c1) : (i64, i64, i64) -> ()
    llvm.call @ui_button(%dev, %right, %c0) : (i64, i64, i64) -> ()
    %t = llvm.call @ui_target_open() : () -> i64
    %prev = llvm.call @ui_focus(%t) : (i64) -> i64
    %acc1 = func.call @t_expect_eq(%acc0, %prev, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %r0 = llvm.call @ui_key(%dev, %kmeta, %c1) : (i64, i64, i64) -> i64
    %r1 = llvm.call @ui_key(%dev, %kc, %c1) : (i64, i64, i64) -> i64
    %r2 = llvm.call @ui_key(%dev, %kc, %c0) : (i64, i64, i64) -> i64
    %r3 = llvm.call @ui_key(%dev, %kmeta, %c0) : (i64, i64, i64) -> i64
    %r4 = llvm.call @ui_key(%dev, %kup, %c1) : (i64, i64, i64) -> i64
    %r5 = llvm.call @ui_key(%dev, %kup, %c0) : (i64, i64, i64) -> i64
    %r6 = llvm.call @ui_key(%dev, %kesc, %c1) : (i64, i64, i64) -> i64
    %r7 = llvm.call @ui_key(%dev, %kesc, %c0) : (i64, i64, i64) -> i64
    llvm.call @ui_pointer_rel(%dev, %c3, %m2) : (i64, i64, i64) -> ()
    llvm.call @ui_button(%dev, %left, %c1) : (i64, i64, i64) -> ()
    llvm.call @ui_button(%dev, %left, %c0) : (i64, i64, i64) -> ()
    llvm.call @ui_button(%dev, %left, %c1) : (i64, i64, i64) -> ()
    llvm.call @ui_button(%dev, %left, %c0) : (i64, i64, i64) -> ()
    llvm.call @ui_wheel(%dev, %c0, %m1) : (i64, i64, i64) -> ()
    %off = llvm.call @ui_text_input(%t, %c0) : (i64, i64) -> i64
    %r8 = llvm.call @ui_key(%dev, %ka, %c1) : (i64, i64, i64) -> i64
    %r9 = llvm.call @ui_key(%dev, %ka, %c0) : (i64, i64, i64) -> i64
    %acc2 = func.call @t_expect_eq(%acc1, %off, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %wp = llvm.mlir.addressof @route_want : !llvm.ptr
    %wn = arith.constant 17 : i64
    %r = func.call @t_ui_check(%t, %wp, %wn) : (i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %c100 = arith.constant 100 : i64
    %rc = arith.addi %c100, %r : i64
    %acc3 = func.call @t_expect(%acc2, %ok, %rc) : (i64, i1, i64) -> i64
    %cl = llvm.call @ui_target_close(%t) : (i64) -> i64
    %acc4 = func.call @t_expect_eq(%acc3, %cl, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %r10 = llvm.call @ui_key(%dev, %ka, %c1) : (i64, i64, i64) -> i64
    %r11 = llvm.call @ui_key(%dev, %ka, %c0) : (i64, i64, i64) -> i64
    %ap = llvm.mlir.addressof @nm_a : !llvm.ptr
    %q = func.call @t_ui_chars(%ap, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
    %c200 = arith.constant 200 : i64
    %qc = arith.addi %c200, %q : i64
    %qok = arith.cmpi eq, %q, %c0 : i64
    %acc5 = func.call @t_expect(%acc4, %qok, %qc) : (i64, i1, i64) -> i64
    return %acc5 : i64
  }
}
