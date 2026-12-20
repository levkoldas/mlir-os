// Lock screen password (guest/desktop/lock.mlir): Argon2id parameters and
// the decoded PHC record.
module {
  // Argon2id parameters of a new password: RFC 9106 §4's second
  // recommended option (64 MiB, 3 passes, 4 lanes), the memory a 1 GiB
  // guest affords per unlock; measured by test_lock_kdf_bench.
  layout.const @LOCK_KDF_M_KIB = 65536
  layout.const @LOCK_KDF_T = 3
  layout.const @LOCK_KDF_P = 4
  layout.const @LOCK_SALT = 16          // bytes (RFC 9106 §3.1: 16 recommended)
  layout.const @LOCK_TAG = 32           // bytes
  layout.const @LOCK_PW_MAX = 256       // bytes of a password
  // Decoded parameters must fit in 32 bits (RFC 9106 §3.1).
  layout.const @LOCK_U32_MAX = 4294967295

  // A decoded "$argon2id$v=19$m=..,t=..,p=..$salt$tag" record.
  layout.struct @lock_phc expect_size 80 {
    layout.field @version : i64
    layout.field @m : i64               // KiB
    layout.field @t : i64               // passes
    layout.field @p : i64               // lanes
    layout.field @salt : i8 count 16
    layout.field @tag : i8 count 32
  }

  // Lock screen (greeter) geometry: per mille of the display height of
  // the clock's top and the password field's top; the field is
  // TH_NOTIF_W x TH_LAUNCHER_ROW logical pixels.
  layout.const @LOCK_CLOCK_PM = 280
  layout.const @LOCK_FIELD_PM = 560
  layout.const @LOCK_DOTS_MAX = 32      // dots shown at most
  layout.const @LOCK_SCENE_CAP = 16
  layout.const @LOCK_SHAKE_STEPS = 6    // 3 cycles of TH_MS_MICRO / 2 steps
  // Pending work of the lock task (bits).
  layout.const @LOCK_P_SHOW = 1
  layout.const @LOCK_P_EDIT = 2
  layout.const @LOCK_P_CHECK = 4
  layout.const @LOCK_P_CLOCK = 8
  layout.const @LOCK_P_RESTYLE = 16
  layout.const @LOCK_P_SHAKE = 32       // a shake step landed: the next one
  layout.const @LOCK_P_GONE = 64
  // A greeter that could not be built is built again this much later.
  layout.const @LOCK_RETRY_NS = 1000000000
  // Hint states.
  layout.const @LOCK_H_ENTER = 0        // "Enter password" / "Press Return"
  layout.const @LOCK_H_CHECKING = 1
  layout.const @LOCK_H_WRONG = 2
  layout.const @LOCK_H_ERROR = 3
  // lock_state's record: words of out.
  layout.const @LOCK_ST_SHOWN = 0
  layout.const @LOCK_ST_HINT = 1
  layout.const @LOCK_ST_ENTERED = 2     // code points entered
  layout.const @LOCK_ST_CLOCK = 3       // 1 while the minute timer is armed
  layout.const @LOCK_ST_LAYERS = 4      // 1 while the greeter's surfaces exist
  layout.const @LOCK_ST_SETTLED = 5     // 1: shown, built and placed, no work
                                        // pending or running, no shake step
  layout.const @LOCK_ST_WORDS = 6

  layout.struct @lock_ui expect_size 672 {
    layout.field @llock : i64           // spinlock of @pw / @pwlen
    layout.field @wake : @wait
    layout.field @pending : i64         // LOCK_P_* bits
    layout.field @task : !llvm.ptr
    layout.field @timer : @timer        // the next minute boundary
    layout.field @scene : !llvm.ptr     // full-screen layer: clock, date, hint
    layout.field @surf : !llvm.ptr
    layout.field @fscene : !llvm.ptr    // field layer: fill, dots, caret
    layout.field @fsurf : !llvm.ptr
    layout.field @w : i64
    layout.field @h : i64
    layout.field @scale : i64
    layout.field @shown : i64           // 1 while the greeter is up
    layout.field @hint : i64            // LOCK_H_*
    layout.field @hasp : i64            // 1 when a password is set
    layout.field @id_clock : i64
    layout.field @id_date : i64
    layout.field @id_hint : i64
    layout.field @id_dots : i64
    layout.field @id_caret : i64
    layout.field @fx : i64
    layout.field @fy : i64
    layout.field @fw : i64
    layout.field @fh : i64
    layout.field @minute : i64          // shown clock value (unix minute, -1: none)
    layout.field @shake : i64           // shake steps issued (0: none running)
    layout.field @k_ret : i64           // key codes (ui_key_lookup)
    layout.field @k_kpent : i64
    layout.field @k_bs : i64
    layout.field @k_esc : i64
    layout.field @pwlen : i64
    layout.field @pw : i8 count 256
    layout.field @client : @desk_client
    layout.field @retry : i64           // 1: the greeter is to be built again (a build failed)
    layout.field @ready : @wait         // signalled after the first show (lock_start)
    layout.field @idle : i64            // 1 while the lock task waits with no work taken
  }
}
