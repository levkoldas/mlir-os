// Durable desktop settings (guest/desktop/settings.mlir): keys, values,
// the stored record and the in-memory state.
module {
  // Keys (settings_get / settings_set integer keys first, then the
  // string-valued ones; listeners receive the key that changed).
  layout.const @SET_SCHEME = 0          // SCHEME_DARK | SCHEME_LIGHT
  layout.const @SET_WALLPAPER = 1       // store object id, 0: the default
  layout.const @SET_MOTION = 2          // MOTION_FULL | MOTION_REDUCED
  layout.const @SET_DOCK_AUTOHIDE = 3   // 1 auto-hide, 0 always shown
  layout.const @SET_INT_KEYS = 4        // integer keys are 0 .. 3
  layout.const @SET_TZ = 4              // POSIX TZ string (settings_set_tz)
  layout.const @SET_PASSWORD = 5        // PHC record (settings_set_password)

  layout.const @MOTION_FULL = 0
  layout.const @MOTION_REDUCED = 1

  // Name of the system object holding the record (net/sysobj.mlir).
  layout.const @SETTINGS_NAME_LEN = 16  // "desktop.settings"
  // Format of the stored record; another value reads as -EINVAL.
  layout.const @SETTINGS_VERSION = 1
  layout.const @SETTINGS_TZ_MAX = 64    // bytes of a stored TZ string
  layout.const @SETTINGS_PHC_MAX = 128  // bytes of a stored PHC string
  layout.const @SETTINGS_LISTENERS = 16
  // A put that finds another sysobj writer busy (-EAGAIN with a store
  // mounted) retries after SETTINGS_RETRY_NS, at most SETTINGS_RETRIES
  // times (writers hold it for one shard-0 commit).
  layout.const @SETTINGS_RETRIES = 1000
  layout.const @SETTINGS_RETRY_NS = 1000000

  // The stored record (sysobj data), little-endian words.
  layout.struct @settings_rec expect_size 256 {
    layout.field @version : i64
    layout.field @scheme : i64
    layout.field @wallpaper : i64
    layout.field @motion : i64
    layout.field @dock_autohide : i64
    layout.field @tz_len : i64          // 0: unset (boot argument tz=)
    layout.field @phc_len : i64         // 0: no password
    layout.field @tz : i8 count 64
    layout.field @phc : i8 count 128
    layout.field @pad : i64
  }

  // The module's state (one static instance).
  layout.struct @settings expect_size 696 {
    layout.field @mu : @mutex           // serialises loads and changes
    layout.field @amu : @mutex          // serialises applying scheme / motion
    layout.field @loaded : i64          // 1 once a load settled the record
    layout.field @err : i64             // the last load's store error (the
                                        // record could not be read): 0 or
                                        // -errno while @loaded is 0
    layout.field @rec : @settings_rec   // current values
    layout.field @nlisten : i64         // listeners registered (published release)
    layout.field @llock : i64           // spinlock of registration
    layout.field @fn : !llvm.ptr count 16
    layout.field @ctx : !llvm.ptr count 16
    layout.field @pad : i64 count 5
  }
}
