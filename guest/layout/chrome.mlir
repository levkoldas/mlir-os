// The desktop chrome's task (guest/desktop/chrome.mlir): the bar, the
// dock, the notification cards and the OSD each register a client whose
// work function the one chrome task runs when kicked or when the
// client's deadline passes.
module {
  layout.const @CHROME_CLIENTS = 8
  // Overlay z order above DESK_Z_OVERLAY: the dock, its tooltip, the
  // notification cards, the OSD.
  layout.const @CHROME_Z_DOCK = 0
  layout.const @CHROME_Z_TIP = 1
  layout.const @CHROME_Z_CARDS = 2
  layout.const @CHROME_Z_OSD = 3

  // @pending[k] is set (atomically) by chrome_kick from any context;
  // @deadline[k] is the client's next deadline (monotonic ns, 0 none),
  // written only by the task.
  // @go is signalled once chrome_start registered the components (the
  // task's first round waits for it); @ready after the task's first round (chrome_start waits
  // for it, so the components' first frames precede desktop_ready).
  layout.struct @chrome {
    layout.field @wake : @wait
    layout.field @ready : @wait
    layout.field @go : @wait
    layout.field @timer : @timer
    layout.field @lock : i64
    layout.field @n : i64
    layout.field @fn : !llvm.ptr count @CHROME_CLIENTS
    layout.field @ctx : !llvm.ptr count @CHROME_CLIENTS
    layout.field @pending : i64 count @CHROME_CLIENTS
    layout.field @deadline : i64 count @CHROME_CLIENTS
  }
}
