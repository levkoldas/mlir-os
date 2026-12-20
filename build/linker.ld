/* Single statically located PVH image at R0_IMAGE_BASE (--defsym): 2 MiB,
 * or build.sh V3_BASE for the x86-64-v3 copy of a fat image.
 *
 * .boot: the PVH entry (32-bit code up to the switch to long mode) and the
 * interrupt stubs, compiler-generated code without function symbols.  Their
 * input sections .r0boot and .r0isr are not marked executable (the text segment is, and
 * paging is off until the stub's own tables), so BOLT (build.sh bolt_fat),
 * which disassembles every executable section and rewrites .text in place,
 * treats it as data: it neither decodes the 32-bit code as 64-bit nor moves
 * it, and updates its relocations to the code it moves.
 *
 * .text: cold code, then hot code, then the rest.  The
 * code generator puts every function in its own section (ThinLTO in lld),
 * functions it knows to be cold (profile counts, `cold` callers, the
 * outlined `.cold.N` parts of hot/cold splitting) in `.text.unlikely.*`,
 * the cold blocks the machine function splitter cuts off in `.text.split.*`
 * and profile-hot functions in `.text.hot.*`.  An input section goes to the
 * first rule that matches it, so the cold and hot rules precede the
 * catch-all: cold code is packed away from the hot and warm code, which
 * stays contiguous (hot/cold placement, spec 24.6, 36.6).
 *
 * __llvm_prf_*: counters, per-function records and names of an
 * instrumented (PGO) image (build.sh pgo); __r0_prf_cnts_start/_end bound
 * the counters for r0_prof_dump (r0-gen profdump).  Empty in other images.
 */
PHDRS {
    note PT_NOTE FLAGS(4);
    text PT_LOAD FLAGS(5);
    data PT_LOAD FLAGS(6);
}

SECTIONS {
    . = R0_IMAGE_BASE;
    __image_start = .;
    .note.Xen : { *(.note.Xen) } :note

    .boot : ALIGN(4096) {
        *(.r0boot)
        *(.r0isr)
    } :text

    .text : ALIGN(4096) {
        *(.text.unlikely.* .text.split.*)
        *(.text.hot.*)
        *(.text .text.*)
        __text_end = .;
    } :text

    .rodata : ALIGN(4096) {
        *(.rodata*)
        *(.rodata.ap)
    } :text

    /* Interrupt stub descriptors (LowerNative.cpp), bounded by the
       linker-generated __start_r0_isr / __stop_r0_isr. */
    r0_isr : { *(r0_isr) } :text

    .data : ALIGN(4096) { *(.data*) } :data

    __llvm_prf_cnts : ALIGN(64) {
        __r0_prf_cnts_start = .;
        *(__llvm_prf_cnts)
        __r0_prf_cnts_end = .;
    } :data
    __llvm_prf_data : ALIGN(8) { *(__llvm_prf_data) } :data
    __llvm_prf_names : { *(__llvm_prf_names) } :data

    /* Kernel symbol table (r0-gen ksyms; read by guest/core/ksyms.mlir)
       behind every section the image loads, so its size never moves code:
       the link holds a zero-filled reservation (r0-gen ksyms --reserve)
       and build.sh writes the table generated from the linked ELF over it
       (r0-gen ksyms --raw, llvm-objcopy --update-section).  Only .bss (not
       loaded) follows it. */
    .ksyms : ALIGN(8) {
        __ksyms = .;
        KEEP(*(.ksyms))
    } :data

    .bss (NOLOAD) : ALIGN(4096) {
        __bss_start = .;
        *(.bss*)
        *(COMMON)
        __bss_end = .;
    } :data

    /DISCARD/ : { *(.eh_frame*) *(.comment*) *(.note.GNU-stack) }
}

/* The PVH entry is the first byte of .boot, one page above the image base
   (the Xen note precedes it): build.sh links the baseline copy of a fat
   image with the x86-64-v3 copy's entry as the constant V3_BASE + 0x1000,
   so the two copies link concurrently. */
ASSERT(pvh_entry == R0_IMAGE_BASE + 0x1000,
       "pvh_entry must be the first byte of .boot at R0_IMAGE_BASE + 0x1000")
