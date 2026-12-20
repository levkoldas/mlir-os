// Venus command encoder: Vulkan commands serialized in the wire format of
// the Venus protocol (VK_EXT_command_serialization and
// VK_MESA_venus_protocol; virglrenderer 1.3.0 src/venus/venus-protocol,
// the decoder vn_protocol_renderer_*.h this encoder mirrors; Mesa's
// src/virtio/vulkan is the reference guest driver), carried by SUBMIT_3D
// to a Venus context (CTX_CREATE with the VENUS capset 4,
// virtio/gpu.mlir) whose render server replays it on the host's Vulkan
// driver (spec §16.2, §16.4, §37.3).
//
// Wire format: little-endian, 4-byte aligned; a command is its
// VkCommandTypeEXT (u32) and VkCommandFlagsEXT (u32: bit 0
// VK_COMMAND_GENERATE_REPLY_BIT_EXT) followed by its arguments in
// declaration order: 32-bit scalars and enums as u32, VkDeviceSize and
// size_t as u64, every handle (dispatchable or not) as the u64 object id
// the guest chose for it, a pointer as a u64 (0: null, else the array
// size: 1 for a single struct), an array as its u64 element count then
// the elements, a string as its u64 size including the NUL then the
// bytes padded to 4, a struct as its sType (u32), its pNext chain (a u64
// pointer, then the next struct's sType, pNext and fields) and its
// fields.  An output struct the host fills is sent as its pointer only.
// A reply (to a command with the reply bit) goes into the reply stream
// (vkSetReplyCommandStreamMESA: a shared-memory blob of the context):
// the command type, the VkResult of a function returning one, then the
// output pointers' contents in the same encoding.
//
// The encoder is table-driven, like a printf for the wire format: every
// command is a format string mirroring its decoder token by token, and
// vn_emit expands it into the stream (render/virgl.mlir's growable dword
// buffer, virgl_room; an allocation failure is latched there):
//   decimal  a u32 literal (1065353216 = 1.0f; 4294967295 = ~0)
//   decimalL a u64 literal (array sizes)
//   w q      the next value as a u32 / u64 (handles, sizes, flags)
//   z o      a u64 0 (null pointer, empty array, null handle) / 1
//            (pointer to one struct)
//   s        the next value is a NUL-terminated string: size, bytes, pad
//   a        the next two values are a pointer to u32 words and their
//            count: the words
// so a command's layout is one reviewable line next to its decoder.
// Cost: O(format length + payload) per command.
//
// Commands (vn_<name>(e, args...), the documented arguments in order; e
// is a virgl_new encoder):
//   protocol   set_reply seek_reply
//   instance   create_instance enumerate_physical_devices get_properties
//              get_features get_queue_families get_memory_properties
//   device     create_device get_device_queue
//   memory     allocate_memory free_memory create_buffer destroy_buffer
//              buffer_requirements bind_buffer create_image destroy_image
//              image_requirements bind_image create_image_view
//              destroy_image_view create_sampler
//   pipelines  create_shader_module create_set_layout_ubo
//              create_set_layout_tex create_pipeline_layout
//              create_descriptor_pool allocate_set free_set write_image
//              write_ubo create_pipeline
//   commands   create_command_pool allocate_command_buffer begin_commands
//              end_commands cmd_barrier cmd_layout cmd_copy_image
//              cmd_buffer_to_image cmd_image_to_buffer cmd_begin_rendering
//              cmd_end_rendering cmd_bind_pipeline cmd_viewport cmd_scissor
//              cmd_bind_ubo cmd_bind_tex cmd_bind_vertices cmd_draw
//              cmd_push queue_submit
//   compute    create_device_compute create_set_layout_ssbo
//              create_pipeline_layout_compute create_descriptor_pool_ssbo
//              write_ssbo create_compute_pipeline cmd_bind_compute
//              cmd_bind_set_compute cmd_dispatch cmd_buffer_barrier
module {
  llvm.func @virgl_room(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @strlen(!llvm.ptr) -> i64

  // Command formats (header): one per vn_ function below.
  llvm.mlir.global internal constant @f_set_reply("178 0 o w 0L q\00")
  llvm.mlir.global internal constant @f_seek_reply("179 0 q\00")
  llvm.mlir.global internal constant @f_create_instance("0 1 o 1 z 0 o 0 z z 0 z 0 w 0 z 0 z z o q\00")
  llvm.mlir.global internal constant @f_enumerate_physical_devices("2 1 q o 1 1L q\00")
  llvm.mlir.global internal constant @f_get_properties("6 1 q o\00")
  llvm.mlir.global internal constant @f_get_features("3 1 q o\00")
  llvm.mlir.global internal constant @f_get_queue_families("7 1 q o 8 8L\00")
  llvm.mlir.global internal constant @f_get_memory_properties("8 1 q o 32L 16L\00")
  llvm.mlir.global internal constant @f_create_device("11 1 q o 3 o 1000044003 z 1 0 1 1L 2 z 0 w 1 1L 1065353216 0 z 0 z o 0 0 0 0 0 0 0 w 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 z o q\00")
  llvm.mlir.global internal constant @f_get_device_queue("155 0 q o 1000145003 o 1000384005 z w 0 w 0 o q\00")
  llvm.mlir.global internal constant @f_allocate_memory("21 1 q o 5 z q w z o q\00")
  llvm.mlir.global internal constant @f_free_memory("22 0 q q z\00")
  llvm.mlir.global internal constant @f_create_buffer("50 1 q o 12 z 0 q w 0 0 z z o q\00")
  llvm.mlir.global internal constant @f_destroy_buffer("51 0 q q z\00")
  llvm.mlir.global internal constant @f_buffer_requirements("30 1 q q o\00")
  llvm.mlir.global internal constant @f_bind_buffer("28 1 q q q 0L\00")
  llvm.mlir.global internal constant @f_create_image("54 1 q o 14 z w 1 w w w 1 1 1 1 0 w 0 0 z 0 z o q\00")
  llvm.mlir.global internal constant @f_destroy_image("55 0 q q z\00")
  llvm.mlir.global internal constant @f_image_requirements("31 1 q q o\00")
  llvm.mlir.global internal constant @f_bind_image("29 1 q q q 0L\00")
  llvm.mlir.global internal constant @f_create_image_view("57 1 q o 15 z 0 q 1 w 0 0 0 0 1 0 1 0 1 z o q\00")
  llvm.mlir.global internal constant @f_destroy_image_view("58 0 q q z\00")
  llvm.mlir.global internal constant @f_create_sampler("70 1 q o 31 z 0 w w 0 2 2 2 0 0 1065353216 0 0 0 0 0 0 z o q\00")
  llvm.mlir.global internal constant @f_create_shader_module("59 1 q o 16 z 0 q q a z o q\00")
  llvm.mlir.global internal constant @f_create_set_layout_ubo("72 1 q o 32 z 0 1 1L 0 8 1 16 z z o q\00")
  llvm.mlir.global internal constant @f_create_set_layout_tex("72 1 q o 32 z 0 3 3L 0 1 1 16 z 1 1 1 16 z 2 1 1 16 z z o q\00")
  llvm.mlir.global internal constant @f_create_pipeline_layout("68 1 q o 30 z 0 3 3L q q q 1 1L 1 0 16 z o q\00")
  llvm.mlir.global internal constant @f_create_descriptor_pool("74 1 q o 33 z 1 w 2 2L 8 w 1 w z o q\00")
  llvm.mlir.global internal constant @f_allocate_set("77 0 q o 34 z q 1 1L q 1L q\00")
  llvm.mlir.global internal constant @f_free_set("78 0 q q 1 1L q\00")
  llvm.mlir.global internal constant @f_write_image("79 0 q 1 1L 35 z q w 0 1 1 1L q q 1 z z 0 z\00")
  llvm.mlir.global internal constant @f_write_ubo("79 0 q 1 1L 35 z q 0 0 1 8 z 1L q q q z 0 z\00")
  llvm.mlir.global internal constant @f_create_pipeline("65 1 q z 1 1L 28 o 1000044002 z 0 1 1L w 0 0 0 2 2L 18 z 0 1 q s z 18 z 0 16 q s z o 19 z 0 1 1L 0 64 0 4 4L 0 0 109 0 1 0 109 16 2 0 109 32 3 0 109 48 o 20 z 0 3 0 z o 22 z 0 1 z 1 z o 23 z 0 0 0 0 0 0 0 0 0 0 1065353216 o 24 z 0 1 0 0 z 0 0 z o 26 z 0 0 0 1 1L w 1 w 0 1 7 0 15 4L 0 0 0 0 o 27 z 0 2 2L 0 1 q z 0 z 4294967295 z 1L q\00")
  llvm.mlir.global internal constant @f_create_command_pool("85 1 q o 39 z 2 w z o q\00")
  llvm.mlir.global internal constant @f_allocate_command_buffer("88 1 q o 40 z q 0 1 1L q\00")
  llvm.mlir.global internal constant @f_begin_commands("90 0 q o 42 z 1 z\00")
  llvm.mlir.global internal constant @f_end_commands("91 0 q\00")
  llvm.mlir.global internal constant @f_cmd_barrier("126 0 q w w 0 1 1L 46 z w w 0 z 0 z\00")
  llvm.mlir.global internal constant @f_cmd_layout("126 0 q w w 0 0 z 0 z 1 1L 45 z w w w w 4294967295 4294967295 q 1 0 1 0 1\00")
  llvm.mlir.global internal constant @f_cmd_copy_image("113 0 q q 1 q 1 1 1L 1 0 0 1 w w 0 1 0 0 1 w w 0 w w 1\00")
  llvm.mlir.global internal constant @f_cmd_buffer_to_image("115 0 q q q 1 1 1L q w 0 1 0 0 1 w w 0 w w 1\00")
  llvm.mlir.global internal constant @f_cmd_image_to_buffer("116 0 q q 1 q 1 1L q w 0 1 0 0 1 w w 0 w w 1\00")
  llvm.mlir.global internal constant @f_cmd_begin_rendering("213 0 q o 1000044000 z 0 0 0 w w 1 0 1 1L 1000044001 z q 1 0 z 0 w 0 0 0 4L 0 0 0 0 z z\00")
  llvm.mlir.global internal constant @f_cmd_end_rendering("214 0 q\00")
  llvm.mlir.global internal constant @f_cmd_bind_pipeline("93 0 q 0 q\00")
  llvm.mlir.global internal constant @f_cmd_viewport("94 0 q 0 1 1L 0 0 w w 0 1065353216\00")
  llvm.mlir.global internal constant @f_cmd_scissor("95 0 q 0 1 1L w w w w\00")
  llvm.mlir.global internal constant @f_cmd_bind_ubo("103 0 q 0 q 0 1 1L q 1 1L w\00")
  llvm.mlir.global internal constant @f_cmd_bind_tex("103 0 q 0 q w 1 1L q 0 z\00")
  llvm.mlir.global internal constant @f_cmd_bind_vertices("105 0 q 0 1 1L q 1L q\00")
  llvm.mlir.global internal constant @f_cmd_draw("106 0 q w 1 w 0\00")
  llvm.mlir.global internal constant @f_cmd_push("132 0 q q 1 0 16 16L a\00")
  llvm.mlir.global internal constant @f_queue_submit("18 0 q 1 1L 4 z 0 z z 1 1L q 0 z z\00")
  llvm.mlir.global internal constant @f_create_device_compute("11 1 q o 3 z 0 1 1L 2 z 0 w 1 1L 1065353216 0 z 0 z z z o q\00")
  llvm.mlir.global internal constant @f_create_set_layout_ssbo("72 1 q o 32 z 0 2 2L 0 7 1 32 z 1 7 1 32 z z o q\00")
  llvm.mlir.global internal constant @f_create_pipeline_layout_compute("68 1 q o 30 z 0 1 1L q 0 z z o q\00")
  llvm.mlir.global internal constant @f_create_descriptor_pool_ssbo("74 1 q o 33 z 0 1 1 1L 7 2 z o q\00")
  llvm.mlir.global internal constant @f_write_ssbo("79 0 q 1 1L 35 z q w 0 1 7 z 1L q q q z 0 z\00")
  llvm.mlir.global internal constant @f_create_compute_pipeline("66 1 q z 1 1L 29 z 0 18 z 0 32 q s z q z 4294967295 z 1L q\00")
  llvm.mlir.global internal constant @f_cmd_bind_compute("93 0 q 1 q\00")
  llvm.mlir.global internal constant @f_cmd_bind_set_compute("103 0 q 1 q 0 1 1L q 0 z\00")
  llvm.mlir.global internal constant @f_cmd_dispatch("110 0 q w 1 1\00")
  llvm.mlir.global internal constant @f_cmd_buffer_barrier("126 0 q w w 0 0 z 1 1L 44 z w w 4294967295 4294967295 q q q 0 z\00")

  //===-- the serializer --------------------------------------------------===//

  func.func private @put32(%e: !llvm.ptr, %v: i64) {
    %c1 = arith.constant 1 : i64
    %p = llvm.call @virgl_room(%e, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      %t = arith.trunci %v : i64 to i32
      llvm.store %t, %p : i32, !llvm.ptr
    }
    return
  }

  func.func private @put64(%e: !llvm.ptr, %v: i64) {
    %c2 = arith.constant 2 : i64
    %p = llvm.call @virgl_room(%e, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      llvm.store %v, %p {alignment = 4 : i64} : i64, !llvm.ptr
    }
    return
  }

  // n bytes at src, zero-padded to whole dwords.
  func.func private @put_bytes(%e: !llvm.ptr, %src: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %r = arith.addi %n, %c3 : i64
    %words = arith.shrui %r, %c2 : i64
    %p = llvm.call @virgl_room(%e, %words) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    %some = arith.cmpi ne, %words, %c0 : i64
    %go = arith.andi %ok, %some : i1
    scf.if %go {
      // The last dword first (zero padding), then the bytes over it.
      %c1 = arith.constant 1 : i64
      %lastw = arith.subi %words, %c1 : i64
      %lp = llvm.getelementptr %p[%lastw] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %z32 = arith.constant 0 : i32
      llvm.store %z32, %lp : i32, !llvm.ptr
      %d = llvm.call @memcpy(%p, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  // Appends the encoding format fmt (header) describes, taking its values
  // from vals (i64 each, pointers as integers).
  func.func private @vn_emit(%e: !llvm.ptr, %fmt: !llvm.ptr, %vals: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c76 = arith.constant 76 : i64
    cf.br ^next(%c0, %c0 : i64, i64)
  ^next(%pos: i64, %vi: i64):
    %cp = llvm.getelementptr %fmt[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c8 = llvm.load %cp : !llvm.ptr -> i8
    %c = arith.extui %c8 : i8 to i64
    %p1 = arith.addi %pos, %c1 : i64
    %vp = llvm.getelementptr %vals[%vi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %vi1 = arith.addi %vi, %c1 : i64
    %vi2 = arith.addi %vi, %c2 : i64
    cf.switch %c : i64, [
      default: ^num(%pos, %c0 : i64, i64),
      0: ^done,
      32: ^next(%p1, %vi : i64, i64),
      119: ^w,
      113: ^q,
      122: ^z,
      111: ^o,
      115: ^s,
      97: ^a
    ]
  ^w:
    %wv = llvm.load %vp : !llvm.ptr -> i64
    func.call @put32(%e, %wv) : (!llvm.ptr, i64) -> ()
    cf.br ^next(%p1, %vi1 : i64, i64)
  ^q:
    %qv = llvm.load %vp : !llvm.ptr -> i64
    func.call @put64(%e, %qv) : (!llvm.ptr, i64) -> ()
    cf.br ^next(%p1, %vi1 : i64, i64)
  ^z:
    func.call @put64(%e, %c0) : (!llvm.ptr, i64) -> ()
    cf.br ^next(%p1, %vi : i64, i64)
  ^o:
    func.call @put64(%e, %c1) : (!llvm.ptr, i64) -> ()
    cf.br ^next(%p1, %vi : i64, i64)
  ^s:
    %sv = llvm.load %vp : !llvm.ptr -> i64
    %sp = llvm.inttoptr %sv : i64 to !llvm.ptr
    %sl = llvm.call @strlen(%sp) : (!llvm.ptr) -> i64
    %sn = arith.addi %sl, %c1 : i64
    func.call @put64(%e, %sn) : (!llvm.ptr, i64) -> ()
    func.call @put_bytes(%e, %sp, %sn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    cf.br ^next(%p1, %vi1 : i64, i64)
  ^a:
    %av = llvm.load %vp : !llvm.ptr -> i64
    %ap = llvm.inttoptr %av : i64 to !llvm.ptr
    %np = llvm.getelementptr %vals[%vi1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %an = llvm.load %np : !llvm.ptr -> i64
    %ab = arith.muli %an, %c4 : i64
    func.call @put_bytes(%e, %ap, %ab) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    cf.br ^next(%p1, %vi2 : i64, i64)
  ^num(%np0: i64, %acc: i64):
    // Decimal digits, then 'L' for a u64.
    %dp = llvm.getelementptr %fmt[%np0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d8 = llvm.load %dp : !llvm.ptr -> i8
    %d = arith.extui %d8 : i8 to i64
    %dv = arith.subi %d, %c48 : i64
    %isd = arith.cmpi ult, %dv, %c10 : i64
    %np1 = arith.addi %np0, %c1 : i64
    cf.cond_br %isd, ^digit(%np1, %acc, %dv : i64, i64, i64), ^lit(%np0, %acc, %d : i64, i64, i64)
  ^digit(%np2: i64, %acc2: i64, %dig: i64):
    %m = arith.muli %acc2, %c10 : i64
    %acc3 = arith.addi %m, %dig : i64
    cf.br ^num(%np2, %acc3 : i64, i64)
  ^lit(%np3: i64, %val: i64, %suffix: i64):
    %long = arith.cmpi eq, %suffix, %c76 : i64
    cf.cond_br %long, ^lit64(%np3, %val : i64, i64), ^lit32(%np3, %val : i64, i64)
  ^lit64(%np4: i64, %v64: i64):
    func.call @put64(%e, %v64) : (!llvm.ptr, i64) -> ()
    %np5 = arith.addi %np4, %c1 : i64
    cf.br ^next(%np5, %vi : i64, i64)
  ^lit32(%np6: i64, %v32: i64):
    func.call @put32(%e, %v32) : (!llvm.ptr, i64) -> ()
    cf.br ^next(%np6, %vi : i64, i64)
  ^done:
    return
  }

  //===-- commands --------------------------------------------------------===//

  // vkSetReplyCommandStreamMESA (178): replies go to bytes [0, size) of the
  // context's shared-memory blob res (from its start: offset 0).
  func.func @vn_set_reply(%e: !llvm.ptr, %res: i64, %size: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %res, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %size, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_set_reply : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkSeekReplyCommandStreamMESA (179): the next reply at byte pos.
  func.func @vn_seek_reply(%e: !llvm.ptr, %pos: i64) {
    %nvals = arith.constant 1 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pos, %v0 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_seek_reply : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateInstance (0, reply): instance id, VkApplicationInfo with
  // apiVersion api (no layers or extensions: the renderer adds its own).
  func.func @vn_create_instance(%e: !llvm.ptr, %api: i64, %id: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %api, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_instance : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkEnumeratePhysicalDevices (2, reply): the first physical device of
  // instance inst named id (count 1: VK_INCOMPLETE when there are more).
  func.func @vn_enumerate_physical_devices(%e: !llvm.ptr, %inst: i64, %id: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %inst, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_enumerate_physical_devices : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkGetPhysicalDeviceProperties (6, reply).
  func.func @vn_get_properties(%e: !llvm.ptr, %pd: i64) {
    %nvals = arith.constant 1 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pd, %v0 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_get_properties : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkGetPhysicalDeviceFeatures (3, reply).
  func.func @vn_get_features(%e: !llvm.ptr, %pd: i64) {
    %nvals = arith.constant 1 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pd, %v0 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_get_features : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkGetPhysicalDeviceQueueFamilyProperties (7, reply): up to 8 families.
  func.func @vn_get_queue_families(%e: !llvm.ptr, %pd: i64) {
    %nvals = arith.constant 1 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pd, %v0 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_get_queue_families : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkGetPhysicalDeviceMemoryProperties (8, reply).
  func.func @vn_get_memory_properties(%e: !llvm.ptr, %pd: i64) {
    %nvals = arith.constant 1 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pd, %v0 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_get_memory_properties : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateDevice (11, reply): device id on pd with one queue of family
  // qf (priority 1.0), dynamic rendering (VkPhysicalDeviceDynamicRenderingFeatures
  // chained) and VkPhysicalDeviceFeatures.dualSrcBlend = dual.
  func.func @vn_create_device(%e: !llvm.ptr, %pd: i64, %qf: i64, %dual: i64, %id: i64) {
    %nvals = arith.constant 4 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %qf, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dual, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v3 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_device : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkGetDeviceQueue2 (155): queue 0 of family qf as id, bound to virtio-gpu
  // ring ring (VkDeviceQueueTimelineInfoMESA): fences on that ring retire
  // after the queue's work.
  func.func @vn_get_device_queue(%e: !llvm.ptr, %dev: i64, %ring: i64, %qf: i64, %id: i64) {
    %nvals = arith.constant 4 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %ring, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %qf, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v3 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_get_device_queue : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkAllocateMemory (21, reply): size bytes of memory type ty as id.
  func.func @vn_allocate_memory(%e: !llvm.ptr, %dev: i64, %size: i64, %ty: i64, %id: i64) {
    %nvals = arith.constant 4 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %size, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %ty, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v3 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_allocate_memory : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkFreeMemory (22).
  func.func @vn_free_memory(%e: !llvm.ptr, %dev: i64, %mem: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %mem, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_free_memory : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateBuffer (50, reply): size bytes, usage flags, exclusive.
  func.func @vn_create_buffer(%e: !llvm.ptr, %dev: i64, %size: i64, %usage: i64, %id: i64) {
    %nvals = arith.constant 4 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %size, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %usage, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v3 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_buffer : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkDestroyBuffer (51).
  func.func @vn_destroy_buffer(%e: !llvm.ptr, %dev: i64, %buf: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %buf, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_destroy_buffer : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkGetBufferMemoryRequirements (30, reply).
  func.func @vn_buffer_requirements(%e: !llvm.ptr, %dev: i64, %buf: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %buf, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_buffer_requirements : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkBindBufferMemory (28, reply) at offset 0.
  func.func @vn_bind_buffer(%e: !llvm.ptr, %dev: i64, %buf: i64, %mem: i64) {
    %nvals = arith.constant 3 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %buf, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %mem, %v2 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_bind_buffer : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateImage (54, reply): 2D, w x h of format fmt, create flags
  // (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT 8: views of other compatible
  // formats), one level and layer, single-sampled, optimal tiling, usage
  // flags, initially undefined.
  func.func @vn_create_image(%e: !llvm.ptr, %dev: i64, %flags: i64, %fmt: i64, %w: i64, %h: i64, %usage: i64, %id: i64) {
    %nvals = arith.constant 7 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %flags, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fmt, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %w, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %h, %v4 : i64, !llvm.ptr
    %v5 = llvm.getelementptr %v[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %usage, %v5 : i64, !llvm.ptr
    %v6 = llvm.getelementptr %v[6] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v6 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_image : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkDestroyImage (55).
  func.func @vn_destroy_image(%e: !llvm.ptr, %dev: i64, %img: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %img, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_destroy_image : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkGetImageMemoryRequirements (31, reply).
  func.func @vn_image_requirements(%e: !llvm.ptr, %dev: i64, %img: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %img, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_image_requirements : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkBindImageMemory (29, reply) at offset 0.
  func.func @vn_bind_image(%e: !llvm.ptr, %dev: i64, %img: i64, %mem: i64) {
    %nvals = arith.constant 3 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %img, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %mem, %v2 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_bind_image : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateImageView (57, reply): 2D view of image as format fmt, identity
  // swizzle, colour aspect, level 0, layer 0.
  func.func @vn_create_image_view(%e: !llvm.ptr, %dev: i64, %img: i64, %fmt: i64, %id: i64) {
    %nvals = arith.constant 4 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %img, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fmt, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v3 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_image_view : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkDestroyImageView (58).
  func.func @vn_destroy_image_view(%e: !llvm.ptr, %dev: i64, %view: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %view, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_destroy_image_view : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateSampler (70, reply): mag = min = filter, clamp to edge, no
  // mipmapping, normalized coordinates.
  func.func @vn_create_sampler(%e: !llvm.ptr, %dev: i64, %filter: i64, %id: i64) {
    %nvals = arith.constant 4 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %filter, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %filter, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v3 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_sampler : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateShaderModule (59, reply): n SPIR-V words at code.
  func.func @vn_create_shader_module(%e: !llvm.ptr, %dev: i64, %bytes: i64, %n: i64, %code: !llvm.ptr, %id: i64) {
    %nvals = arith.constant 6 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %bytes, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %n, %v2 : i64, !llvm.ptr
    %code_i3 = llvm.ptrtoint %code : !llvm.ptr to i64
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %code_i3, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %n, %v4 : i64, !llvm.ptr
    %v5 = llvm.getelementptr %v[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v5 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_shader_module : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateDescriptorSetLayout (72, reply): binding 0, one dynamic
  // uniform buffer for the fragment stage.
  func.func @vn_create_set_layout_ubo(%e: !llvm.ptr, %dev: i64, %id: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_set_layout_ubo : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateDescriptorSetLayout (72, reply): bindings 0 .. 2, one combined
  // image sampler each, fragment stage.
  func.func @vn_create_set_layout_tex(%e: !llvm.ptr, %dev: i64, %id: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_set_layout_tex : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreatePipelineLayout (68, reply): sets s0, s1, s2; 16 bytes of
  // vertex push constants.
  func.func @vn_create_pipeline_layout(%e: !llvm.ptr, %dev: i64, %s0: i64, %s1: i64, %s2: i64, %id: i64) {
    %nvals = arith.constant 5 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %s0, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %s1, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %s2, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v4 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_pipeline_layout : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateDescriptorPool (74, reply): sets individually freeable, up
  // to sets sets, ubos dynamic uniform buffers and images combined image
  // samplers.
  func.func @vn_create_descriptor_pool(%e: !llvm.ptr, %dev: i64, %sets: i64, %ubos: i64, %images: i64, %id: i64) {
    %nvals = arith.constant 5 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %sets, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %ubos, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %images, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v4 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_descriptor_pool : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkAllocateDescriptorSets (77): one set of layout from pool as id.
  func.func @vn_allocate_set(%e: !llvm.ptr, %dev: i64, %pool: i64, %layout: i64, %id: i64) {
    %nvals = arith.constant 4 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pool, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %layout, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v3 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_allocate_set : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkFreeDescriptorSets (78): set of pool.
  func.func @vn_free_set(%e: !llvm.ptr, %dev: i64, %pool: i64, %set: i64) {
    %nvals = arith.constant 3 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pool, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %set, %v2 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_free_set : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkUpdateDescriptorSets (79): binding of set = (sampler, view) in the
  // general layout.
  func.func @vn_write_image(%e: !llvm.ptr, %dev: i64, %set: i64, %binding: i64, %sampler: i64, %view: i64) {
    %nvals = arith.constant 5 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %set, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %binding, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %sampler, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %view, %v4 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_write_image : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkUpdateDescriptorSets (79): binding 0 of set = range bytes of buf at
  // offset (the dynamic offset adds to it).
  func.func @vn_write_ubo(%e: !llvm.ptr, %dev: i64, %set: i64, %buf: i64, %offset: i64, %range: i64) {
    %nvals = arith.constant 5 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %set, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %buf, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %offset, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %range, %v4 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_write_ubo : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateGraphicsPipelines (65, reply): one pipeline for dynamic
  // rendering into a colour attachment of VkFormat fmt: the vertex entry
  // vs and the fragment entry fs of module, the GPU renderer's vertex
  // layout (binding 0, stride 64, locations 0 .. 3 R32G32B32A32_SFLOAT at
  // 0, 16, 32, 48), triangle lists, dynamic viewport and scissor, no
  // culling, one sample; blend != 0: blend ONE / dst for colour and ONE /
  // ONE_MINUS_SRC_ALPHA for alpha, else blending off (the source written).
  func.func @vn_create_pipeline(%e: !llvm.ptr, %dev: i64, %fmt: i64, %module: i64, %vs: !llvm.ptr, %fs: !llvm.ptr, %blend: i64, %dst: i64, %layout: i64, %id: i64) {
    %nvals = arith.constant 10 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fmt, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %module, %v2 : i64, !llvm.ptr
    %vs_i3 = llvm.ptrtoint %vs : !llvm.ptr to i64
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %vs_i3, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %module, %v4 : i64, !llvm.ptr
    %fs_i5 = llvm.ptrtoint %fs : !llvm.ptr to i64
    %v5 = llvm.getelementptr %v[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fs_i5, %v5 : i64, !llvm.ptr
    %v6 = llvm.getelementptr %v[6] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %blend, %v6 : i64, !llvm.ptr
    %v7 = llvm.getelementptr %v[7] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dst, %v7 : i64, !llvm.ptr
    %v8 = llvm.getelementptr %v[8] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %layout, %v8 : i64, !llvm.ptr
    %v9 = llvm.getelementptr %v[9] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v9 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_pipeline : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateCommandPool (85, reply): resettable buffers for family qf.
  func.func @vn_create_command_pool(%e: !llvm.ptr, %dev: i64, %qf: i64, %id: i64) {
    %nvals = arith.constant 3 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %qf, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v2 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_command_pool : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkAllocateCommandBuffers (88, reply): one primary buffer as id.
  func.func @vn_allocate_command_buffer(%e: !llvm.ptr, %dev: i64, %pool: i64, %id: i64) {
    %nvals = arith.constant 3 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pool, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v2 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_allocate_command_buffer : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkBeginCommandBuffer (90): one-time submit (implicitly reset).
  func.func @vn_begin_commands(%e: !llvm.ptr, %cmd: i64) {
    %nvals = arith.constant 1 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_begin_commands : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkEndCommandBuffer (91).
  func.func @vn_end_commands(%e: !llvm.ptr, %cmd: i64) {
    %nvals = arith.constant 1 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_end_commands : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdPipelineBarrier (126): one global memory barrier.
  func.func @vn_cmd_barrier(%e: !llvm.ptr, %cmd: i64, %src_stage: i64, %dst_stage: i64, %src: i64, %dst: i64) {
    %nvals = arith.constant 5 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %src_stage, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dst_stage, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %src, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dst, %v4 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_barrier : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdPipelineBarrier (126): image's colour level 0 from layout old to
  // layout new.
  func.func @vn_cmd_layout(%e: !llvm.ptr, %cmd: i64, %src_stage: i64, %dst_stage: i64, %src: i64, %dst: i64, %old: i64, %new: i64, %img: i64) {
    %nvals = arith.constant 8 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %src_stage, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dst_stage, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %src, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dst, %v4 : i64, !llvm.ptr
    %v5 = llvm.getelementptr %v[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %old, %v5 : i64, !llvm.ptr
    %v6 = llvm.getelementptr %v[6] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %new, %v6 : i64, !llvm.ptr
    %v7 = llvm.getelementptr %v[7] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %img, %v7 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_layout : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdCopyImage (113): the w x h box at (x, y) of src into dst at
  // (x, y), both in the general layout.
  func.func @vn_cmd_copy_image(%e: !llvm.ptr, %cmd: i64, %src: i64, %dst: i64, %x: i64, %y: i64, %w: i64, %h: i64) {
    %nvals = arith.constant 9 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %src, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dst, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %x, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %y, %v4 : i64, !llvm.ptr
    %v5 = llvm.getelementptr %v[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %x, %v5 : i64, !llvm.ptr
    %v6 = llvm.getelementptr %v[6] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %y, %v6 : i64, !llvm.ptr
    %v7 = llvm.getelementptr %v[7] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %w, %v7 : i64, !llvm.ptr
    %v8 = llvm.getelementptr %v[8] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %h, %v8 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_copy_image : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdCopyBufferToImage (115): rows of row texels from buf at offset
  // into the w x h box at (x, y) of img (general layout).
  func.func @vn_cmd_buffer_to_image(%e: !llvm.ptr, %cmd: i64, %buf: i64, %img: i64, %offset: i64, %row: i64, %x: i64, %y: i64, %w: i64, %h: i64) {
    %nvals = arith.constant 9 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %buf, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %img, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %offset, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %row, %v4 : i64, !llvm.ptr
    %v5 = llvm.getelementptr %v[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %x, %v5 : i64, !llvm.ptr
    %v6 = llvm.getelementptr %v[6] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %y, %v6 : i64, !llvm.ptr
    %v7 = llvm.getelementptr %v[7] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %w, %v7 : i64, !llvm.ptr
    %v8 = llvm.getelementptr %v[8] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %h, %v8 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_buffer_to_image : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdCopyImageToBuffer (116): the w x h box at (x, y) of img (general
  // layout) into buf at offset, rows of row texels.
  func.func @vn_cmd_image_to_buffer(%e: !llvm.ptr, %cmd: i64, %img: i64, %buf: i64, %offset: i64, %row: i64, %x: i64, %y: i64, %w: i64, %h: i64) {
    %nvals = arith.constant 9 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %img, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %buf, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %offset, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %row, %v4 : i64, !llvm.ptr
    %v5 = llvm.getelementptr %v[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %x, %v5 : i64, !llvm.ptr
    %v6 = llvm.getelementptr %v[6] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %y, %v6 : i64, !llvm.ptr
    %v7 = llvm.getelementptr %v[7] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %w, %v7 : i64, !llvm.ptr
    %v8 = llvm.getelementptr %v[8] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %h, %v8 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_image_to_buffer : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdBeginRendering (213): colour attachment view (general layout,
  // stored) over w x h, loaded (load 0: VK_ATTACHMENT_LOAD_OP_LOAD) or
  // cleared to transparent black (1: VK_ATTACHMENT_LOAD_OP_CLEAR).
  func.func @vn_cmd_begin_rendering(%e: !llvm.ptr, %cmd: i64, %w: i64, %h: i64, %view: i64, %load: i64) {
    %nvals = arith.constant 5 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %w, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %h, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %view, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %load, %v4 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_begin_rendering : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdEndRendering (214).
  func.func @vn_cmd_end_rendering(%e: !llvm.ptr, %cmd: i64) {
    %nvals = arith.constant 1 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_end_rendering : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdBindPipeline (93): graphics.
  func.func @vn_cmd_bind_pipeline(%e: !llvm.ptr, %cmd: i64, %pipe: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pipe, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_bind_pipeline : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdSetViewport (94): (0, 0, w, h) given as binary32 bits, depth 0 .. 1.
  func.func @vn_cmd_viewport(%e: !llvm.ptr, %cmd: i64, %wbits: i64, %hbits: i64) {
    %nvals = arith.constant 3 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %wbits, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %hbits, %v2 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_viewport : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdSetScissor (95): w x h at (x, y).
  func.func @vn_cmd_scissor(%e: !llvm.ptr, %cmd: i64, %x: i64, %y: i64, %w: i64, %h: i64) {
    %nvals = arith.constant 5 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %x, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %y, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %w, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %h, %v4 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_scissor : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdBindDescriptorSets (103): set 0 = set with dynamic offset off.
  func.func @vn_cmd_bind_ubo(%e: !llvm.ptr, %cmd: i64, %layout: i64, %set: i64, %off: i64) {
    %nvals = arith.constant 4 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %layout, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %set, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %off, %v3 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_bind_ubo : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdBindDescriptorSets (103): set first = set (no dynamic offsets).
  func.func @vn_cmd_bind_tex(%e: !llvm.ptr, %cmd: i64, %layout: i64, %first: i64, %set: i64) {
    %nvals = arith.constant 4 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %layout, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %first, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %set, %v3 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_bind_tex : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdBindVertexBuffers (105): binding 0 = buf at offset.
  func.func @vn_cmd_bind_vertices(%e: !llvm.ptr, %cmd: i64, %buf: i64, %offset: i64) {
    %nvals = arith.constant 3 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %buf, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %offset, %v2 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_bind_vertices : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdDraw (106): count vertices from first, one instance.
  func.func @vn_cmd_draw(%e: !llvm.ptr, %cmd: i64, %count: i64, %first: i64) {
    %nvals = arith.constant 3 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %count, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %first, %v2 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_draw : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdPushConstants (132): the 16 bytes at words to the vertex stage.
  func.func @vn_cmd_push(%e: !llvm.ptr, %cmd: i64, %layout: i64, %words: !llvm.ptr, %n: i64) {
    %nvals = arith.constant 4 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %layout, %v1 : i64, !llvm.ptr
    %words_i2 = llvm.ptrtoint %words : !llvm.ptr to i64
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %words_i2, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %n, %v3 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_push : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkQueueSubmit (18): command buffer cmd, no semaphores, no fence (the
  // virtio-gpu ring fence of the queue's timeline follows the submission).
  func.func @vn_queue_submit(%e: !llvm.ptr, %queue: i64, %cmd: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %queue, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_queue_submit : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateDevice (11, reply): device id on pd with one queue of family
  // qf (priority 1.0), no extensions, no features enabled (the compute
  // kernels need only Vulkan 1.1 core).
  func.func @vn_create_device_compute(%e: !llvm.ptr, %pd: i64, %qf: i64, %id: i64) {
    %nvals = arith.constant 3 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %qf, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v2 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_device_compute : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateDescriptorSetLayout (72, reply): bindings 0 and 1, one storage
  // buffer each, compute stage.
  func.func @vn_create_set_layout_ssbo(%e: !llvm.ptr, %dev: i64, %id: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_set_layout_ssbo : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreatePipelineLayout (68, reply): the one set layout set, no push
  // constants.
  func.func @vn_create_pipeline_layout_compute(%e: !llvm.ptr, %dev: i64, %set: i64, %id: i64) {
    %nvals = arith.constant 3 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %set, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v2 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_pipeline_layout_compute : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateDescriptorPool (74, reply): one set of two storage buffers
  // (sets not individually freeable: the pool lives as long as its set).
  func.func @vn_create_descriptor_pool_ssbo(%e: !llvm.ptr, %dev: i64, %id: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_descriptor_pool_ssbo : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkUpdateDescriptorSets (79): storage buffer binding of set = range
  // bytes of buf at offset.
  func.func @vn_write_ssbo(%e: !llvm.ptr, %dev: i64, %set: i64, %binding: i64, %buf: i64, %offset: i64, %range: i64) {
    %nvals = arith.constant 6 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %set, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %binding, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %buf, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %offset, %v4 : i64, !llvm.ptr
    %v5 = llvm.getelementptr %v[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %range, %v5 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_write_ssbo : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCreateComputePipelines (66, reply): one pipeline of the GLCompute
  // entry point entry of module with layout (no cache, no specialization,
  // no base pipeline).
  func.func @vn_create_compute_pipeline(%e: !llvm.ptr, %dev: i64, %module: i64, %entry: !llvm.ptr, %layout: i64, %id: i64) {
    %nvals = arith.constant 5 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dev, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %module, %v1 : i64, !llvm.ptr
    %entry_i2 = llvm.ptrtoint %entry : !llvm.ptr to i64
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %entry_i2, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %layout, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %id, %v4 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_create_compute_pipeline : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdBindPipeline (93): compute.
  func.func @vn_cmd_bind_compute(%e: !llvm.ptr, %cmd: i64, %pipe: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pipe, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_bind_compute : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdBindDescriptorSets (103): compute set 0 = set (no dynamic offsets).
  func.func @vn_cmd_bind_set_compute(%e: !llvm.ptr, %cmd: i64, %layout: i64, %set: i64) {
    %nvals = arith.constant 3 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %layout, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %set, %v2 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_bind_set_compute : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdDispatch (110): groups x 1 x 1 workgroups.
  func.func @vn_cmd_dispatch(%e: !llvm.ptr, %cmd: i64, %groups: i64) {
    %nvals = arith.constant 2 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %groups, %v1 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_dispatch : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // vkCmdPipelineBarrier (126): one buffer memory barrier over size bytes
  // of buf at offset (no queue family transfer) between the stages and
  // access masks given.
  func.func @vn_cmd_buffer_barrier(%e: !llvm.ptr, %cmd: i64, %src_stage: i64, %dst_stage: i64, %src: i64, %dst: i64, %buf: i64, %offset: i64, %size: i64) {
    %nvals = arith.constant 8 : i64
    %v = llvm.alloca %nvals x i64 : (i64) -> !llvm.ptr
    %v0 = llvm.getelementptr %v[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cmd, %v0 : i64, !llvm.ptr
    %v1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %src_stage, %v1 : i64, !llvm.ptr
    %v2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dst_stage, %v2 : i64, !llvm.ptr
    %v3 = llvm.getelementptr %v[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %src, %v3 : i64, !llvm.ptr
    %v4 = llvm.getelementptr %v[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dst, %v4 : i64, !llvm.ptr
    %v5 = llvm.getelementptr %v[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %buf, %v5 : i64, !llvm.ptr
    %v6 = llvm.getelementptr %v[6] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %offset, %v6 : i64, !llvm.ptr
    %v7 = llvm.getelementptr %v[7] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %size, %v7 : i64, !llvm.ptr
    %f = llvm.mlir.addressof @f_cmd_buffer_barrier : !llvm.ptr
    func.call @vn_emit(%e, %f, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }
}
