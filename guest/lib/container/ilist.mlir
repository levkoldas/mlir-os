// Intrusive doubly linked lists: the circular list with a sentinel head
// (Knuth, TAOCP vol. 1, 2.2.5, "doubly linked lists"; the Linux list_head).
// The caller embeds an @ilist_node (guest/layout/ilist.mlir) in each element
// and owns a head of the same record; the list never allocates.  A node is
// unlinked without knowing its list, so any element can leave in O(1).
//
// A head whose words are zero is an empty list, so heads in zero-filled
// globals and allocations need no initialisation: the first insertion
// turns it into the circular form (head.next = head.prev = head when
// empty).  A removed node is left linked to itself (il_linked is false).
//
// Every operation is O(1).  No locking: the owner
// serialises access to a list and its nodes.
//
//   il_init(h)                     empty list (also: zero-fill)
//   il_empty(h) -> i1
//   il_push(h, n)                  insert n at the front
//   il_push_back(h, n)             insert n at the back
//   il_remove(n)                   unlink n from whichever list holds it
//   il_pop(h) -> n | null          remove and return the front node
//   il_first(h) -> n | null        front node (not removed)
//   il_last(h) -> n | null         back node (not removed)
//   il_next(h, n) -> n' | null     n's successor in h, null after the last
//   il_splice_back(dst, src)       move every node of src to dst's back, in
//                                  order; src becomes empty
//   il_linked(n) -> i1             n is on a list
module {
  func.func @il_init(%h: !llvm.ptr) {
    layout.store %h, %h, @ilist_node::@next : !llvm.ptr, !llvm.ptr
    layout.store %h, %h, @ilist_node::@prev : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @il_empty(%h: !llvm.ptr) -> i1 {
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %h, @ilist_node::@next : !llvm.ptr -> !llvm.ptr
    %zero = llvm.icmp "eq" %n, %z : !llvm.ptr
    %self = llvm.icmp "eq" %n, %h : !llvm.ptr
    %e = arith.ori %zero, %self : i1
    return %e : i1
  }

  // Circular form of a zero-filled head.
  func.func private @circular(%h: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %h, @ilist_node::@next : !llvm.ptr -> !llvm.ptr
    %zero = llvm.icmp "eq" %n, %z : !llvm.ptr
    scf.if %zero {
      func.call @il_init(%h) : (!llvm.ptr) -> ()
    }
    return
  }

  // Links n between the adjacent nodes p and x.
  func.func private @link_between(%n: !llvm.ptr, %p: !llvm.ptr, %x: !llvm.ptr) {
    layout.store %x, %n, @ilist_node::@next : !llvm.ptr, !llvm.ptr
    layout.store %p, %n, @ilist_node::@prev : !llvm.ptr, !llvm.ptr
    layout.store %n, %p, @ilist_node::@next : !llvm.ptr, !llvm.ptr
    layout.store %n, %x, @ilist_node::@prev : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @il_push(%h: !llvm.ptr, %n: !llvm.ptr) {
    func.call @circular(%h) : (!llvm.ptr) -> ()
    %x = layout.load %h, @ilist_node::@next : !llvm.ptr -> !llvm.ptr
    func.call @link_between(%n, %h, %x) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func @il_push_back(%h: !llvm.ptr, %n: !llvm.ptr) {
    func.call @circular(%h) : (!llvm.ptr) -> ()
    %p = layout.load %h, @ilist_node::@prev : !llvm.ptr -> !llvm.ptr
    func.call @link_between(%n, %p, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func @il_remove(%n: !llvm.ptr) {
    %p = layout.load %n, @ilist_node::@prev : !llvm.ptr -> !llvm.ptr
    %x = layout.load %n, @ilist_node::@next : !llvm.ptr -> !llvm.ptr
    layout.store %x, %p, @ilist_node::@next : !llvm.ptr, !llvm.ptr
    layout.store %p, %x, @ilist_node::@prev : !llvm.ptr, !llvm.ptr
    func.call @il_init(%n) : (!llvm.ptr) -> ()
    return
  }

  func.func @il_first(%h: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %e = func.call @il_empty(%h) : (!llvm.ptr) -> i1
    %n = layout.load %h, @ilist_node::@next : !llvm.ptr -> !llvm.ptr
    %r = arith.select %e, %z, %n : !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func @il_last(%h: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %e = func.call @il_empty(%h) : (!llvm.ptr) -> i1
    %n = layout.load %h, @ilist_node::@prev : !llvm.ptr -> !llvm.ptr
    %r = arith.select %e, %z, %n : !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func @il_next(%h: !llvm.ptr, %n: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %x = layout.load %n, @ilist_node::@next : !llvm.ptr -> !llvm.ptr
    %end = llvm.icmp "eq" %x, %h : !llvm.ptr
    %r = arith.select %end, %z, %x : !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func @il_pop(%h: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %n = func.call @il_first(%h) : (!llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %n, %z : !llvm.ptr
    scf.if %has {
      func.call @il_remove(%n) : (!llvm.ptr) -> ()
    }
    return %n : !llvm.ptr
  }

  func.func @il_splice_back(%dst: !llvm.ptr, %src: !llvm.ptr) {
    %e = func.call @il_empty(%src) : (!llvm.ptr) -> i1
    scf.if %e {
    } else {
      func.call @circular(%dst) : (!llvm.ptr) -> ()
      %first = layout.load %src, @ilist_node::@next : !llvm.ptr -> !llvm.ptr
      %last = layout.load %src, @ilist_node::@prev : !llvm.ptr -> !llvm.ptr
      %tail = layout.load %dst, @ilist_node::@prev : !llvm.ptr -> !llvm.ptr
      layout.store %first, %tail, @ilist_node::@next : !llvm.ptr, !llvm.ptr
      layout.store %tail, %first, @ilist_node::@prev : !llvm.ptr, !llvm.ptr
      layout.store %dst, %last, @ilist_node::@next : !llvm.ptr, !llvm.ptr
      layout.store %last, %dst, @ilist_node::@prev : !llvm.ptr, !llvm.ptr
      func.call @il_init(%src) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @il_linked(%n: !llvm.ptr) -> i1 {
    %z = llvm.mlir.zero : !llvm.ptr
    %x = layout.load %n, @ilist_node::@next : !llvm.ptr -> !llvm.ptr
    %zero = llvm.icmp "ne" %x, %z : !llvm.ptr
    %self = llvm.icmp "ne" %x, %n : !llvm.ptr
    %r = arith.andi %zero, %self : i1
    return %r : i1
  }
}
