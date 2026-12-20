// virtio-9p records (virtio/p9.mlir): the device configuration and 9P2000.L
// messages.  9P fields are little-endian and unaligned, so every message
// field is a byte array (read with le*_ld, written with alignment-1
// stores); offsets match the wire format.
module {
  // msize offered in Tversion (Linux's virtio 9p default, 512 KiB); the
  // session uses the Rversion answer, at most this.  The chain carries
  // Rread data in the caller's buffer as one element, so the descriptor
  // count does not bound it.
  layout.const @P9_MSIZE = 524288
  // T and R buffer bytes of every message but Tread's data: the longest
  // is Twalk (17 + 16 names of 2 + 255 bytes = 4129).
  layout.const @P9_CTL_MSG = 8192
  // Device configuration (VIRTIO_9P_MOUNT_TAG): tag_len bytes of tag.
  layout.struct @virtio_9p_config expect_size 34 {
    layout.field @tag_len : i16
    layout.field @tag : i8 count 32     // first 32 bytes used
  }

  // Message header: size[4] type[1] tag[2].
  layout.struct @p9_hdr expect_size 7 {
    layout.field @size : i8 count 4
    layout.field @type : i8
    layout.field @tag : i8 count 2
  }

  // Tversion / Rversion: msize[4] version[s] (string bytes follow).
  layout.struct @p9_version expect_size 13 {
    layout.field @hdr : @p9_hdr
    layout.field @msize : i8 count 4
    layout.field @version_len : i8 count 2
  }

  // Rlerror: ecode[4].
  layout.struct @p9_rlerror expect_size 11 {
    layout.field @hdr : @p9_hdr
    layout.field @ecode : i8 count 4
  }

  // Tattach: fid[4] afid[4], then uname[s] aname[s] n_uname[4].
  layout.struct @p9_tattach expect_size 15 {
    layout.field @hdr : @p9_hdr
    layout.field @fid : i8 count 4
    layout.field @afid : i8 count 4
  }

  // Twalk: fid[4] newfid[4] nwname[2], then nwname names[s].
  layout.struct @p9_twalk expect_size 17 {
    layout.field @hdr : @p9_hdr
    layout.field @fid : i8 count 4
    layout.field @newfid : i8 count 4
    layout.field @nwname : i8 count 2
  }

  // Rwalk: nwqid[2] then nwqid qids.
  layout.struct @p9_rwalk expect_size 9 {
    layout.field @hdr : @p9_hdr
    layout.field @nwqid : i8 count 2
  }

  // Messages starting with fid[4]; Tclunk is exactly this.
  layout.struct @p9_fid_msg expect_size 11 {
    layout.field @hdr : @p9_hdr
    layout.field @fid : i8 count 4
  }

  // Tlopen: fid[4] flags[4].
  layout.struct @p9_tlopen expect_size 15 {
    layout.field @hdr : @p9_hdr
    layout.field @fid : i8 count 4
    layout.field @flags : i8 count 4
  }

  // Rlopen: qid[13] iounit[4].
  layout.struct @p9_rlopen expect_size 24 {
    layout.field @hdr : @p9_hdr
    layout.field @qid : i8 count 13
    layout.field @iounit : i8 count 4
  }

  // Tgetattr: fid[4] request_mask[8].
  layout.struct @p9_tgetattr expect_size 19 {
    layout.field @hdr : @p9_hdr
    layout.field @fid : i8 count 4
    layout.field @request_mask : i8 count 8
  }

  // Rgetattr through size[8] (more fields follow on the wire).
  layout.struct @p9_rgetattr expect_size 64 {
    layout.field @hdr : @p9_hdr
    layout.field @valid : i8 count 8
    layout.field @qid : i8 count 13
    layout.field @mode : i8 count 4
    layout.field @uid : i8 count 4
    layout.field @gid : i8 count 4
    layout.field @nlink : i8 count 8
    layout.field @rdev : i8 count 8
    layout.field @size : i8 count 8
  }

  // Tread: fid[4] offset[8] count[4].
  layout.struct @p9_tread expect_size 23 {
    layout.field @hdr : @p9_hdr
    layout.field @fid : i8 count 4
    layout.field @offset : i8 count 8
    layout.field @count : i8 count 4
  }

  // Rread: count[4] then data.
  layout.struct @p9_rread expect_size 11 {
    layout.field @hdr : @p9_hdr
    layout.field @count : i8 count 4
  }
}
