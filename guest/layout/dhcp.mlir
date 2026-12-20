// DHCPv4 client records (guest/net/dhcp.mlir).  IPv4 addresses are host
// order in an i64; 0 means the option was absent.
module {
  // A lease (dhcp_parse output, the published @lease, dhcp_lease copy).
  layout.struct @dhcp_lease expect_size 96 {
    layout.field @addr : i64            // yiaddr
    layout.field @server : i64          // option 54
    layout.field @router : i64          // option 3
    layout.field @netmask : i64         // option 1
    layout.field @dns : i64 count 3     // option 6
    layout.field @lease : i64           // option 51, seconds
    layout.field @t1 : i64              // option 58, seconds
    layout.field @t2 : i64              // option 59, seconds
    layout.field @type : i64            // option 53
    layout.field @ntp : i64             // option 42, first server
  }
}
