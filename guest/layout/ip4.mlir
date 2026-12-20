// IPv4 output constants (guest/net/ip4.mlir).
module {
  // Hashed per-destination Identification counters (ip_ident; also the
  // IPv6 Fragment header ids), a power of two.
  layout.const @IP_IDENTS = 2048
  // Fragment reassembly shards (ipfrag_input): IPFRAG_SHARDS locks,
  // IPFRAG_WAYS datagrams in progress per shard.
  layout.const @IPFRAG_SHARDS = 8
  layout.const @IPFRAG_WAYS = 2
}
