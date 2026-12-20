// TLS server credentials for loopback tests (QUIC / HTTP/3 servers that
// must not depend on the object store): a self-signed Ed25519 certificate
// for CN=ring0.test, subjectAltName DNS:ring0.test, IP:10.0.2.15 (valid
// 2026-11-24 .. 2126-10-31), generated once with
//   openssl req -x509 -newkey ed25519 -nodes -days 36500 -subj /CN=ring0.test
//     -addext subjectAltName=DNS:ring0.test,IP:10.0.2.15
//     -keyout key.pem -out cert.pem
// (the RFC 8032 private key seed is the last 32 bytes of the PKCS #8 key).
//   t_tls_cert(der_out_ptrptr) -> DER length (320); *der_out_ptrptr = the
//       certificate
//   t_tls_seed() -> the 32-byte seed (tls_config_set_cert key type 1)
//   t_tls_server_cfg() -> a server configuration with that certificate |
//       null (out of memory)
module {
  llvm.func @tls_config_new(i64) -> !llvm.ptr
  llvm.func @tls_config_free(!llvm.ptr)
  llvm.func @tls_config_set_cert(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
llvm.mlir.global internal constant @t_cert_der("\30\82\01\3C\30\81\EF\A0\03\02\01\02\02\14\0D\AF\9D\B1\1E\91\6D\34\3D\CD\36\16\B1\92\C8\3C\42\51\67\EC\30\05\06\03\2B\65\70\30\15\31\13\30\11\06\03\55\04\03\0C\0A\72\69\6E\67\30\2E\74\65\73\74\30\20\17\0D\32\36\31\31\32\34\30\37\31\36\30\33\5A\18\0F\32\31\32\36\31\30\33\31\30\37\31\36\30\33\5A\30\15\31\13\30\11\06\03\55\04\03\0C\0A\72\69\6E\67\30\2E\74\65\73\74\30\2A\30\05\06\03\2B\65\70\03\21\00\48\60\04\08\F2\51\C0\32\95\B2\F1\F3\1B\95\9A\9F\71\84\F6\AB\01\0C\6B\65\16\28\E0\BE\42\25\1B\24\A3\4F\30\4D\30\1D\06\03\55\1D\0E\04\16\04\14\16\AA\88\29\BB\1A\AA\8F\7E\2B\54\82\64\02\3F\5E\3A\1D\BC\FE\30\0F\06\03\55\1D\13\01\01\FF\04\05\30\03\01\01\FF\30\1B\06\03\55\1D\11\04\14\30\12\82\0A\72\69\6E\67\30\2E\74\65\73\74\87\04\0A\00\02\0F\30\05\06\03\2B\65\70\03\41\00\CB\BB\CB\03\37\19\5F\B6\95\18\90\3F\46\71\77\9A\DE\35\86\C2\93\F5\48\CC\D1\32\6A\8F\01\05\A5\68\A7\48\0B\26\9C\82\FC\B0\0A\FC\E0\E7\C7\94\73\E6\2D\30\8B\AF\E5\BC\E5\BF\34\B2\3D\FB\CF\A3\B8\00")
  llvm.mlir.global internal constant @t_cert_seed("\24\FE\12\B2\63\BB\9B\CF\08\F6\AF\83\8E\56\7B\0E\54\2F\57\25\77\F7\A7\4F\1B\8D\70\C4\77\69\69\03")

  func.func @t_tls_cert(%out: !llvm.ptr) -> i64 {
    %len = arith.constant 320 : i64
    %der = llvm.mlir.addressof @t_cert_der : !llvm.ptr
    llvm.store %der, %out : !llvm.ptr, !llvm.ptr
    return %len : i64
  }

  func.func @t_tls_seed() -> !llvm.ptr {
    %seed = llvm.mlir.addressof @t_cert_seed : !llvm.ptr
    return %seed : !llvm.ptr
  }

  func.func @t_tls_server_cfg() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cfg = llvm.call @tls_config_new(%c1) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %cfg, %z : !llvm.ptr
    %r = scf.if %none -> (!llvm.ptr) {
      scf.yield %z : !llvm.ptr
    } else {
      %chsz = layout.size @tls_cert
      %chain = llvm.alloca %chsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %derp = layout.addr %chain, @tls_cert::@der : !llvm.ptr
      %len = func.call @t_tls_cert(%derp) : (!llvm.ptr) -> i64
      layout.store %len, %chain, @tls_cert::@len : i64, !llvm.ptr
      %seed = func.call @t_tls_seed() : () -> !llvm.ptr
      %rc = llvm.call @tls_config_set_cert(%cfg, %chain, %c1, %c1, %seed) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %bad = arith.cmpi ne, %rc, %c0 : i64
      %out = scf.if %bad -> (!llvm.ptr) {
        llvm.call @tls_config_free(%cfg) : (!llvm.ptr) -> ()
        scf.yield %z : !llvm.ptr
      } else {
        scf.yield %cfg : !llvm.ptr
      }
      scf.yield %out : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
}
