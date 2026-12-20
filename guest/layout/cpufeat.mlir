// CPU feature bits of core/cpufeat.mlir (cpu_features()).  A bit is set
// only when the instruction set is usable: the CPUID flag is present and,
// for the VEX-encoded sets, XCR0 enables the YMM state (core/xstate.mlir).
module {
  layout.const @CPUF_SSE42 = 1          // CPUID.1:ECX[20]   CRC32
  layout.const @CPUF_PCLMUL = 2         // CPUID.1:ECX[1]    PCLMULQDQ
  layout.const @CPUF_AESNI = 4          // CPUID.1:ECX[25]   AESENC
  layout.const @CPUF_AVX = 8            // CPUID.1:ECX[28] + OSXSAVE + XCR0 SSE|YMM
  layout.const @CPUF_AVX2 = 16          // CPUID.7.0:EBX[5]  (with AVX)
  layout.const @CPUF_BMI2 = 32          // CPUID.7.0:EBX[8]  MULX
  layout.const @CPUF_ADX = 64           // CPUID.7.0:EBX[19] ADCX/ADOX
  layout.const @CPUF_SHA = 128          // CPUID.7.0:EBX[29] SHA256RNDS2
  layout.const @CPUF_ERMS = 256         // CPUID.7.0:EBX[9]  enhanced REP MOVSB/STOSB
  layout.const @CPUF_FSRM = 512         // CPUID.7.0:EDX[4]  fast short REP MOVSB
  layout.const @CPUF_VAES = 1024        // CPUID.7.0:ECX[9]  (with AVX)
  layout.const @CPUF_VPCLMUL = 2048     // CPUID.7.0:ECX[10] (with AVX)
  layout.const @CPUF_RDSEED = 4096      // CPUID.7.0:EBX[18]
  layout.const @CPUF_SSE41 = 8192       // CPUID.1:ECX[19]
}
