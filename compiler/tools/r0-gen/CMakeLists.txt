set(LLVM_LINK_COMPONENTS Object Support)
get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)
add_llvm_executable(r0-gen r0-gen.cpp Abi.cpp Fft.cpp Spirv.cpp Ucd.cpp)
llvm_update_compile_flags(r0-gen)
target_link_libraries(r0-gen PRIVATE
  ${dialect_libs} ${extension_libs}
  Ring0Compiler
  MLIRIR
  MLIRParser
  MLIRSupport
  MLIRLLVMDialect
  MLIRRegisterAllDialects
  MLIRSPIRVDeserialization
  MLIRSPIRVSerialization)
mlir_check_all_link_libraries(r0-gen)
