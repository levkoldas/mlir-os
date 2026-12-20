get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)
add_llvm_executable(r0-opt r0-opt.cpp)
llvm_update_compile_flags(r0-opt)
target_link_libraries(r0-opt PRIVATE
  ${dialect_libs} ${conversion_libs} ${extension_libs}
  Ring0Compiler
  MLIROptLib
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  MLIRRegisterAllExtensions)
mlir_check_all_link_libraries(r0-opt)
