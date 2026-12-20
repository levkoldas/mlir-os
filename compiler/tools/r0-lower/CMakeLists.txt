set(LLVM_LINK_COMPONENTS
  AllTargetsAsmParsers
  AllTargetsCodeGens
  AllTargetsDescs
  AllTargetsInfos
  AsmParser
  BitWriter
  CodeGen
  Core
  IPO
  Passes
  Support
  Target
  TargetParser
  TransformUtils)
get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)
add_llvm_executable(r0-lower r0-lower.cpp)
llvm_update_compile_flags(r0-lower)
target_link_libraries(r0-lower PRIVATE
  ${dialect_libs} ${conversion_libs} ${extension_libs}
  Ring0Compiler
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  MLIRRegisterAllExtensions
  MLIRTargetLLVMIRExport
  MLIRToLLVMIRTranslationRegistration
  MLIRTransformDialectTransforms)
mlir_check_all_link_libraries(r0-lower)
