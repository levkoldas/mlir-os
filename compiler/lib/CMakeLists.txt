add_mlir_library(Ring0Compiler
  Analysis/AliasAnalysis.cpp
  Dialect/Dialects.cpp
  Conversion/Contract.cpp
  Conversion/ExpandWork.cpp
  Conversion/KeepAsmUses.cpp
  Conversion/KernelAbi.cpp
  Conversion/LowerLibrary.cpp
  Conversion/LowerLayout.cpp
  Conversion/LowerMath.cpp
  Conversion/LowerNative.cpp
  Conversion/LowerSpan.cpp
  Conversion/LowerSync.cpp
  Conversion/LowerWork.cpp
  Conversion/Pipeline.cpp
  Conversion/Sparsify.cpp
  Conversion/SplitContinuations.cpp
  Transforms/EqSat.cpp
  Transforms/StackLifetimes.cpp
  Transforms/YieldChecks.cpp
  Transforms/LoopHints.cpp
  Transforms/Specialize.cpp
  Transforms/DistinctSuccessors.cpp
  Transforms/TransformOps.cpp

  DEPENDS
  MLIRNativeOpsIncGen MLIRNativeOpsEnumsIncGen
  MLIRWorkOpsIncGen MLIRWorkOpsEnumsIncGen
  MLIRIOOpsIncGen MLIRIOOpsEnumsIncGen
  MLIRDataOpsIncGen MLIRDataOpsEnumsIncGen
  MLIRAlgoOpsIncGen MLIRAlgoOpsEnumsIncGen
  MLIRRenderOpsIncGen MLIRRenderOpsEnumsIncGen
  MLIRApproxOpsIncGen
  MLIRSyncOpsIncGen MLIRSyncOpsEnumsIncGen
  Ring0InterfacesIncGen
  MLIRLayoutOpsIncGen
  Ring0PassesIncGen
  Ring0TransformOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRAnalysis
  MLIRPass
  MLIRParser
  MLIRLLVMDialect
  MLIRFuncDialect
  MLIRArithDialect
  MLIRMathDialect
  MLIRMathTransforms
  MLIRSCFDialect
  MLIRFuncTransforms
  MLIRControlFlowDialect
  MLIRLLVMCommonConversion
  MLIRTransforms
  MLIRSideEffectInterfaces
  MLIRControlFlowInterfaces
  MLIRInferTypeOpInterface
  MLIRLoopLikeInterface
  MLIRFunctionInterfaces
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRBufferizationDialect
  MLIRSparseTensorDialect
  MLIRSparseTensorTransforms
  MLIRLinalgTransforms
  MLIRPDLDialect
  MLIRSCFUtils
  MLIRTransformDialect
  MLIRTransformPDLExtension
  MLIRValueBoundsOpInterface
)
