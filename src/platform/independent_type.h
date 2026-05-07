#ifndef INDEPENDENT_TYPE_H
#define INDEPENDENT_TYPE_H

#if !defined(DISABLE_ONNXRUNTIME)
#include <onnxruntime_cxx_api.h>
#endif /* DISABLE_ONNXRUNTIME */

#include <tvm/runtime/module.h>

typedef enum IndependentType_ {
  IDP_TYPE_BOOL,
  IDP_TYPE_UINT8,
  IDP_TYPE_INT8,
  IDP_TYPE_UINT16,
  IDP_TYPE_INT16,
  IDP_TYPE_BFLOAT16,
  IDP_TYPE_FLOAT16,
  IDP_TYPE_UINT32,
  IDP_TYPE_INT32,
  IDP_TYPE_FLOAT,
  IDP_TYPE_UINT64,
  IDP_TYPE_INT64,
  IDP_TYPE_DOUBLE,
  IDP_TYPE_INVALID,
} IndependentType;

inline DLDataTypeCode independentTypeToTVMTypeCode(IndependentType idt) {
  switch (idt) {
    case IDP_TYPE_INT8:
    case IDP_TYPE_INT16:
    case IDP_TYPE_INT32:
    case IDP_TYPE_INT64:
      return DLDataTypeCode::kDLInt;
    case IDP_TYPE_UINT8:
    case IDP_TYPE_UINT16:
    case IDP_TYPE_UINT32:
    case IDP_TYPE_UINT64:
      return DLDataTypeCode::kDLUInt;
    case IDP_TYPE_FLOAT16:
    case IDP_TYPE_FLOAT:
    case IDP_TYPE_DOUBLE:
      return DLDataTypeCode::kDLFloat;
    case IDP_TYPE_BFLOAT16:
    case IDP_TYPE_BOOL:
    default:
      std::runtime_error("Unknown independent type");
      break;
  }
}

inline int32_t independentTypeBitCount(IndependentType idt) {
  switch (idt) {
    case IDP_TYPE_BOOL:
      return 1;
    case IDP_TYPE_UINT8:
    case IDP_TYPE_INT8:
      return 8;
    case IDP_TYPE_UINT16:
    case IDP_TYPE_INT16:
    case IDP_TYPE_BFLOAT16:
    case IDP_TYPE_FLOAT16:
      return 16;
    case IDP_TYPE_UINT32:
    case IDP_TYPE_INT32:
    case IDP_TYPE_FLOAT:
      return 32;
    case IDP_TYPE_UINT64:
    case IDP_TYPE_INT64:
    case IDP_TYPE_DOUBLE:
      return 64;
    default:
      std::runtime_error("Unknown independent type");
      break;
  }
}

inline IndependentType convertTVMTypeToIndependentType(tvm::runtime::DataType dtype) {
  switch (dtype.code()) {
    case kDLInt:
      switch (dtype.bits()) {
        case 8:
          return IDP_TYPE_INT8;
        case 16:
          return IDP_TYPE_INT16;
        case 32:
          return IDP_TYPE_INT32;
        case 64:
          return IDP_TYPE_INT64;
        default:
          throw std::runtime_error("type " + std::to_string(dtype.code()) +
                                   " not yet supported by " + __func__);
          break;
      }
      break;
    case kDLUInt:
      switch (dtype.bits()) {
        case 8:
          return IDP_TYPE_UINT8;
        case 16:
          return IDP_TYPE_UINT16;
        case 32:
          return IDP_TYPE_UINT32;
        case 64:
          return IDP_TYPE_UINT64;
        default:
          throw std::runtime_error("type " + std::to_string(dtype.code()) +
                                   " not yet supported by " + __func__);
          break;
      }
      break;
    case kDLFloat:
      switch (dtype.bits()) {
        case 32:
          return IDP_TYPE_FLOAT;
        case 64:
          return IDP_TYPE_DOUBLE;
        default:
          throw std::runtime_error("type " + std::to_string(dtype.code()) +
                                   " not yet supported by " + __func__);
          break;
      }
      break;
    default:
      throw std::runtime_error("type " + std::to_string(dtype.code()) + " not yet supported by " +
                               __func__);
      break;
  }
  return IDP_TYPE_INVALID;
}

inline IndependentType convertTVMTypeToIndependentType(tvm::String dtype) {
  if (dtype == "int8") {
    return IDP_TYPE_INT8;
  }else if (dtype == "uint8"){
    return IDP_TYPE_UINT8;
  }else if (dtype == "int64") {
    return IDP_TYPE_INT64;
  } else if (dtype == "float32") {
    return IDP_TYPE_FLOAT;
  } else {
    throw std::runtime_error("type " + dtype + " not yet supported by " + __func__);
  }
}

#if !defined(DISABLE_ONNXRUNTIME)
inline IndependentType convertONNXTypeToIndependentType(ONNXTensorElementDataType element_type) {
  switch (element_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
      return IDP_TYPE_BOOL;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      return IDP_TYPE_UINT8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      return IDP_TYPE_INT8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      return IDP_TYPE_UINT16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
      return IDP_TYPE_INT16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
      return IDP_TYPE_BFLOAT16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
      return IDP_TYPE_FLOAT16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
      return IDP_TYPE_UINT32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
      return IDP_TYPE_INT32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      return IDP_TYPE_FLOAT;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
      return IDP_TYPE_UINT64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
      return IDP_TYPE_INT64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
      return IDP_TYPE_DOUBLE;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING:
      throw std::runtime_error("string not yet supported");
    default:
      throw std::runtime_error("unknown onnx type to size not yet supported");
  }
}
#endif /* DISABLE_ONNXRUNTIME */

#endif /* INDEPENDENT_TYPE_H */
