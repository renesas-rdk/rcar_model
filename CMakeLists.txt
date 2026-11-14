cmake_minimum_required(VERSION 3.19)
project(rcar_model)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  # Relax the workspace toolchain's -Werror: vendored V4H headers contain
  # legacy idioms (unused params, missing return paths) we can't modify.
  # The compiler still prints the warnings, but they don't fail the build.
  add_compile_options(-Wall -Wextra -Wno-error)
endif()

find_package(ament_cmake REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc dnn)
find_package(spdlog REQUIRED)
find_package(fmt REQUIRED)

# Resolve V4H-specific external libraries
if(NOT DEFINED VENV_PYTHON_PACKAGES)
  if(DEFINED ENV{VENV_PYTHON_PACKAGES})
    set(VENV_PYTHON_PACKAGES "$ENV{VENV_PYTHON_PACKAGES}")
  endif()
endif()

if(VENV_PYTHON_PACKAGES AND EXISTS "${VENV_PYTHON_PACKAGES}/tvm/include/tvm/runtime/module.h")
  set(TVM_INCLUDE_DIRS
    "${VENV_PYTHON_PACKAGES}/tvm/include"
    "${VENV_PYTHON_PACKAGES}/tvm/3rdparty/dlpack/include"
    "${VENV_PYTHON_PACKAGES}/tvm/3rdparty/dmlc-core/include")
  find_library(TVM_RUNTIME_LIB tvm_runtime
               HINTS "${VENV_PYTHON_PACKAGES}/tvm")
  if(NOT TVM_RUNTIME_LIB)
    message(WARNING
      "VENV_PYTHON_PACKAGES set but libtvm_runtime not found under "
      "${VENV_PYTHON_PACKAGES}/tvm - vendored sources may fail to link.")
  endif()
else()
  message(WARNING
    "VENV_PYTHON_PACKAGES is not set or TVM headers not present. The vendored "
    "V4H sources require <tvm/runtime/module.h>. Set VENV_PYTHON_PACKAGES "
    "before configuring rcar_model on a V4H build host.")
endif()

# ONNX Runtime libraries and headers
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h REQUIRED)
find_library(ONNXRUNTIME_LIB onnxruntime REQUIRED)

# rcar_model's own sources
set(RCAR_MODEL_OWNED_SOURCES
  src/base_model.cpp
  src/frame_source.cpp
  src/graph_runner.cpp
  src/logging.cpp
  src/prepostproc.cpp
  src/tvm_model.cpp
  src/utils.cpp
)

# Vendored legacy V4H platform sources.
# Built with -w so they stay byte-identical to upstream without warning fixes.
set(RCAR_PLATFORM_SOURCES
  src/platform/rcar_module.cc
  src/platform/onnx_block.cc
  src/platform/collections.cc
  src/platform/execution.cc
  src/platform/common.cc
)

add_library(${PROJECT_NAME} SHARED
  ${RCAR_MODEL_OWNED_SOURCES}
  ${RCAR_PLATFORM_SOURCES}
)

# Public-facing include/ directory.
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

# Private includes for our src/ helpers and vendored platform code.
# Vendored .cc files include headers as "file.h", so expose src/platform/.
# Our own sources include them as "platform/file.h" via src/.
#
# Mark src/platform as SYSTEM to suppress warnings when compiling vendored
# platform sources.
target_include_directories(${PROJECT_NAME} SYSTEM PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/src/platform)

if(TVM_INCLUDE_DIRS)
  target_include_directories(${PROJECT_NAME} SYSTEM PRIVATE ${TVM_INCLUDE_DIRS})
endif()
target_include_directories(${PROJECT_NAME} SYSTEM PRIVATE
  ${ONNXRUNTIME_INCLUDE_DIR})

# Compile-defines that the vendored code expects.
#
# EXTERNAL_INIT is left unset on purpose. With
# EXTERNAL_INIT off, TVM does its own IMPFW init during module load and
# collections.cc falls back to TVM-owned input buffers.
#
# LIVE_CAMERA: tells the vendored input validator and dispatcher to skip
# file/folder I/O. Our start_graph() drives frames through FrameSource via
# the strong preprocess_input hook in src/prepostproc.cpp instead.
target_compile_definitions(${PROJECT_NAME} PRIVATE
  RCAR_V4H
  DRV_ARCH_RCAR_V4H2
  PRINT_INFERENCE=1
  LIVE_CAMERA)

# Suppress warnings on vendored platform code so we keep upstream files unmodified.
set_source_files_properties(${RCAR_PLATFORM_SOURCES} PROPERTIES
  COMPILE_OPTIONS "-w")

# Owned sources including platform headers inherit their warnings (e.g.
# -Wunused-parameter, -Wreturn-type). A SYSTEM include path doesn't help,
# because "platform/*.h" resolves via the current-directory search before
# -isystem. Disable only these warning categories on the affected files.
# Other warnings stay on.
set_source_files_properties(
  src/graph_runner.cpp
  src/prepostproc.cpp
  PROPERTIES COMPILE_OPTIONS "-Wno-unused-parameter;-Wno-return-type")

# Link libraries.
target_link_libraries(${PROJECT_NAME}
  ${OpenCV_LIBRARIES}
  spdlog::spdlog
  fmt::fmt
  pthread)

if(TVM_RUNTIME_LIB)
  target_link_libraries(${PROJECT_NAME} ${TVM_RUNTIME_LIB})
endif()
target_link_libraries(${PROJECT_NAME} ${ONNXRUNTIME_LIB})

# Driver symbols (R_OSAL_*, R_IMPFW_*, etc.) must resolve at runtime via
# libtvm_runtime.so, not statically linked here. The sysroot's .a archives
# would duplicate symbols that TVM defines internally, which causes state
# mismatches and OSAL_RETURN_CONF failures on init.
target_link_options(${PROJECT_NAME} PRIVATE -Wl,--unresolved-symbols=ignore-in-shared-libs)

# Install
install(TARGETS ${PROJECT_NAME}
        EXPORT export_${PROJECT_NAME}
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib
        RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/)

ament_export_include_directories(include)
ament_export_libraries(${PROJECT_NAME})
ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(spdlog fmt OpenCV)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
