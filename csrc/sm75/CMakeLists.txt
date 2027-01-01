# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# 1CatRT 2.1.0 — Pure C++20 / CUDA SM75 (Turing RTX 2080 Ti / RTX 8000 / T4) AOT Build.
# Orthogonal SM75 backend: depends ONLY on csrc/core/ + csrc/sm75/.
cmake_minimum_required(VERSION 3.20)

set(CMAKE_CUDA_ARCHITECTURES "75-real" CACHE STRING "Target CUDA architecture (SM75 Turing)" FORCE)

project(onecat_sm75 VERSION 2.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
   AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.0"
   AND (NOT DEFINED CMAKE_CUDA20_STANDARD_COMPILE_OPTION
        OR CMAKE_CUDA20_STANDARD_COMPILE_OPTION STREQUAL ""))
  set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "-std=c++20")
  set(CMAKE_CUDA20_EXTENSION_COMPILE_OPTION "-std=c++20")
endif()

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit 12.0 REQUIRED)

set(ONECAT_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../core")

# L0 Shared Runtime + Turing SM75 Backend Identity
set(ONECAT_RUNTIME_SRCS
  "${ONECAT_CORE_DIR}/runtime/error.cpp"
  "${ONECAT_CORE_DIR}/runtime/abi_layout.cpp"
  "${ONECAT_CORE_DIR}/runtime/device_session.cpp"
  "${ONECAT_CORE_DIR}/runtime/sm_partition.cpp"
  "${ONECAT_CORE_DIR}/runtime/vram_pool.cpp"
  "${ONECAT_CORE_DIR}/runtime/paged_vram.cpp"
  "${ONECAT_CORE_DIR}/runtime/pinned_ring.cpp"
  "${ONECAT_CORE_DIR}/runtime/graph_cache.cpp"
  "${ONECAT_CORE_DIR}/runtime/abort_coordinator.cpp"
  "${ONECAT_CORE_DIR}/runtime/cuda_trace.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/backend_info.cpp"
)

# L1 Shared Communicator sources (NVLink NV2 P2P LL + PCIe LL + NCCL dlopen)
file(GLOB ONECAT_COMM_SRCS CONFIGURE_DEPENDS
  "${ONECAT_CORE_DIR}/comm/*.cu"
  "${ONECAT_CORE_DIR}/comm/*.cpp"
)

# L2 Portable Core + Native Turing SM75 AOT kernel sources
file(GLOB_RECURSE ONECAT_CORE_KERNEL_SRCS CONFIGURE_DEPENDS
  "${ONECAT_CORE_DIR}/kernels/*.cu"
)
file(GLOB_RECURSE ONECAT_SM75_KERNEL_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cpp"
)

add_library(1cat_sm75 SHARED
  ${ONECAT_RUNTIME_SRCS}
  ${ONECAT_COMM_SRCS}
  ${ONECAT_CORE_KERNEL_SRCS}
  ${ONECAT_SM75_KERNEL_SRCS}
)

set_target_properties(1cat_sm75 PROPERTIES
  OUTPUT_NAME "1cat_sm75"
  CUDA_ARCHITECTURES "75-real"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)

target_include_directories(1cat_sm75
  PUBLIC
    "${ONECAT_CORE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${ONECAT_CORE_DIR}"
)

# Strict numerical accuracy: NEVER enable --use_fast_math globally.
target_compile_options(1cat_sm75 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -fPIC -Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
)

target_link_libraries(1cat_sm75 PRIVATE
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  rt
  pthread
  dl
)

# ---- CTest Suite (SM75 Native + Shared ABI/Comm/Kernel Parity) ----
enable_testing()

function(onecat_sm75_add_test target_name src_path)
  if(EXISTS "${src_path}")
    add_executable(${target_name} "${src_path}")
    target_include_directories(${target_name} PRIVATE
      "${ONECAT_CORE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${ONECAT_CORE_DIR}"
    )
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
    )
    set_target_properties(${target_name} PROPERTIES
      CUDA_ARCHITECTURES "75-real"
      BUILD_RPATH "\$ORIGIN"
    )
    target_link_libraries(${target_name} PRIVATE
      1cat_sm75
      CUDA::cudart
      pthread
      m
    )
    add_test(NAME ${target_name} COMMAND ${target_name})
  endif()
endfunction()

# one source for SM70 and SM75
onecat_sm75_add_test(test_moe_nvfp4_workspace_path
  "${ONECAT_CORE_DIR}/tests/test_moe_nvfp4_workspace_path.cu")
if(TARGET test_moe_nvfp4_workspace_path)
  # the names of the recorded kernels come from the driver
  target_link_libraries(test_moe_nvfp4_workspace_path PRIVATE CUDA::cuda_driver)
endif()

onecat_sm75_add_test(test_mla_index_pool4 "${ONECAT_CORE_DIR}/tests/test_mla_index_pool4.cu")
onecat_sm75_add_test(test_mla_latent_int8 "${ONECAT_CORE_DIR}/tests/test_mla_latent_int8.cu")
onecat_sm75_add_test(test_mla_attn_scalar_fp16 "${ONECAT_CORE_DIR}/tests/test_mla_attn_scalar_fp16.cu")
# The latent test knows which kernel the library of its architecture holds.
target_compile_definitions(test_mla_latent_int8 PRIVATE ONECAT_TARGET_SM75)

# Benchmark (not a CTest): latent MLA attention over the INT8 cache, scalar against tensor-core
# kernel.
add_executable(bench_mla_latent_tc "${ONECAT_CORE_DIR}/tests/bench_mla_latent_tc.cu")
target_include_directories(bench_mla_latent_tc PRIVATE
  "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
target_compile_options(bench_mla_latent_tc PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
target_compile_definitions(bench_mla_latent_tc PRIVATE ONECAT_TARGET_SM75)
set_target_properties(bench_mla_latent_tc PROPERTIES
  CUDA_ARCHITECTURES "75-real" BUILD_RPATH "\$ORIGIN")
target_link_libraries(bench_mla_latent_tc PRIVATE 1cat_sm75 CUDA::cudart pthread)

onecat_sm75_add_test(test_abi_layout "${ONECAT_CORE_DIR}/tests/test_abi_layout.cu")
onecat_sm75_add_test(test_qsa_topk_order "${ONECAT_CORE_DIR}/tests/test_qsa_topk_order.cu")
onecat_sm75_add_test(test_qsa_index_rope "${ONECAT_CORE_DIR}/tests/test_qsa_index_rope.cu")
onecat_sm75_add_test(test_kda_recurrent "${ONECAT_CORE_DIR}/tests/test_kda_recurrent.cu")
onecat_sm75_add_test(test_kda_spec "${ONECAT_CORE_DIR}/tests/test_kda_spec.cu")
onecat_sm75_add_test(test_kda_chunk "${ONECAT_CORE_DIR}/tests/test_kda_chunk.cu")
onecat_sm75_add_test(test_comm_abort_rendezvous "${ONECAT_CORE_DIR}/tests/test_comm_abort_rendezvous.cu")
onecat_sm75_add_test(test_gemm_head_batched_skinny "${ONECAT_CORE_DIR}/tests/test_gemm_head_batched_skinny.cu")
onecat_sm75_add_test(test_pooled_key_head_batched "${ONECAT_CORE_DIR}/tests/test_pooled_key_head_batched.cu")
onecat_sm75_add_test(test_gemm_load_code "${ONECAT_CORE_DIR}/tests/test_gemm_load_code.cu")
onecat_sm75_add_test(test_mla_topk_causal "${ONECAT_CORE_DIR}/tests/test_mla_topk_causal.cu")
target_compile_definitions(test_mla_topk_causal PRIVATE ONECAT_TEST_TOPK_CAUSAL_RATIO4)
onecat_sm75_add_test(test_hc_down_silu "${ONECAT_CORE_DIR}/tests/test_hc_down_silu.cu")
onecat_sm75_add_test(test_qsa_union_plan "${ONECAT_CORE_DIR}/tests/test_qsa_union_plan.cu")
target_compile_definitions(test_qsa_union_plan PRIVATE ONECAT_QSA_PLAN_G8)
onecat_sm75_add_test(test_fp8_mx32 "${ONECAT_CORE_DIR}/tests/test_fp8_mx32.cu")
onecat_sm75_add_test(test_fp16_row_invariant
  "${ONECAT_CORE_DIR}/tests/test_fp16_row_invariant.cu")

file(GLOB ONECAT_SM75_TEST_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.cpp"
)
foreach(_tsrc ${ONECAT_SM75_TEST_SRCS})
  get_filename_component(_tname "${_tsrc}" NAME_WE)
  onecat_sm75_add_test(${_tname} "${_tsrc}")
endforeach()
onecat_sm75_add_test(test_vision_attn_tc "${ONECAT_CORE_DIR}/tests/test_vision_attn_tc.cu")
