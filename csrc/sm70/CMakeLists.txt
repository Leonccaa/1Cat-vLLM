# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# 1CatRT 2.1.0 — Pure C++20 / CUDA 12.8 SM70 Build (Zero Torch, Zero Python).
cmake_minimum_required(VERSION 3.20)

# Lock Volta SM70 AOT target before project() initializes CUDA language flags.
set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING "Target CUDA architectures (SM70 Volta)" FORCE)

project(onecat_sm70 VERSION 2.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CMake < 3.25.2 does not populate CUDA20 dialect flags for NVCC >= 12.0.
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

# L0 Shared Runtime + Volta SM70 Backend Identity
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

# L1 Shared Communicator sources
file(GLOB ONECAT_COMM_SRCS CONFIGURE_DEPENDS
  "${ONECAT_CORE_DIR}/comm/*.cu"
  "${ONECAT_CORE_DIR}/comm/*.cpp"
)

# L2 Portable Core + Volta SM70 AOT kernel sources
file(GLOB_RECURSE ONECAT_CORE_KERNEL_SRCS CONFIGURE_DEPENDS
  "${ONECAT_CORE_DIR}/kernels/*.cu"
)
file(GLOB_RECURSE ONECAT_SM70_KERNEL_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu"
)

add_library(1cat_sm70 SHARED
  ${ONECAT_RUNTIME_SRCS}
  ${ONECAT_COMM_SRCS}
  ${ONECAT_CORE_KERNEL_SRCS}
  ${ONECAT_SM70_KERNEL_SRCS}
)

set_target_properties(1cat_sm70 PROPERTIES
  OUTPUT_NAME "1cat_sm70"
  CUDA_ARCHITECTURES "70"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)

target_include_directories(1cat_sm70
  PUBLIC
    "${ONECAT_CORE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${ONECAT_CORE_DIR}"
)

# Strict numerical accuracy: NEVER enable --use_fast_math globally.
target_compile_options(1cat_sm70 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -fPIC -Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
)

# HARD INVARIANT: Link ONLY CUDA runtime, cuBLAS, cuBLASLt, rt, pthread, dl.
# Zero libtorch, zero ATen, zero c10, zero libpython, zero compile-time libnccl.
target_link_libraries(1cat_sm70 PRIVATE
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  rt
  pthread
  dl
)

# ---- CTest Unit, Precision & Roofline Suite ----
enable_testing()

function(onecat_add_test_if_exists target_name base_relpath)
  set(_src "")
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cpp")
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cpp")
  elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cu")
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cu")
  elseif(EXISTS "${ONECAT_CORE_DIR}/${base_relpath}.cpp")
    set(_src "${ONECAT_CORE_DIR}/${base_relpath}.cpp")
  elseif(EXISTS "${ONECAT_CORE_DIR}/${base_relpath}.cu")
    set(_src "${ONECAT_CORE_DIR}/${base_relpath}.cu")
  endif()
  if(_src)
    add_executable(${target_name} "${_src}")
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
      CUDA_ARCHITECTURES "70"
      BUILD_RPATH "\$ORIGIN"
    )
    target_link_libraries(${target_name} PRIVATE
      1cat_sm70
      CUDA::cudart
      pthread
      m
    )
    add_test(NAME ${target_name} COMMAND ${target_name})
  endif()
endfunction()

onecat_add_test_if_exists(test_abi_layout "tests/test_abi_layout")
onecat_add_test_if_exists(test_k8v4 "tests/test_k8v4")
onecat_add_test_if_exists(test_comm_abort_rendezvous "tests/test_comm_abort_rendezvous")
onecat_add_test_if_exists(test_runtime_comm "tests/test_runtime_comm")
onecat_add_test_if_exists(test_allreduce_load_reduce "tests/test_allreduce_load_reduce")
if(TEST test_allreduce_load_reduce)
  set_tests_properties(test_allreduce_load_reduce PROPERTIES SKIP_RETURN_CODE 77)
endif()
# Host-mapped group: with direct peer access the aligned calls take the LL kernels instead.
onecat_add_test_if_exists(test_allreduce_own_share "tests/test_allreduce_own_share")
if(TEST test_allreduce_own_share)
  set_tests_properties(test_allreduce_own_share PROPERTIES
    ENVIRONMENT "ONECAT_DISABLE_NVLINK=1" SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_device_total_vram "tests/test_device_total_vram")
onecat_add_test_if_exists(test_launch_validation "tests/test_launch_validation")
onecat_add_test_if_exists(test_pinned_prefault "tests/test_pinned_prefault")
onecat_add_test_if_exists(test_copy_spans "tests/test_copy_spans")
onecat_add_test_if_exists(test_copy_to_host "tests/test_copy_to_host")
onecat_add_test_if_exists(test_dflash_ar_conv "tests/test_dflash_ar_conv")
onecat_add_test_if_exists(test_fp8_mx32 "tests/test_fp8_mx32")
onecat_add_test_if_exists(test_fp16_row_invariant
  "tests/test_fp16_row_invariant")
onecat_add_test_if_exists(test_gemm_load_code "tests/test_gemm_load_code")
onecat_add_test_if_exists(test_hc_down_silu "tests/test_hc_down_silu")
onecat_add_test_if_exists(test_gemm_head_batched_skinny "../core/tests/test_gemm_head_batched_skinny")
onecat_add_test_if_exists(test_pooled_key_head_batched "../core/tests/test_pooled_key_head_batched")
onecat_add_test_if_exists(test_gemm_moe_norm "tests/test_gemm_moe_norm")
onecat_add_test_if_exists(test_moe_trellis "tests/test_moe_trellis")
onecat_add_test_if_exists(test_fp8_dense_decode "tests/test_fp8_dense_decode")
onecat_add_test_if_exists(test_fp8_per_channel_qpn8 "tests/test_fp8_per_channel_qpn8")
onecat_add_test_if_exists(test_latent_router "tests/test_latent_router")
onecat_add_test_if_exists(test_skinny_moe_plan "tests/test_skinny_moe_plan")
onecat_add_test_if_exists(test_moe_router_streams "tests/test_moe_router_streams")
onecat_add_test_if_exists(test_moe_w2_streams "tests/test_moe_w2_streams")
onecat_add_test_if_exists(test_moe_nvfp4_s6_scales "tests/test_moe_nvfp4_s6_scales")
onecat_add_test_if_exists(test_moe_nvfp4_s6_prepack "tests/test_moe_nvfp4_s6_prepack")
onecat_add_test_if_exists(test_attn_ssm_spec "tests/test_attn_ssm_spec")
onecat_add_test_if_exists(test_kda_recurrent "tests/test_kda_recurrent")
onecat_add_test_if_exists(test_kda_spec "tests/test_kda_spec")
onecat_add_test_if_exists(test_kda_chunk "tests/test_kda_chunk")
onecat_add_test_if_exists(test_prefill_d128 "tests/test_prefill_d128")
onecat_add_test_if_exists(test_prefill_d256_v37 "tests/test_prefill_d256_v37")
onecat_add_test_if_exists(test_spec_tree "tests/test_spec_tree")
onecat_add_test_if_exists(test_tiered_kv "tests/test_tiered_kv")
onecat_add_test_if_exists(test_nvfp4_rows "tests/test_nvfp4_rows")
onecat_add_test_if_exists(test_paged_vram "tests/test_paged_vram")
onecat_add_test_if_exists(test_mla_index_pool4 "../core/tests/test_mla_index_pool4")
onecat_add_test_if_exists(test_mla_topk_causal "../core/tests/test_mla_topk_causal")
onecat_add_test_if_exists(test_gdn_prompt_strips "tests/test_gdn_prompt_strips")
onecat_add_test_if_exists(test_sampled_draft "tests/test_sampled_draft")
onecat_add_test_if_exists(test_fp16_rows "tests/test_fp16_rows")
onecat_add_test_if_exists(test_fp16_rows_verify "tests/test_fp16_rows_verify")
onecat_add_test_if_exists(test_local_topk_ties "tests/test_local_topk_ties")
onecat_add_test_if_exists(test_topk_shared "tests/test_topk_shared")
onecat_add_test_if_exists(test_topk_direct "tests/test_topk_direct")
onecat_add_test_if_exists(test_qwen4_v41_inkling "tests/test_qwen4_v41_inkling")
onecat_add_test_if_exists(test_vision "tests/test_vision")
onecat_add_test_if_exists(test_dense_vision "tests/test_dense_vision")
onecat_add_test_if_exists(test_dflash2_silu_rows "tests/test_dflash2_silu_rows")
onecat_add_test_if_exists(test_dflash2_silu_variants "tests/test_dflash2_silu_variants")
onecat_add_test_if_exists(test_dflash2_attn_split_counters "tests/test_dflash2_attn_split_counters")
onecat_add_test_if_exists(bench_dflash2_silu_mul "tests/bench_dflash2_silu_mul")
onecat_add_test_if_exists(test_vision_attn_tc "tests/test_vision_attn_tc")
onecat_add_test_if_exists(test_vision_attn_route "tests/test_vision_attn_route")
onecat_add_test_if_exists(test_wna16 "tests/test_wna16")
onecat_add_test_if_exists(bench_fp16_dense_tc "tests/bench_fp16_dense_tc")
onecat_add_test_if_exists(test_gguf "tests/test_gguf")
onecat_add_test_if_exists(test_prefix_numerics "tests/test_prefix_numerics")
onecat_add_test_if_exists(test_gdp_kernel "tests/test_gdp_kernel")
onecat_add_test_if_exists(test_gdp_decode "tests/test_gdp_decode")
onecat_add_test_if_exists(test_wide_res_router "tests/test_wide_res_router")
onecat_add_test_if_exists(test_moe_router_topk_smem "tests/test_moe_router_topk_smem")
onecat_add_test_if_exists(test_mhc_mixes_collapse "tests/test_mhc_mixes_collapse")
onecat_add_test_if_exists(test_mla_topk_local "tests/test_mla_topk_local")
onecat_add_test_if_exists(test_dsa_indexer_prep "tests/test_dsa_indexer_prep")
onecat_add_test_if_exists(test_mla_index_h4 "tests/test_mla_index_h4")
onecat_add_test_if_exists(test_mla_latent_int8 "tests/test_mla_latent_int8")
onecat_add_test_if_exists(test_mla_attn_scalar_fp16 "tests/test_mla_attn_scalar_fp16")
onecat_add_test_if_exists(test_glm_kv_int8 "tests/test_glm_kv_int8")
onecat_add_test_if_exists(test_mla_dcp_prefill_h8 "tests/test_mla_dcp_prefill_h8")
if(TEST test_mla_dcp_prefill_h8)
  set_tests_properties(test_mla_dcp_prefill_h8 PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_wave10_megafused "tests/test_wave10_megafused")
onecat_add_test_if_exists(test_wave10c_tp8_sharded "tests/test_wave10c_tp8_sharded")
onecat_add_test_if_exists(test_wave10_tp4_sharded "tests/test_wave10_tp4_sharded")
onecat_add_test_if_exists(test_tp8_bridge8_pruned "tests/test_tp8_bridge8_pruned")
onecat_add_test_if_exists(test_qsa_fused_prep_index "tests/test_qsa_fused_prep_index")
onecat_add_test_if_exists(test_qsa_index_shard "tests/test_qsa_index_shard")
onecat_add_test_if_exists(test_qsa_union_plan "tests/test_qsa_union_plan")
onecat_add_test_if_exists(test_qsa_decode_union "tests/test_qsa_decode_union")
onecat_add_test_if_exists(test_qsa_topk_order "tests/test_qsa_topk_order")
onecat_add_test_if_exists(test_qsa_index_rope "tests/test_qsa_index_rope")
onecat_add_test_if_exists(test_qsa_scorer_rows "tests/test_qsa_scorer_rows")
if(TEST test_qsa_scorer_rows)
  set_tests_properties(test_qsa_scorer_rows PROPERTIES SKIP_RETURN_CODE 77)
endif()
# Host-mapped group on any machine with two GPUs: the copy path only exists there.
onecat_add_test_if_exists(test_copy_allreduce "tests/test_copy_allreduce")
if(TEST test_copy_allreduce)
  set_tests_properties(test_copy_allreduce PROPERTIES
    ENVIRONMENT "ONECAT_DISABLE_NVLINK=1" SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_sandwich_norm_begin "tests/test_sandwich_norm_begin")
if(TEST test_sandwich_norm_begin)
  set_tests_properties(test_sandwich_norm_begin PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_comm_allgather_stress "tests/test_comm_allgather_stress")
if(TEST test_comm_allgather_stress)
  set_tests_properties(test_comm_allgather_stress PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_comm_moe_route_sum_allreduce "tests/test_comm_moe_route_sum_allreduce")
if(TEST test_comm_moe_route_sum_allreduce)
  set_tests_properties(test_comm_moe_route_sum_allreduce PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_tp8_nvswitch_prefill "tests/test_tp8_nvswitch_prefill")
if(TEST test_tp8_nvswitch_prefill)
  set_tests_properties(test_tp8_nvswitch_prefill PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_comm_alltoall_turns "tests/test_comm_alltoall_turns")
if(TEST test_comm_alltoall_turns)
  set_tests_properties(test_comm_alltoall_turns PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_allreduce_uneven_slices "tests/test_allreduce_uneven_slices")
if(TEST test_allreduce_uneven_slices)
  set_tests_properties(test_allreduce_uneven_slices PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_prefill_sandwich_norm "tests/test_prefill_sandwich_norm")
if(TEST test_prefill_sandwich_norm)
  set_tests_properties(test_prefill_sandwich_norm PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_exchange_rounds "tests/test_exchange_rounds")
if(TEST test_exchange_rounds)
  set_tests_properties(test_exchange_rounds PROPERTIES SKIP_RETURN_CODE 77)
  # The same over buffers in host memory.
  add_test(NAME test_exchange_rounds_host COMMAND test_exchange_rounds)
  set_tests_properties(test_exchange_rounds_host PROPERTIES
    ENVIRONMENT "ONECAT_DISABLE_NVLINK=1" SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_hc_peer_exchange "tests/test_hc_peer_exchange")
if(TEST test_hc_peer_exchange)
  set_tests_properties(test_hc_peer_exchange PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_fp16_gemm_accuracy "tests/test_fp16_gemm_accuracy")
onecat_add_test_if_exists(test_gemm_fp16_stack "tests/test_gemm_fp16_stack")
onecat_add_test_if_exists(test_lm_head_rows "tests/test_lm_head_rows")
onecat_add_test_if_exists(test_fp8_block_prefill_accuracy "tests/test_fp8_block_prefill_accuracy")
onecat_add_test_if_exists(test_fp8_qpn8_prefill_splitk "tests/test_fp8_qpn8_prefill_splitk")
onecat_add_test_if_exists(test_moe_nvfp4_group_split "tests/test_moe_nvfp4_group_split")
onecat_add_test_if_exists(test_moe_nvfp4_workspace_path "tests/test_moe_nvfp4_workspace_path")
if(TARGET test_moe_nvfp4_workspace_path)
  # the names of the recorded kernels come from the driver
  target_link_libraries(test_moe_nvfp4_workspace_path PRIVATE CUDA::cuda_driver)
endif()
onecat_add_test_if_exists(test_moe_prefill_tiles "tests/test_moe_prefill_tiles")
onecat_add_test_if_exists(test_markov_vocab "tests/test_markov_vocab")
onecat_add_test_if_exists(test_mla_latent576_damp_gate "tests/test_mla_latent576_damp_gate")
onecat_add_test_if_exists(test_sm70_audit_fixes "tests/test_sm70_audit_fixes")

# Benchmark (not a CTest): all-reduce of a host-mapped pair on the kernels and on the copy path.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_copy_allreduce.cpp")
  add_executable(bench_copy_allreduce tests/bench_copy_allreduce.cpp)
  target_include_directories(bench_copy_allreduce PRIVATE "${ONECAT_CORE_DIR}/include")
  target_compile_options(bench_copy_allreduce PRIVATE -O3)
  set_target_properties(bench_copy_allreduce PROPERTIES BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_copy_allreduce PRIVATE 1cat_sm70 pthread)
endif()

# Benchmark (not a CTest): latent MLA attention over the INT8 cache, scalar against tensor-core
# kernel.
if(EXISTS "${ONECAT_CORE_DIR}/tests/bench_mla_latent_tc.cu")
  add_executable(bench_mla_latent_tc "${ONECAT_CORE_DIR}/tests/bench_mla_latent_tc.cu")
  target_include_directories(bench_mla_latent_tc PRIVATE
    "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
  target_compile_options(bench_mla_latent_tc PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_mla_latent_tc PROPERTIES
    CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_mla_latent_tc PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_local_topk.cu")
  add_executable(bench_local_topk tests/bench_local_topk.cu)
  target_include_directories(bench_local_topk PRIVATE
    "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
  target_compile_options(bench_local_topk PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_local_topk PROPERTIES
    CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_local_topk PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

# Benchmark (not a CTest): skinny NVFP4 MoE decode (1 .. 512 rows) per call with distinct experts and DRAM-roof bytes.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_moe_skinny_decode.cu")
  add_executable(bench_moe_skinny_decode tests/bench_moe_skinny_decode.cu)
  target_include_directories(bench_moe_skinny_decode PRIVATE
    "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
  target_compile_options(bench_moe_skinny_decode PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_moe_skinny_decode PROPERTIES
    CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_moe_skinny_decode PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

# Benchmark (not a CTest): LookAtMyQuant trellis LatentMoE per-layer decode/prefill timing.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_moe_trellis.cu")
  add_executable(bench_moe_trellis tests/bench_moe_trellis.cu)
  target_include_directories(bench_moe_trellis PRIVATE
    "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
  target_compile_options(bench_moe_trellis PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_moe_trellis PROPERTIES
    CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_moe_trellis PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

# ---- Build-Time Hygiene & SM70 Silicon Audit Target ----
get_filename_component(ONECAT_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_program(ONECAT_BIN
  NAMES onecat
  HINTS
    "${ONECAT_REPO_ROOT}/crates/target/release"
    "${ONECAT_REPO_ROOT}/target/release"
    "${CMAKE_BINARY_DIR}/../cargo-target/release"
  DOC "Path to compiled 1CatRT 2.1.0 pure-Rust onecat binary"
)
if(NOT ONECAT_BIN)
  set(ONECAT_BIN "onecat" CACHE FILEPATH "Path to compiled 1CatRT 2.1.0 pure-Rust onecat binary" FORCE)
endif()

add_custom_target(v2_audit
  COMMAND bash "${ONECAT_REPO_ROOT}/tools/v2/check_v2_hygiene.sh"
          --all "${ONECAT_REPO_ROOT}" "${CMAKE_BINARY_DIR}"
  COMMAND "${CMAKE_COMMAND}" -E env
          "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:1cat_sm70>:$ENV{LD_LIBRARY_PATH}"
          "${ONECAT_BIN}" audit-ptx "$<TARGET_FILE:1cat_sm70>" --arch sm70 --strict
  DEPENDS 1cat_sm70
  WORKING_DIRECTORY "${ONECAT_REPO_ROOT}"
  COMMENT "Running 1Cat v2 source/ELF hygiene gate & SM70 PTX/SASS zero-spill audit"
  VERBATIM
)
