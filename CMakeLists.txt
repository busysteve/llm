cmake_minimum_required(VERSION 3.24)

project(llm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Sibling checkout of CUDA nnCUDA (../nnCUDA), CUDA/CPU nnCUDA_CPU (../nnCUDA_CPU),
# OpenCL nnCL (../nnCL), ROCm nnROCm (../nnROCm), Arc nnArc (../nnArc),
# AGX nnAGX (../nnAGX), or CPU nnCPU (../nnCPU).
# ./build.sh cuda|cuda_cpu|opencl|amd|arc|agx|cpu sets this. The selected tree's own tests stay out of `all`.
set(NN_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../nnCUDA" CACHE PATH "path to CUDA nnCUDA, CUDA/CPU nnCUDA_CPU, OpenCL nnCL, ROCm nnROCm, Arc nnArc, AGX nnAGX, or CPU nnCPU")
if(NOT EXISTS "${NN_SOURCE}/CMakeLists.txt")
  message(FATAL_ERROR "NN_SOURCE has no CMakeLists.txt: ${NN_SOURCE}")
endif()
# nnCL ships src/kernels.cl. nnROCm ships elementwise.hip. nnArc ships elementwise.cpp.
# nnAGX ships src/kernels.metal. nnCUDA_CPU ships include/nn/place.hpp.
# nnCPU ships src/thread_pool.cpp and not place.hpp. The CUDA tree has none of those.
set(NN_IS_OPENCL FALSE)
set(NN_IS_ROCM FALSE)
set(NN_IS_ARC FALSE)
set(NN_IS_AGX FALSE)
set(NN_IS_CPU FALSE)
set(NN_IS_CUDA_CPU FALSE)
if(EXISTS "${NN_SOURCE}/src/kernels.cl")
  set(NN_IS_OPENCL TRUE)
elseif(EXISTS "${NN_SOURCE}/src/elementwise.hip")
  set(NN_IS_ROCM TRUE)
elseif(EXISTS "${NN_SOURCE}/src/elementwise.cpp")
  set(NN_IS_ARC TRUE)
elseif(EXISTS "${NN_SOURCE}/src/kernels.metal")
  set(NN_IS_AGX TRUE)
elseif(EXISTS "${NN_SOURCE}/include/nn/place.hpp")
  set(NN_IS_CUDA_CPU TRUE)
elseif(EXISTS "${NN_SOURCE}/src/thread_pool.cpp")
  set(NN_IS_CPU TRUE)
endif()
if(NN_IS_AGX)
  if(NOT APPLE)
    message(FATAL_ERROR "nnAGX builds only on Apple platforms (Metal).")
  endif()
  enable_language(OBJCXX)
elseif(NN_IS_ROCM)
  if(NOT DEFINED CMAKE_HIP_COMPILER)
    set(CMAKE_HIP_COMPILER /opt/rocm/bin/amdclang++)
  endif()
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx1152)
  endif()
  # Enable HIP in this directory so executables can link nnROCm device code.
  # The nested project() call does not publish CMAKE_HIP_LINK_EXECUTABLE here.
  enable_language(HIP)
elseif(NOT NN_IS_OPENCL AND NOT NN_IS_ARC AND NOT NN_IS_CPU AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()
add_subdirectory(${NN_SOURCE} nn_build EXCLUDE_FROM_ALL)
if(NN_IS_OPENCL)
  message(STATUS "llm backend: OpenCL (${NN_SOURCE})")
elseif(NN_IS_ROCM)
  message(STATUS "llm backend: ROCm (${NN_SOURCE})")
elseif(NN_IS_ARC)
  message(STATUS "llm backend: Arc (${NN_SOURCE})")
elseif(NN_IS_AGX)
  message(STATUS "llm backend: AGX (${NN_SOURCE})")
elseif(NN_IS_CUDA_CPU)
  message(STATUS "llm backend: CUDA/CPU (${NN_SOURCE})")
elseif(NN_IS_CPU)
  message(STATUS "llm backend: CPU (${NN_SOURCE})")
else()
  message(STATUS "llm backend: CUDA (${NN_SOURCE})")
endif()

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
find_package(ICU REQUIRED COMPONENTS uc)

add_library(llm STATIC src/tokenizer.cpp src/bpe.cpp src/hf_tokenizer.cpp src/data.cpp src/presets.cpp src/train.cpp src/generate.cpp src/rl.cpp src/chatml.cpp src/speech.cpp src/whisper.cpp src/qwen3_tts.cpp src/qwen4.cpp src/placement.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT CMAKE_CROSSCOMPILING)
  set_source_files_properties(src/qwen4.cpp PROPERTIES COMPILE_OPTIONS "-march=native")
endif()
target_link_libraries(llm PUBLIC nn Threads::Threads PRIVATE ICU::uc)
target_include_directories(llm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(NN_IS_CUDA_CPU)
  target_compile_definitions(llm PUBLIC LLM_NN_CUDA_CPU)
endif()

add_executable(llm_tests tests/test_bpe.cpp tests/test_hf_tokenizer.cpp tests/hf_probe.cpp tests/test_data.cpp tests/test_train.cpp tests/test_rl.cpp tests/test_chatml.cpp tests/test_speech.cpp tests/test_whisper.cpp tests/test_qwen4.cpp)
target_link_libraries(llm_tests PRIVATE llm)
target_compile_definitions(llm_tests PRIVATE LLM_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
if(NOT NN_IS_ARC AND NOT NN_IS_AGX)
  target_compile_definitions(llm_tests PRIVATE LLM_NN_ACTIVATION_DTYPE)
endif()
# CUDA IndexTensor is read with cudaMemcpy. OpenCL, ROCm, Arc, AGX, and CPU use IndexTensor::to_host().
if(NOT NN_IS_OPENCL AND NOT NN_IS_ROCM AND NOT NN_IS_ARC AND NOT NN_IS_AGX AND NOT NN_IS_CPU)
  target_compile_definitions(llm_tests PRIVATE LLM_NN_CUDA)
endif()

add_executable(train_tiny examples/train_tiny.cpp)
target_link_libraries(train_tiny PRIVATE llm)

add_executable(train_bench examples/train_bench.cpp)
target_link_libraries(train_bench PRIVATE llm)

add_executable(train_chat examples/train_chat.cpp)
target_link_libraries(train_chat PRIVATE llm)

add_executable(train_bert_chat examples/train_bert_chat.cpp)
target_link_libraries(train_bert_chat PRIVATE llm)

add_executable(train_data examples/train_data.cpp)
target_link_libraries(train_data PRIVATE llm)

add_executable(chat examples/chat.cpp)
target_link_libraries(chat PRIVATE llm)

add_executable(finetune examples/finetune.cpp)
target_link_libraries(finetune PRIVATE llm)

add_executable(reinforce examples/reinforce.cpp)
target_link_libraries(reinforce PRIVATE llm)

add_executable(voice examples/voice.cpp)
target_link_libraries(voice PRIVATE llm)

add_executable(speech examples/speech.cpp)
target_link_libraries(speech PRIVATE llm)

add_executable(pipe examples/pipe.cpp)
target_link_libraries(pipe PRIVATE llm)

add_executable(whisper examples/whisper.cpp)
target_link_libraries(whisper PRIVATE llm)

add_executable(webui examples/webui.cpp)
target_link_libraries(webui PRIVATE llm)

add_executable(gguf examples/gguf.cpp)
add_executable(hf examples/hf.cpp)

find_package(CURL)
find_package(OpenSSL)
if(CURL_FOUND AND OPENSSL_FOUND)
  add_executable(openface examples/openface.cpp)
  target_link_libraries(openface PRIVATE CURL::libcurl OpenSSL::Crypto)
  target_compile_definitions(openface PRIVATE OPENFACE_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
  message(STATUS "openface: enabled")
else()
  message(STATUS "openface: skipped (libcurl and OpenSSL are required)")
endif()

# nnROCm device code is linked by the HIP compiler. Host objects stay C++.
# nnArc device code is linked with -fsycl. gguf does not link nn.
if(NN_IS_ROCM)
  set_target_properties(llm_tests train_tiny train_bench train_chat train_bert_chat train_data chat finetune reinforce voice speech pipe whisper webui
    PROPERTIES LINKER_LANGUAGE HIP)
endif()
if(NN_IS_ARC)
  foreach(llm_bin llm_tests train_tiny train_bench train_chat train_bert_chat train_data chat finetune reinforce voice speech pipe whisper webui)
    target_compile_options(${llm_bin} PRIVATE -fsycl)
    target_link_options(${llm_bin} PRIVATE -fsycl)
  endforeach()
endif()

enable_testing()
add_test(NAME bpe COMMAND llm_tests)
