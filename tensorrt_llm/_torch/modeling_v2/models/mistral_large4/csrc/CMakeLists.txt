#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.
#

# mistral_large4 native code. Target-owned sources live in <target>/csrc/; see
# cpp/tensorrt_llm/modeling_v2/README.md.
add_modeling_v2_family(mistral_large4)

set(ml4_mega_cu
    "${CMAKE_CURRENT_SOURCE_DIR}/../mistral_large_4_nvfp4__sm_107__tp/csrc/ml4Megakernel.cu"
)
set_property(
  SOURCE "${ml4_mega_cu}"
  APPEND
  PROPERTY COMPILE_DEFINITIONS ML4_SMEM_MAIN=200704 ML4_SETUP_MODE=1 ML4_LEAN=1)
set_property(
  SOURCE "${ml4_mega_cu}" APPEND
  PROPERTY COMPILE_OPTIONS --maxrregcount=200 --ftz=false --prec-div=true
           --prec-sqrt=true)
if(107 IN_LIST CMAKE_CUDA_ARCHITECTURES_ORIG)
  set_property(
    SOURCE "${ml4_mega_cu}" APPEND
    PROPERTY COMPILE_OPTIONS --generate-code=arch=compute_107a,code=sm_107a)
endif()

add_modeling_v2_target(
  mistral_large4 mistral_large_4_nvfp4__sm_107__tp
  ARCHS 100f
  SOURCES *.cu *.cpp
  DEPS cuda_driver
  REQUIRES MULTI_DEVICE)
