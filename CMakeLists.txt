cmake_minimum_required(VERSION 3.20)
project(nir_c_runtime VERSION 0.9.1 LANGUAGES C)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(NIR_C_RUNTIME_BUILD_BENCH "Build the nir_bench benchmarking tool" ON)
option(NIR_C_RUNTIME_INSTALL "Install the library, bench tool, and package config files" ON)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug)
endif()

if(MSVC)
  # MSVC warning set mirroring the -Wall -Wextra -Werror gate above:
  # level 3 warnings (narrowing conversions, etc.) are errors. The
  # C4996 deprecation notices for plain ISO C file/string calls
  # (fopen, sprintf, strcpy) are silenced project-wide instead: the
  # code is portable C11 and the _s-suffixed replacements are
  # MSVC-only, so switching would trade standard calls for
  # platform ifdefs with no behavior gain.
  add_compile_options(/W3 /WX)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(-Wall -Wextra -Werror)
endif()

add_library(nir_c_runtime
  src/json.c
  src/tensor.c
  src/graph.c
  src/ops.c
  src/runtime.c
  src/fixed_event.c
  src/train.c
  src/stdp_graph.c
  src/init.c
  src/schedule.c
  src/loss.c
  src/rng.c
  src/encode.c
  src/data.c
  src/checkpoint.c
  src/minibatch.c
  src/tape.c
  src/driver.c
  src/driver_loop.c
  src/nirbin.c
  src/quant_ops.c
)
target_include_directories(nir_c_runtime PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>) 
# libm is a separate library on POSIX toolchains but part of the
# MSVC CRT; linking `m` by name fails the Windows configure.
if(NOT MSVC)
  target_link_libraries(nir_c_runtime PUBLIC m)
endif()

if(NIR_C_RUNTIME_BUILD_BENCH)
  add_executable(nir_bench tools/bench_runtime.c)
  target_link_libraries(nir_bench PRIVATE nir_c_runtime)
endif()

if(NIR_C_RUNTIME_INSTALL)
  set(_nir_c_runtime_install_targets nir_c_runtime)
  if(NIR_C_RUNTIME_BUILD_BENCH)
    list(APPEND _nir_c_runtime_install_targets nir_bench)
  endif()
  install(TARGETS ${_nir_c_runtime_install_targets}
    EXPORT nir_c_runtimeTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  set(_nir_c_runtime_cmake_dir ${CMAKE_INSTALL_LIBDIR}/cmake/nir_c_runtime)
  install(EXPORT nir_c_runtimeTargets
    FILE nir_c_runtimeTargets.cmake
    NAMESPACE nir_c_runtime::
    DESTINATION ${_nir_c_runtime_cmake_dir})
  configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/nir_c_runtimeConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/nir_c_runtimeConfig.cmake
    INSTALL_DESTINATION ${_nir_c_runtime_cmake_dir})
  write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/nir_c_runtimeConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion)
  install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/nir_c_runtimeConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/nir_c_runtimeConfigVersion.cmake
    DESTINATION ${_nir_c_runtime_cmake_dir})
  if(NOT WIN32)
    set(NIR_PC_LIBM "-lm")
  else()
    set(NIR_PC_LIBM "")
  endif()
  configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/nir_c_runtime.pc.in
    ${CMAKE_CURRENT_BINARY_DIR}/nir_c_runtime.pc
    @ONLY)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/nir_c_runtime.pc
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
endif()

enable_testing()
add_subdirectory(tests)
add_subdirectory(examples)
