cmake_minimum_required(VERSION 3.20)
project(nir_c_runtime C)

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
)
target_include_directories(nir_c_runtime PUBLIC include)
# libm is a separate library on POSIX toolchains but part of the
# MSVC CRT; linking `m` by name fails the Windows configure.
if(NOT MSVC)
  target_link_libraries(nir_c_runtime PUBLIC m)
endif()

enable_testing()
add_subdirectory(tests)
add_subdirectory(examples)
