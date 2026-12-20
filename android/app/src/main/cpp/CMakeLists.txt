cmake_minimum_required(VERSION 3.22.1)
project(cinewhisper LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_C_STANDARD 11)

set(WHISPER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/whisper.cpp")
if(NOT EXISTS "${WHISPER_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "whisper.cpp not found at ${WHISPER_DIR}. Clone https://github.com/ggml-org/whisper.cpp.git into android/app/src/main/cpp/whisper.cpp")
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)

add_subdirectory("${WHISPER_DIR}" whisper_build EXCLUDE_FROM_ALL)

add_library(cinewhisper SHARED cinewhisper_jni.cpp)

target_include_directories(cinewhisper PRIVATE
    "${WHISPER_DIR}/include"
    "${WHISPER_DIR}/ggml/include"
)

find_library(LOG_LIB log)

target_link_libraries(cinewhisper PRIVATE
    whisper
    ${LOG_LIB}
    android
)

target_link_options(cinewhisper PRIVATE
    "-Wl,-z,max-page-size=16384"
    "-Wl,-z,common-page-size=16384"
)
