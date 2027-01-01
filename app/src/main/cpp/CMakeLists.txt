cmake_minimum_required(VERSION 3.22)
project(redmi17isp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTING "Build standalone desktop unit tests" OFF)

set(ISP_SOURCES
    streaming_align_merge.cpp
    finish_isp.cpp
    vulkan_finish.cpp
)

if(ANDROID)
    add_library(redmi17isp SHARED
        ${ISP_SOURCES}
        jni_bridge.cpp
    )

    target_compile_options(redmi17isp PRIVATE
        -O3
        -fvisibility=hidden
        -fno-exceptions
        -fno-rtti
        -ffunction-sections
        -fdata-sections
        -Wall
        -Wextra
        -Wno-unused-parameter
    )

    target_link_options(redmi17isp PRIVATE
        -Wl,--gc-sections
        -Wl,--exclude-libs,ALL
    )

    target_include_directories(redmi17isp PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/shaders
    )

    find_library(log-lib log)
    find_library(android-lib android)
    find_library(jnigraphics-lib jnigraphics)
    target_link_libraries(redmi17isp PRIVATE
        ${log-lib}
        ${android-lib}
        ${jnigraphics-lib}
        ${CMAKE_DL_LIBS}
    )
else()
    add_library(redmi17isp_core STATIC ${ISP_SOURCES})
    target_include_directories(redmi17isp_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(redmi17isp_core PRIVATE
        -O2
        -Wall
        -Wextra
        -Wno-unused-parameter
    )
    find_package(Threads REQUIRED)
    target_link_libraries(redmi17isp_core PUBLIC Threads::Threads)

    if(BUILD_TESTING)
        enable_testing()
        add_executable(redmi17_isp_tests tests/isp_tests.cpp)
        target_link_libraries(redmi17_isp_tests PRIVATE redmi17isp_core)
        target_compile_options(redmi17_isp_tests PRIVATE -Wall -Wextra -Wno-unused-parameter)
        add_test(NAME redmi17_isp_tests COMMAND redmi17_isp_tests)
    endif()
endif()
