cmake_minimum_required(VERSION 3.16)
project(SerialOscilloscope CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Release build by default ──────────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ── Find packages ─────────────────────────────────────────────────────────────
find_package(OpenGL REQUIRED)
find_package(glfw3  REQUIRED)   # brew install glfw   |   apt install libglfw3-dev

# ── Source files ──────────────────────────────────────────────────────────────
set(IMGUI_DIR   "${CMAKE_SOURCE_DIR}/imgui")
set(IMPLOT_DIR  "${CMAKE_SOURCE_DIR}/implot")
set(KISSFFT_DIR "${CMAKE_SOURCE_DIR}/kissfft")

set(SOURCES
    serial_oscilloscope.cpp

    # Dear ImGui core
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp

    # ImGui GLFW + OpenGL3 backend
    ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
    ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp

    # ImPlot
    ${IMPLOT_DIR}/implot.cpp
    ${IMPLOT_DIR}/implot_items.cpp

    # KissFFT (C source — CMake handles mixed C/C++ fine)
    ${KISSFFT_DIR}/kiss_fft.c
)

add_executable(oscilloscope ${SOURCES})

target_include_directories(oscilloscope PRIVATE
    ${IMGUI_DIR}
    ${IMGUI_DIR}/backends
    ${IMPLOT_DIR}
    ${KISSFFT_DIR}
)

target_link_libraries(oscilloscope PRIVATE
    OpenGL::GL
    glfw
)

# ── Platform specifics ────────────────────────────────────────────────────────
if(UNIX AND NOT APPLE)
    target_link_libraries(oscilloscope PRIVATE dl pthread)
endif()

if(APPLE)
    target_link_libraries(oscilloscope PRIVATE
        "-framework Cocoa"
        "-framework IOKit"
        "-framework CoreFoundation"
    )
endif()

if(WIN32)
    # Link against setupapi for port enumeration
    target_link_libraries(oscilloscope PRIVATE setupapi)
    # Hide console window in release
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        set_target_properties(oscilloscope PROPERTIES
            WIN32_EXECUTABLE TRUE)
    endif()
endif()

# ── Compiler warnings ─────────────────────────────────────────────────────────
if(MSVC)
    target_compile_options(oscilloscope PRIVATE /W3)
else()
    target_compile_options(oscilloscope PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

# ── Install ───────────────────────────────────────────────────────────────────
install(TARGETS oscilloscope DESTINATION bin)

message(STATUS "Build type : ${CMAKE_BUILD_TYPE}")
message(STATUS "Platform   : ${CMAKE_SYSTEM_NAME}")
