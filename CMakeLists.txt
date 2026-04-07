cmake_minimum_required(VERSION 3.10)
project(tlc_native_backend)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 1. Dynamic Discovery of OpenCV
# On Windows, you pass -DOpenCV_DIR in the command line.
# On Android, the NDK/Gradle handles this automatically.
find_package(OpenCV REQUIRED)

# 2. Universal Include Paths
# We use PROJECT_SOURCE_DIR to keep paths relative to your folder
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_INCLUDE_DIRS}
    ${PROJECT_SOURCE_DIR}
)

# 3. Define the Library
add_library(tlc_native_backend SHARED 
    utils.cpp 
    lane_detector.cpp
    spot_detector.cpp
    densitometer_engine.cpp 
    ffi_bridge.cpp
    config_handler.cpp
)

# 4. Linking Logic
# We link to the variables provided by the find_package or command line
target_link_libraries(tlc_native_backend 
    ${OpenCV_LIBS} 
    ${ONNXRUNTIME_LIBRARIES}
)

# 5. Mobile Export Settings
if(NOT WIN32)
    set_target_properties(tlc_native_backend PROPERTIES 
        CLEAN_DIRECT_OUTPUT 1
        NO_SONAME 1
    )
endif()