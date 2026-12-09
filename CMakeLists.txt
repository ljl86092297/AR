cmake_minimum_required(VERSION 3.10)
project(get_lat_lon_demo)

# 设置C++标准
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include_directories(
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/include
        #        /usr/include
        #        /usr/lib/gcc/aarch64-linux-gnu/11/include
        #        /usr/local/include
)
# 查找依赖库
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)

# 如果没有找到Eigen3，可以手动指定路径
# set(EIGEN3_INCLUDE_DIR "/usr/include/eigen3")


# 包含目录
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIR}

)

## 227 交付动态库：对外类名和公开方法保持为 AR2DK。
add_library(get_lat_lon_demo SHARED
        src/corner.cpp
        src/AR2DK.cpp
)
target_link_libraries(get_lat_lon_demo
    ${OpenCV_LIBS}
)

## 旧本地实现独立保留为 AR2DK_track，不混入交付库。
add_library(AR2DK_track STATIC EXCLUDE_FROM_ALL
        src/corner.cpp
        src/AR2DK_track.cpp
)
target_link_libraries(AR2DK_track
        ${OpenCV_LIBS}
)

## 多点可视化程序
add_executable(get_lat_lon_multi
        src/get_lat_lon_video_multi.cpp
)
target_link_libraries(get_lat_lon_multi
        get_lat_lon_demo
        ${OpenCV_LIBS}
)

# 输出信息
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")
message(STATUS "Eigen3 include dir: ${EIGEN3_INCLUDE_DIR}")

