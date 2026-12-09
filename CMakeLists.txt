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

## 添加可执行文件
add_executable(get_lat_lon_demo
#        src/get_lat_lon_video_1.cpp
        src/get_lat_lon_video_multi.cpp
#        src/get_lat_lon_video_merged.cpp
#        src/get_lat_lon_video_save_csv.cpp
#        src/get_lat_lon_video_from_csv.cpp
#        src/get_lat_lon_video_from_csv_matched.cpp
#        src/get_lat_lon_video_from_csv_3576.cpp
        src/corner.cpp
        src/AR2DK_1.cpp

)


#add_library(get_lat_lon_demo SHARED
#        src/corner.cpp
#        src/AR2DK.cpp
#
#)

# 链接库
target_link_libraries(get_lat_lon_demo
    ${OpenCV_LIBS}
)

## 多点可视化版本
add_executable(get_lat_lon_multi
        src/get_lat_lon_video_multi.cpp
        src/corner.cpp
        src/AR2DK_1.cpp
)
target_link_libraries(get_lat_lon_multi
    ${OpenCV_LIBS}
)

# 输出信息
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")
message(STATUS "Eigen3 include dir: ${EIGEN3_INCLUDE_DIR}")

