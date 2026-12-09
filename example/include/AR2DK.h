//
// Created by EDY on 2026/1/14.
//

#ifndef GET_LAT_LON_DEMO_AR2DK_H
#define GET_LAT_LON_DEMO_AR2DK_H
#include "common.h"
#include <string>
#include <vector>
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/calib3d.hpp>
#include <Eigen/Dense>
#include <opencv2/core/eigen.hpp>
#include "corner.h"
#include <fstream>
#include <iostream>
using namespace std;
using namespace cv;
using namespace Eigen;
class AR2DK
{
public:
    /********************************************************************************
    *函数描述： 构造初始化
    *函数参数：
            lat：home点纬度
            lon：home点经度
            h：home点高度
    *函数返回值： 无
    *********************************************************************************/
    AR2DK(double in_lat, double in_lon, double in_h);
    /********************************************************************************
    *函数描述： 读取相机外参和相机内参
    *函数参数：
            in_slam_imu_carlib：相机外参文件地址
            in_intrinsicspath：相机内参文件地址
    *函数返回值： 无
    *********************************************************************************/
    void initparms(const std::string in_slam_imu_carlib, const std::string in_intrinsicspath);

    /********************************************************************************
    *函数描述： 更新home点
    *函数参数：
            lat：home点纬度
            lon：home点经度
            h：home点高度
    *函数返回值： 无
    *********************************************************************************/
    void sethome(double in_lat, double in_lon, double in_h);
    /********************************************************************************
    *函数描述： 根据传入的经纬度，计算home点以及离home点distance_m远的点的图像像素坐标
    *函数参数：
            in_IMUcurrent：当前未知imu的信息
            in_distance_m：半径长度
            out_pixel_points：输出的home以及离home点distance_m远的像素坐标
    *函数返回值： 无
    *********************************************************************************/
    int get_lat_lon(const imu_information_AR& in_IMUcurrent,double in_distance_m,std::vector<Point2f>& out_pixel_points);

private:
    void parsecamereyaml(const std::string filepath);
    void trim(std::string& s);
    void latLonToNED(double lat, double lon, double alt,
                     double ref_lat, double ref_lon, double ref_alt,
                     double& north, double& east, double& down);

    Eigen::Matrix3d R_cam2car;
    GeoPoint_AR home_;
    //内参和畸变系数
    cv::Mat K_;
    cv::Mat D_;

};


#endif //GET_LAT_LON_DEMO_AR2DK_H
