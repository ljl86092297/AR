//
// Created by EDY on 2026/1/14.
//

#ifndef GET_LAT_LON_DEMO_AR2DK_TRACK_H
#define GET_LAT_LON_DEMO_AR2DK_TRACK_H
#include "common.h"
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/calib3d.hpp>
#include <Eigen/Dense>
#include <opencv2/core/eigen.hpp>
#include "corner.h"
#include <fstream>
#include <algorithm>
#include <iostream>
#include <opencv2/core/mat.hpp>
using namespace std;
using namespace cv;
using namespace Eigen;
class AR2DK_track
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
    AR2DK_track(double in_lat, double in_lon, double in_h);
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
            out_pixel_points：输出顺序与 227 动态库一致；
                [0] = 当前 HOME 点，[1] = 离当前位置 distance_m 的边界参考点
    *函数返回值： 无
    *********************************************************************************/
    int get_lat_lon(const imu_information_AR& in_IMUcurrent,double in_distance_m,std::vector<Point2f>& out_pixel_points);

    /********************************************************************************
    *函数描述： 根据传入的经纬度，计算home点周围地面正方形四个角点和中心点的图像像素坐标
    *函数参数：
            in_IMUcurrent：当前位置imu的信息
            side_length_m：地面正方形边长，单位为米
            out_pixel_points：固定按地理方向输出，不随相机姿态重排：
                             [0]西北，[1]东北，[2]东南，[3]西南，[4]中心
    *函数返回值： 成功返回1，失败返回0
    *********************************************************************************/
    int get_lat_lon_4points(const imu_information_AR& in_IMUcurrent,
                            double side_length_m,
                            std::vector<Point2f>& out_pixel_points);

    void updateOffsetAngle(double pitch_angle, double yaw_angle, double roll_angle);


    /********************************************************************************
    *函数描述： 根据上一帧的图片和坐标点，计算的得到当前帧的坐标点
    *函数参数：
            prev_frame：上一帧的图片
            prev_pts：上一帧的坐标点位置
            current_frame：当前帧图像
            tracked_point：当前帧的坐标点位置
    *函数返回值： 无
    *********************************************************************************/
    bool track(const cv::Mat& prev_frame,
                      const std::vector<cv::Point2f>& prev_pts,
                      const cv::Mat& current_frame,
                      std::vector<cv::Point2f>& tracked_point);

    // ── 诊断量：最近一次 get_lat_lon 对第 0 个点(home)真实算出的中间量,供叠加显示 ──
    double dbg_down_        = 0.0;  ///< NED down 分量(≈飞行高度 h, m)
    double dbg_D_           = 0.0;  ///< 水平距离 sqrt(north^2+east^2) (m)
    double dbg_slant_       = 0.0;  ///< 斜距 |NED| (m)
    double dbg_depression_  = 0.0;  ///< 俯角 atan(down/D) (deg)
    double dbg_offaxis_     = 0.0;  ///< 目标相对相机光轴的离轴角 (deg)
    bool   dbg_valid_       = false;///< 本帧诊断量是否有效


private:
    void parsecamereyaml(const std::string filepath);
    // 解析 Design Calibration Results (INI 风格) 针孔内参，成功返回 true
    bool parseDesignCalibYaml(const std::string filepath);
    void trim(std::string& s);
    void latLonToNED(double lat, double lon, double alt,
                     double ref_lat, double ref_lon, double ref_alt,
                     double& north, double& east, double& down);
    cv::Mat toGray(const cv::Mat& frame);
    void ensureGray(const cv::Mat& frame, cv::Mat& gray_buffer);
    cv::Rect computeTrackingRoi(const std::vector<cv::Point2f>& points, const cv::Size& frame_size, int padding) const;
    Eigen::Matrix3d R_cam2car;
    // 相机光心在机体坐标系(前-右-下)下的位置, 单位 m。
    // 与外参 yaml 的 t_n_b 一一对应, 读出来直接用, 不做任何符号转换。
    // 投影公式里以减法出现: point_cam = R_b_c * (body_point - T_cam2car),
    // 即把目标从"相对机体原点"换算成"相对相机光心"。符号只在公式里出现这一次。
    // 等价关系(供对照 BA/Kalibr 的输出): T_cam2car = t_ic = -R_cam2car * t_ci。
    // 文件里没有 t_n_b 时保留这里的默认值。
    Eigen::Vector3d T_cam2car{0.4721, 0.0004, -0.1639};
    GeoPoint_AR home_;
    //内参和畸变系数
    cv::Mat Kmat_;
    cv::Mat  D_;
    //投影模型：true=鱼眼(fisheye)，false=普通针孔(pinhole, 径向畸变 k1,k2,k3)
    bool is_fisheye_ = true;
    double fov_x;
    double fov_y;
    float imgw;
    float imgh;
    double RAD_TO_DEG = 180.0 / M_PI;
    // ── 追踪状态 ──
    int         frame_count_;    ///< 已处理帧数

    // ── 坐标数据 ──
    std::vector<cv::Point2f> prev_pts;  ///< 当前帧 A 点坐标（track 计算结果）

    // ── 轨迹历史 ──
    std::vector<cv::Point2f> trajectory_;  ///< 历史轨迹点

    // ── 光流参数 ──
    cv::Size    win_size_;       ///< LK 搜索窗口大小
    int         max_level_;      ///< 金字塔层数
    float       fb_thresh_;      ///< 前后向验证误差阈值

    // ── 计算结果 ──
    float       fb_error_;       ///< 最近一次前后向误差

    /// LK 终止条件
    cv::TermCriteria term_criteria_ = cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);




    cv::Size forward_win_size_ = cv::Size(15, 15);
    cv::Size backward_win_size_ = cv::Size(21, 21);
    int forward_max_level_ = 2;
    int backward_max_level_ = 3;
    float fb_thresh_sq_ = 9.0f;

    cv::Mat prev_gray_;
    cv::Mat curr_gray_;
    std::vector<cv::Mat> prev_pyramid_;
    std::vector<cv::Mat> curr_pyramid_;
    std::vector<cv::Point2f> next_pts_cache_;
    std::vector<cv::Point2f> back_pts_cache_;
    std::vector<uchar> status_cache_;
    std::vector<uchar> back_status_cache_;
    std::vector<float> err_cache_;
    std::vector<float> back_err_cache_;
    std::vector<cv::Point2f> valid_prev_pts_cache_;
    std::vector<cv::Point2f> valid_next_pts_cache_;
    std::vector<cv::Point2f> valid_back_pts_cache_;
    std::vector<int> valid_indices_cache_;
    std::vector<int> forward_success_indices_cache_;

    int roi_padding_ = 160;
    double roi_full_frame_ratio_threshold_ = 0.6;

};


#endif //GET_LAT_LON_DEMO_AR2DK_TRACK_H
