//
// Created by EDY on 2026/1/14.
//
#include "AR2DK_track.h"

void AR2DK_track::ensureGray(const cv::Mat& frame, cv::Mat& gray_buffer)
{
    if (frame.channels() == 1) {
        gray_buffer = frame;
        return;
    }

    cv::cvtColor(frame, gray_buffer, cv::COLOR_BGR2GRAY);
}

cv::Rect AR2DK_track::computeTrackingRoi(const std::vector<cv::Point2f>& points,
                                   const cv::Size& frame_size,
                                   int padding) const
{
    if (points.empty()) {
        return cv::Rect(0, 0, frame_size.width, frame_size.height);
    }

    float min_x = points[0].x;
    float min_y = points[0].y;
    float max_x = points[0].x;
    float max_y = points[0].y;
    for (size_t i = 1; i < points.size(); ++i) {
        min_x = std::min(min_x, points[i].x);
        min_y = std::min(min_y, points[i].y);
        max_x = std::max(max_x, points[i].x);
        max_y = std::max(max_y, points[i].y);
    }

    const int x0 = std::max(0, static_cast<int>(std::floor(min_x)) - padding);
    const int y0 = std::max(0, static_cast<int>(std::floor(min_y)) - padding);
    const int x1 = std::min(frame_size.width, static_cast<int>(std::ceil(max_x)) + padding + 1);
    const int y1 = std::min(frame_size.height, static_cast<int>(std::ceil(max_y)) + padding + 1);
    return cv::Rect(x0, y0, std::max(1, x1 - x0), std::max(1, y1 - y0));
}

AR2DK_track::AR2DK_track(double lat, double lon, double h)
{
    home_.lat = lat;
    home_.lon = lon;
    home_.h = h;

}



void AR2DK_track::updateOffsetAngle(double pitch_angle, double yaw_angle, double roll_angle)
{
    Eigen::Vector3d euler_angles = R_cam2car.eulerAngles(2, 1, 0);
    float pitch = euler_angles[1]*RAD_TO_DEG;

    pitch += pitch_angle;   //负数向上偏移  正数向下偏移
    euler_angles[1] = pitch / RAD_TO_DEG;


    float yaw = euler_angles[0]*RAD_TO_DEG;
    yaw += yaw_angle;  //负数是向左转
    euler_angles[0] = yaw / RAD_TO_DEG;

    float rool = euler_angles[2]*RAD_TO_DEG;
    rool += roll_angle;   //负数是向左移
    euler_angles[2] = rool / RAD_TO_DEG;

    double yaw_rad   = euler_angles[0];
    double pitch_rad_new = euler_angles[1]; // 使用修改后的pitch
    double roll_rad  = euler_angles[2];


    R_cam2car = Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d::UnitZ()) *
                     Eigen::AngleAxisd(pitch_rad_new, Eigen::Vector3d::UnitY()) *
                     Eigen::AngleAxisd(roll_rad, Eigen::Vector3d::UnitX());
}


void AR2DK_track::sethome(double lat, double lon, double h) {
    home_.lat = lat;
    home_.lon = lon;
    home_.h = h;
}
void AR2DK_track::trim(std::string& s) {
    if (s.empty()) return;
    s.erase(0, s.find_first_not_of(" \t\n\r"));
    s.erase(s.find_last_not_of(" \t\n\r") + 1);
}

void AR2DK_track::parsecamereyaml(const std::string filepath)
{
    cv::FileStorage fs(filepath, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        std::cerr << "Error: Could not open input file " << filepath << std::endl;
        return;
    }

    fs["image_width"] >> imgw;
    fs["image_height"] >> imgh;
    fs["camera_matrix"] >> Kmat_;
    fs["distortion_coefficients"] >> D_;
    fs.release();

    if (Kmat_.empty() || Kmat_.rows != 3 || Kmat_.cols != 3) {
        std::cerr << "Error: Invalid camera_matrix in " << filepath << std::endl;
        return;
    }

    if (D_.empty()) {
        std::cerr << "Error: Invalid distortion_coefficients in " << filepath << std::endl;
        return;
    }

    D_ = D_.reshape(1, 1);
    if (D_.cols != 4) {
        std::cerr << "Error: Expected 4 fisheye distortion coefficients in " << filepath << std::endl;
        return;
    }

    Kmat_.convertTo(Kmat_, CV_64F);
    D_.convertTo(D_, CV_64F);

    const double fx = Kmat_.at<double>(0, 0);
    const double fy = Kmat_.at<double>(1, 1);
    fov_x = 2.0 * atan(imgw / (2.0 * fx));
    fov_y = 2.0 * atan(imgh / (2.0 * fy));
}



void AR2DK_track::initparms(const std::string slam_imu_carlib, const std::string intrinsicspath)
{
    cv::Mat loaded_mat;
    cv::FileStorage fs(slam_imu_carlib, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        std::cerr << "Error: Could not open file for reading: " << slam_imu_carlib << std::endl;
    }
    fs["R_n_b"] >> loaded_mat; // 从键 "R_n_b" 读取数据
    cv::cv2eigen(loaded_mat, R_cam2car);
    if (loaded_mat.empty()) {
        std::cerr << "Error: Failed to read 'R_n_b' key from " << slam_imu_carlib << std::endl;
    } else {
        std::cout << "Successfully loaded matrix from " << slam_imu_carlib << " into a cv::Mat." << std::endl;
    }

    // 平移外参也从同一个外参文件读, 键名 t_n_b (3x1 或 1x3 均可)。
    // t_n_b 就是投影公式里的 T_b_c, 一一对应, 直接使用, 不做符号转换。
    // 文件里没有这个键时沿用 T_cam2car 的默认值, 老标定文件不用改也能跑。
    cv::Mat loaded_t;
    fs["t_n_b"] >> loaded_t;
    if (loaded_t.empty()) {
        std::cerr << "Warning: no 't_n_b' key in " << slam_imu_carlib
                  << ", 使用默认平移外参 [" << T_cam2car(0) << ", " << T_cam2car(1)
                  << ", " << T_cam2car(2) << "]" << std::endl;
    } else if (loaded_t.total() != 3) {
        std::cerr << "Error: 't_n_b' 不是 3 个元素 (实际 " << loaded_t.total() << " 个), 使用默认平移外参"
                  << std::endl;
    } else {
        loaded_t.convertTo(loaded_t, CV_64F);
        T_cam2car << loaded_t.at<double>(0), loaded_t.at<double>(1), loaded_t.at<double>(2);
        std::cout << "Successfully loaded t_n_b (=T_b_c) from " << slam_imu_carlib << ": ["
                  << T_cam2car(0) << ", " << T_cam2car(1) << ", " << T_cam2car(2) << "]" << std::endl;
    }
    fs.release();
    parsecamereyaml(intrinsicspath);

}




int AR2DK_track::get_lat_lon(const imu_information_AR& in_IMUcurrent,double distance_m,vector<Point2f>& out_pixel_points)
{


    // 使用当前帧的IMU信息计算旋转矩阵
    double uav_roll = (in_IMUcurrent.roll / 180.) * 3.14159265359;
    double uav_pitch = (in_IMUcurrent.pitch / 180.) * 3.14159265359;
    double uav_yaw = (in_IMUcurrent.yaw / 180.) * 3.14159265359;

    Eigen::Matrix3d R_n_b;
    R_n_b << cos(uav_yaw) * cos(uav_pitch),
            cos(uav_yaw) * sin(uav_roll) * sin(uav_pitch) - cos(uav_roll) * sin(uav_yaw),
            sin(uav_yaw) * sin(uav_roll) + cos(uav_yaw) * cos(uav_roll) * sin(uav_pitch),
            cos(uav_pitch) * sin(uav_yaw),
            cos(uav_yaw) * cos(uav_roll) + sin(uav_yaw) * sin(uav_roll) * sin(uav_pitch),
            cos(uav_roll) * sin(uav_yaw) * sin(uav_pitch) - cos(uav_yaw) * sin(uav_roll),
            -sin(uav_pitch),
            cos(uav_pitch) * sin(uav_roll),
            cos(uav_roll) * cos(uav_pitch);

    // 当前帧的经纬度作为参考点
    const double ref_lat = ((double)in_IMUcurrent.lat) / 10000000.0;
    const double ref_lon = ((double)in_IMUcurrent.lon) / 10000000.0;
    const double ref_alt = ((double)in_IMUcurrent.alt) / 1000.0;

    // 清空输出容器
    out_pixel_points.clear();
    vector<GeoPoint_AR> corners;
//    vector<GeoPoint> radius = computeSquareCorners(ref_lat, ref_lon, ref_alt);
    GeoPoint_AR radius = moveAlongYaw(ref_lat, ref_lon, ref_alt, in_IMUcurrent.yaw, distance_m);
//    GeoPoint_AR radius1 = moveAlongYaw(ref_lat, ref_lon, ref_alt, std::fmod((in_IMUcurrent.yaw - 90.0f), 360.0), distance_m);
//    GeoPoint_AR radius2 = moveAlongYaw(ref_lat, ref_lon, ref_alt, std::fmod((in_IMUcurrent.yaw + 90.0f), 360.0), distance_m);
//    GeoPoint_AR radius3 = moveAlongYaw(ref_lat, ref_lon, ref_alt, std::fmod((in_IMUcurrent.yaw - 180.0f), 360.0), distance_m);

    corners.push_back(GeoPoint_AR{ref_lat, ref_lon,ref_alt});
    corners.push_back(radius);
//    corners.push_back(radius1);
//    corners.push_back(radius2);
//    corners.push_back(radius3);
    // 将第一帧的经纬度点转化到当前帧的无人机坐标系下，然后投影到图片
    for (size_t i = 0; i < corners.size(); i++) {
        double north, east, down;

        // 第一帧的经纬度
        double lat_f = home_.lat / 10000000.0;
        double lon_f = home_.lon / 10000000.0;
        double alt_f = home_.h / 1000.0;
        GeoPoint_AR corner_curr = corners[i];
        // latLonToNED(目标点, 参考点) → 返回目标点相对于参考点的 NED 坐标
        // 将第一帧的点相对于当前帧参考点的NED坐标
        latLonToNED( lat_f, lon_f, alt_f,corner_curr.lat, corner_curr.lon, corner_curr.h,
                     north, east, down);

        Vector3d curr_NED_point(north, east, down);
        Vector3d body_point;
        body_point = R_n_b.transpose() * curr_NED_point;


//        Eigen::Matrix3d R_cam2car;

//        // Yaw = 0.686°, Pitch = 44.0°, Roll = 1.059°
//        R_cam2car(0, 0) = 7.1928833075242502e-01;
//        R_cam2car(0, 1) = 8.6826622437599264e-04;
//        R_cam2car(0, 2) = 6.9487900725514605e-01;
//
//        R_cam2car(1, 0) = 8.6169976722245209e-03;
//        R_cam2car(1, 1) = 9.9991844624366866e-01;
//        R_cam2car(1, 2) = -1.1116244439169641e-02;
//
//        R_cam2car(2, 0) = -6.9465837045899736e-01;
//        R_cam2car(2, 1) = 1.3296412122606821e-02;
//        R_cam2car(2, 2) = 7.1921639726266012e-01;
        Eigen::Matrix3d R_b_c = R_cam2car.transpose(); // body -> cam
        // 平移外参不再写死, 由 initparms() 从外参文件的 t_n_b 键读入(一一对应, 不做符号转换)。
        // T_cam2car 是相机光心在机体系下的位置, xyz 含义: 前后, 左右, 上下。
        // body_point 是目标相对机体原点的坐标, 减去相机位置即得目标相对相机光心的坐标。
        Eigen::Vector3d point_cam = R_b_c * (body_point - T_cam2car);

//        double xn = point_cam(0) / point_cam(2);
//        double yn = point_cam(1) / point_cam(2);
//        double tan_half_fov_x = std::tan(fov_x / 2.0);
//        double tan_half_fov_y = std::tan(fov_y / 2.0);
//
//
//        if (xn > tan_half_fov_x || yn > tan_half_fov_y)
//        {
//            out_pixel_points.emplace_back(-1.f, -1.f);
//            continue;
//        }
        double x = point_cam(0);
        double y = point_cam(1);
        double z = point_cam(2);


// 计算归一化半径 r
        double r_sq = (x*x + y*y) / (z*z);


// 假设你的图像尺寸是 width, height
        double max_rx = std::max(Kmat_.at<float>(0, 2), imgw - Kmat_.at<float>(0, 2)) / Kmat_.at<float>(0, 0);
        double max_ry = std::max(Kmat_.at<float>(1, 2), imgh - Kmat_.at<float>(1, 2)) / Kmat_.at<float>(1, 1);

        // 计算归一化半径平方的阈值
        // 加上 30% 的余量，保证边缘点也能投影但过滤掉极远点
        double r2_threshold = (max_rx * max_rx + max_ry * max_ry) * 1;
        std::cout<<r_sq<<"    "<<r2_threshold<<std::endl;

// 设定一个阈值（例如 r_sq > 4，对应角度约 63度）
        if (r_sq > r2_threshold) {
            // 该点在视野外，直接跳过，不调用 projectPoints
            out_pixel_points.emplace_back(-1.f, -1.f);
            continue;
        }


        std::cout << "point_cam:\n" << point_cam << std::endl;
        if (point_cam(2) <= 0){
            out_pixel_points.emplace_back(-1.0f, -1.0f);
            continue;
        }
        //------------鱼眼相机----
        std::vector<cv::Point3f> objectPoints;
        objectPoints.emplace_back(
                static_cast<float>(point_cam(0)),
                static_cast<float>(point_cam(1)),
                static_cast<float>(point_cam(2))
        );

//        objectPoints.emplace_back(
//                static_cast<float>(0),
//                static_cast<float>(0),
//                static_cast<float>(2)
//        );

        cv::Mat rvec = cv::Mat::zeros(3, 1, CV_64F);
        cv::Mat tvec = cv::Mat::zeros(3, 1, CV_64F);
        std::vector<cv::Point2f> imagePoints;


        cv::fisheye::projectPoints(
                objectPoints,
                imagePoints,
                rvec,
                tvec,
                Kmat_,
                D_
        );

//        cv::projectPoints(
//                objectPoints,
//                rvec,
//                tvec,
//                Kmat_,      // 内参矩阵
//                D_,       // 畸变系数（对于普通相机，通常使用k1,k2,p1,p2,k3）
//        imagePoints
//        );

        // ---------- 5. 保存结果 ----------
        out_pixel_points.push_back(imagePoints[0]);

//        std::cout << "原始图像像素点 = "
//                  << imagePoints[0] << std::endl;

        std::cout << "NED: " << north << ", " << east << ", " << down << std::endl;
        std::cout << "body: " << body_point.transpose() << std::endl;
        std::cout << "cam: " << point_cam.transpose() << std::endl;
        std::cout << "pixel: " << imagePoints[0] << std::endl;


    }





    return 1;
}


void AR2DK_track::latLonToNED(double lat, double lon, double alt,
                 double ref_lat, double ref_lon, double ref_alt,
                 double& north, double& east, double& down) {
    // 将角度转换为弧度
    const double ref_lat_rad = ref_lat * M_PI / 180.0;
    const double ref_lon_rad = ref_lon * M_PI / 180.0;
    const double lat_rad = lat * M_PI / 180.0;
    const double lon_rad = lon * M_PI / 180.0;

    // 计算参考点卯酉圈曲率半径
    const double Rn_ref = WGS84_A / sqrt(1 - WGS84_E_SQ * pow(sin(ref_lat_rad), 2));

    // 经纬度差 (弧度)
    const double delta_lat = lat_rad - ref_lat_rad;
    const double delta_lon = lon_rad - ref_lon_rad;

    // 计算北向分量 (精确到毫米级)
    north = delta_lat * (WGS84_A * (1 - WGS84_E_SQ)) /
            pow(1 - WGS84_E_SQ * pow(sin(ref_lat_rad), 2), 1.5);

    // 计算东向分量
    east = delta_lon * Rn_ref * cos(ref_lat_rad);

    // 计算地向分量 (高度差向下为负)
    down = -(alt - ref_alt);

}






bool AR2DK_track::track(const cv::Mat& prev_frame,
                  const std::vector<cv::Point2f>& prev_pts,
                  const cv::Mat& current_frame,
                  std::vector<cv::Point2f>& tracked_point)
{
    using clock = std::chrono::high_resolution_clock;
    const auto t0 = clock::now();

    tracked_point.assign(prev_pts.size(), cv::Point2f(-1.f, -1.f));
    if (prev_pts.empty()) {
        return false;
    }

    const auto t1 = clock::now();
    ensureGray(prev_frame, prev_gray_);
    const auto t2 = clock::now();
    ensureGray(current_frame, curr_gray_);
    const auto t3 = clock::now();

    valid_prev_pts_cache_.clear();
    valid_indices_cache_.clear();
    valid_prev_pts_cache_.reserve(prev_pts.size());
    valid_indices_cache_.reserve(prev_pts.size());

    const float max_x = static_cast<float>(prev_gray_.cols - 1);
    const float max_y = static_cast<float>(prev_gray_.rows - 1);
    for (size_t i = 0; i < prev_pts.size(); ++i) {
        const cv::Point2f& pt = prev_pts[i];
        if (pt.x < 0.f || pt.y < 0.f || pt.x > max_x || pt.y > max_y) {
            continue;
        }
        valid_prev_pts_cache_.push_back(pt);
        valid_indices_cache_.push_back(static_cast<int>(i));
    }

    if (valid_prev_pts_cache_.empty()) {
        return false;
    }

    cv::Rect roi = computeTrackingRoi(valid_prev_pts_cache_, prev_gray_.size(), roi_padding_);
    const double roi_ratio = static_cast<double>(roi.area()) /
                             static_cast<double>(prev_gray_.cols * prev_gray_.rows);
    if (roi_ratio > roi_full_frame_ratio_threshold_) {
        roi = cv::Rect(0, 0, prev_gray_.cols, prev_gray_.rows);
    }

    const cv::Mat prev_roi = prev_gray_(roi);
    const cv::Mat curr_roi = curr_gray_(roi);
    const cv::Point2f roi_offset(static_cast<float>(roi.x), static_cast<float>(roi.y));

    valid_next_pts_cache_.resize(valid_prev_pts_cache_.size());
    for (size_t i = 0; i < valid_prev_pts_cache_.size(); ++i) {
        valid_next_pts_cache_[i] = valid_prev_pts_cache_[i] - roi_offset;
    }

    next_pts_cache_.resize(valid_prev_pts_cache_.size());
    status_cache_.resize(valid_prev_pts_cache_.size());
    err_cache_.resize(valid_prev_pts_cache_.size());

    const int prev_levels = cv::buildOpticalFlowPyramid(
            prev_roi, prev_pyramid_, backward_win_size_, backward_max_level_);
    const int curr_levels = cv::buildOpticalFlowPyramid(
            curr_roi, curr_pyramid_, backward_win_size_, backward_max_level_);
    const auto t4 = clock::now();

    const int forward_levels = std::min(forward_max_level_, std::min(prev_levels, curr_levels));
    const int backward_levels = std::min(backward_max_level_, std::min(prev_levels, curr_levels));

    cv::calcOpticalFlowPyrLK(
            prev_pyramid_, curr_pyramid_, valid_next_pts_cache_, next_pts_cache_,
            status_cache_, err_cache_, forward_win_size_, forward_levels, term_criteria_);
    const auto t5 = clock::now();

    valid_next_pts_cache_.clear();
    forward_success_indices_cache_.clear();
    valid_next_pts_cache_.reserve(next_pts_cache_.size());
    forward_success_indices_cache_.reserve(next_pts_cache_.size());

    const float curr_max_x = static_cast<float>(curr_roi.cols - 1);
    const float curr_max_y = static_cast<float>(curr_roi.rows - 1);
    for (size_t i = 0; i < next_pts_cache_.size(); ++i) {
        if (status_cache_[i] == 0) {
            continue;
        }

        const cv::Point2f& pt = next_pts_cache_[i];
        if (pt.x < 0.f || pt.y < 0.f || pt.x > curr_max_x || pt.y > curr_max_y) {
            continue;
        }

        valid_next_pts_cache_.push_back(pt);
        forward_success_indices_cache_.push_back(static_cast<int>(i));
    }

    if (valid_next_pts_cache_.empty()) {
        return false;
    }

    valid_back_pts_cache_.resize(valid_next_pts_cache_.size());
    back_status_cache_.resize(valid_next_pts_cache_.size());
    back_err_cache_.resize(valid_next_pts_cache_.size());

    cv::calcOpticalFlowPyrLK(
            curr_pyramid_, prev_pyramid_, valid_next_pts_cache_, valid_back_pts_cache_,
            back_status_cache_, back_err_cache_, backward_win_size_, backward_levels, term_criteria_);
    const auto t6 = clock::now();

    int success_count = 0;
    for (size_t j = 0; j < valid_next_pts_cache_.size(); ++j) {
        if (back_status_cache_[j] == 0) {
            continue;
        }

        const int compact_index = forward_success_indices_cache_[j];
        const cv::Point2f prev_pt_local = valid_prev_pts_cache_[compact_index] - roi_offset;
        const cv::Point2f& back_pt_local = valid_back_pts_cache_[j];
        const float dx = prev_pt_local.x - back_pt_local.x;
        const float dy = prev_pt_local.y - back_pt_local.y;
        const float fb_err_sq = dx * dx + dy * dy;
        if (fb_err_sq > fb_thresh_sq_) {
            continue;
        }

        tracked_point[valid_indices_cache_[compact_index]] = valid_next_pts_cache_[j] + roi_offset;
        ++success_count;
    }
    const auto t7 = clock::now();

    const auto us = [](clock::time_point a, clock::time_point b) {
        return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
    };


    return success_count > 0;
}

