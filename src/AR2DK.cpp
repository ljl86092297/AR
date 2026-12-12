//
// Created by EDY on 2026/1/14.
//
#include "AR2DK.h"

void AR2DK::ensureGray(const cv::Mat& frame, cv::Mat& gray_buffer)
{
    if (frame.channels() == 1) {
        gray_buffer = frame;
        return;
    }

    cv::cvtColor(frame, gray_buffer, cv::COLOR_BGR2GRAY);
}

cv::Rect AR2DK::computeTrackingRoi(const std::vector<cv::Point2f>& points,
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

AR2DK::AR2DK(double lat, double lon, double h)
{
    home_.lat = lat;
    home_.lon = lon;
    home_.h = h;

}



void AR2DK::updateOffsetAngle(double pitch_angle, double yaw_angle, double roll_angle)
{
    // 与 227 交付库保持相同的 Z-Y-X 欧拉角分解和偏移语义。
    Eigen::Vector3d euler_angles = R_cam2car.eulerAngles(2, 1, 0);
    float pitch = euler_angles[1] * RAD_TO_DEG;
    pitch += pitch_angle;
    euler_angles[1] = pitch / RAD_TO_DEG;

    float yaw = euler_angles[0] * RAD_TO_DEG;
    yaw += yaw_angle;
    euler_angles[0] = yaw / RAD_TO_DEG;

    float roll = euler_angles[2] * RAD_TO_DEG;
    roll += roll_angle;
    euler_angles[2] = roll / RAD_TO_DEG;

    const double yaw_rad = euler_angles[0];
    const double pitch_rad_new = euler_angles[1];
    const double roll_rad = euler_angles[2];

    R_cam2car = Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d::UnitZ()) *
                 Eigen::AngleAxisd(pitch_rad_new, Eigen::Vector3d::UnitY()) *
                 Eigen::AngleAxisd(roll_rad, Eigen::Vector3d::UnitX());
}


void AR2DK::sethome(double lat, double lon, double h) {
    home_.lat = lat;
    home_.lon = lon;
    home_.h = h;
}
void AR2DK::trim(std::string& s) {
    if (s.empty()) return;
    s.erase(0, s.find_first_not_of(" \t\n\r"));
    s.erase(s.find_last_not_of(" \t\n\r") + 1);
}

void AR2DK::parsecamereyaml(const std::string filepath)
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



void AR2DK::initparms(const std::string slam_imu_carlib, const std::string intrinsicspath)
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
    if (!loaded_t.empty() && loaded_t.total() == 3) {
        loaded_t.convertTo(loaded_t, CV_64F);
        T_cam2car << loaded_t.at<double>(0), loaded_t.at<double>(1), loaded_t.at<double>(2);
    }
    fs.release();
    parsecamereyaml(intrinsicspath);

}




int AR2DK::get_lat_lon(const imu_information_AR& in_IMUcurrent,double distance_m,vector<Point2f>& out_pixel_points)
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

    // 与 227 最新 libget_lat_lon_demo.so 保持一致：
    // out_pixel_points[0] = 当前 HOME 点，out_pixel_points[1] = distance_m 边界点。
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
        // 平移使用 initparms() 从当前外参文件 t_n_b 读入的 T_cam2car。
        // 当前值 [0.4721, 0.0004, -0.1639] 与原硬编码
        // body_point + [-0.4721, -0.0004, 0.1639] 数学上完全等价。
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

        // 只保留相机前方(z>0, 即与光轴夹角 theta<90°)的点。
        // 关键: cv::fisheye::projectPoints 内部用 atan(r)(r=sqrt((x/z)^2+(y/z)^2)),
        //   对 z<=0(theta>=90°) 的点会把它"折叠"镜像到错误像素 -> 就是边缘跳点。
        //   所以 z<=0 必须一律丢弃, 保证绝不产生错误点(等价于你原来的 z<0 处理)。
        // 同时去掉了原来针孔 tan^2 (r_sq>r2_threshold) 的过度剔除:
        //   那条会在 theta≈63.7° 就砍掉鱼眼外圈, 让点在右侧提前消失。
        //   现在点能一直正确显示到 theta 接近 90°(z→0), 且外圈不会出错。
        if (z <= 0) {
            out_pixel_points.emplace_back(-1.f, -1.f);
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

        // ---------- 5. 保存结果 ----------
        out_pixel_points.push_back(imagePoints[0]);

//        std::cout << "原始图像像素点 = "
//                  << imagePoints[0] << std::endl;

    }





    return 1;
}

int AR2DK::get_lat_lon_4points(const imu_information_AR& imu,
                                 double side_length_m,
                                 vector<Point2f>& out_pixel_points)
{
    // 返回值始终保持固定顺序：Center、NW、NE、SE、SW。
    out_pixel_points.assign(5, Point2f(-1.f, -1.f));
    if (!std::isfinite(side_length_m) || side_length_m <= 0.0 ||
        !std::isfinite(imu.roll) || !std::isfinite(imu.pitch) || !std::isfinite(imu.yaw) ||
        !std::isfinite(home_.lat) || !std::isfinite(home_.lon) || !std::isfinite(home_.h) ||
        Kmat_.empty() || Kmat_.rows != 3 || Kmat_.cols != 3 || D_.empty()) return 0;

    const double roll = imu.roll * M_PI / 180.0;
    const double pitch = imu.pitch * M_PI / 180.0;
    const double yaw = imu.yaw * M_PI / 180.0;
    Eigen::Matrix3d R_n_b;
    R_n_b << cos(yaw) * cos(pitch),
        cos(yaw) * sin(roll) * sin(pitch) - cos(roll) * sin(yaw),
        sin(yaw) * sin(roll) + cos(yaw) * cos(roll) * sin(pitch),
        cos(pitch) * sin(yaw),
        cos(yaw) * cos(roll) + sin(yaw) * sin(roll) * sin(pitch),
        cos(roll) * sin(yaw) * sin(pitch) - cos(yaw) * sin(roll),
        -sin(pitch), cos(pitch) * sin(roll), cos(roll) * cos(pitch);

    const double center_lat = home_.lat / 1e7;
    const double center_lon = home_.lon / 1e7;
    const double center_alt = home_.h / 1000.0;
    const double half_m = side_length_m * 0.5;
    const double delta_lat = half_m / 111320.0;
    const double lon_scale = 111320.0 *
        std::max(0.01, std::cos(center_lat * M_PI / 180.0));
    const double delta_lon = half_m / lon_scale;

    // Center、NW、NE、SE、SW；所有点同高，因此贴图位于地面平面。
    const std::array<GeoPoint_AR, 5> targets = {{
        {center_lat,             center_lon,             center_alt},
        {center_lat + delta_lat, center_lon - delta_lon, center_alt},
        {center_lat + delta_lat, center_lon + delta_lon, center_alt},
        {center_lat - delta_lat, center_lon + delta_lon, center_alt},
        {center_lat - delta_lat, center_lon - delta_lon, center_alt}
    }};

    const double ref_lat = imu.lat / 1e7;
    const double ref_lon = imu.lon / 1e7;
    const double ref_alt = imu.alt / 1000.0;
    const Eigen::Matrix3d R_b_c = R_cam2car.transpose();
    vector<Point3f> camera_points;
    vector<size_t> valid_indices;
    camera_points.reserve(targets.size());
    valid_indices.reserve(targets.size());

    for (size_t i = 0; i < targets.size(); ++i) {
        double north, east, down;
        latLonToNED(targets[i].lat, targets[i].lon, targets[i].h,
                    ref_lat, ref_lon, ref_alt, north, east, down);
        const Vector3d ned(north, east, down);
        const Vector3d body = R_n_b.transpose() * ned;
        const Vector3d camera = R_b_c * (body - T_cam2car);
        if (!camera.allFinite() || camera(2) <= 1e-9) continue;
        camera_points.emplace_back(static_cast<float>(camera(0)),
                                   static_cast<float>(camera(1)),
                                   static_cast<float>(camera(2)));
        valid_indices.push_back(i);
    }

    if (camera_points.empty()) return 1;
    vector<Point2f> projected;
    const Mat rvec = Mat::zeros(3, 1, CV_64F);
    const Mat tvec = Mat::zeros(3, 1, CV_64F);
    try {
        fisheye::projectPoints(camera_points, projected, rvec, tvec, Kmat_, D_);
    } catch (const cv::Exception& e) {
        std::cerr << "get_lat_lon_4points 投影失败: " << e.what() << std::endl;
        return 0;
    }
    for (size_t i = 0; i < projected.size(); ++i) {
        const Point2f& pixel = projected[i];
        if (std::isfinite(pixel.x) && std::isfinite(pixel.y) &&
            pixel.x >= 0.f && pixel.x < imgw &&
            pixel.y >= 0.f && pixel.y < imgh) {
            out_pixel_points[valid_indices[i]] = pixel;
        }
    }
    return 1;
}


void AR2DK::latLonToNED(double lat, double lon, double alt,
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






bool AR2DK::track(const cv::Mat& prev_frame,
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

