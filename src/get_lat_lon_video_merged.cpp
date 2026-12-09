#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <list>
#include <map>
#include <cmath>
#include <algorithm>
#include <cerrno>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <Eigen/Dense>
#include <opencv2/calib3d.hpp>
#include "corner.h"
#include "common.h"
#include "AR2DK.h"
//#include "Timer.cpp"
using namespace std;
using namespace cv;
using namespace Eigen;


/**
 * @brief 将经纬度转换为局部NED坐标系（基于WGS84椭球模型）
 * @param lat      目标点纬度 (度)
 * @param lon      目标点经度 (度)
 * @param alt      目标点高度 (米)
 * @param ref_lat  参考点纬度 (度)
 * @param ref_lon  参考点经度 (度)
 * @param ref_alt  参考点高度 (米)
 * @param[out] north 北向坐标 (米)
 * @param[out] east  东向坐标 (米)
 * @param[out] down  地向坐标 (米)
 * latLonToNED(目标点, 参考点) → 返回目标点相对于参考点的 NED 坐标。
 */
void latLonToNED(double lat, double lon, double alt,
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



/**
 * @brief 检查文件是否存在
 * @param filename 文件路径
 * @return 存在返回true，不存在返回false
 */
bool fileExists(const string& filename) {
    ifstream file(filename);
    return file.good();
}

bool ensureDirExists(const std::string& path) {
    struct stat info {};
    if (stat(path.c_str(), &info) == 0) {
        return S_ISDIR(info.st_mode);
    }
    if (mkdir(path.c_str(), 0777) == 0) {
        return true;
    }
    return errno == EEXIST;
}

/**
 * @brief 从CSV文件加载经纬度数据
 * @param filename CSV文件路径
 * @param lat_lon 输出的经纬度点列表
 * @param skip_header 是否跳过第一行（表头），默认true
 * @return 成功返回0，失败返回1
 */
int loadLatLonFromCSV(const string& filename, vector<Point3i>& lat_lon, bool skip_header = true) {
    // 检查文件是否存在
    if (!fileExists(filename)) {
        cerr << "错误：文件不存在: " << filename << endl;
        cerr << "请检查文件路径是否正确" << endl;
        return 1;
    }
    
    ifstream csv_data(filename, ios::in);
    if (!csv_data.is_open()) {
        cerr << "错误：无法打开文件: " << filename << endl;
        cerr << "请检查文件权限或路径是否正确" << endl;
        return 1;
    }

    string line;
    istringstream sin_len;
    string word;
    bool is_first_line = true;
    
    while (getline(csv_data, line)) {
        // 跳过表头
        if (skip_header && is_first_line) {
            is_first_line = false;
            continue;
        }
        
        sin_len.clear();
        sin_len.str(line);
        long lat = 0, lon = 0, alt = 0;
        int n = 0;
        bool has_data = false;

        while (getline(sin_len, word, ',')) {
            try {
                // CSV格式：uptime,utctime,lat,lon,alt,roll,pitch,yaw,...
                // 所以 lat 是第3列（索引2），lon 是第4列（索引3），alt 是第5列（索引4）
                if (n == 2) {
                    lat = stol(word);
                    has_data = true;
                } else if (n == 3) {
                    lon = stol(word);
                } else if (n == 4) {
                    alt = stoi(word);
                }
            } catch (const exception& e) {
                // 忽略转换错误，继续处理下一行
                has_data = false;
                break;
            }
            n++;
        }

        // 只有当成功解析了所有三个值时才添加
        if (has_data && n >= 5) {
            Point3i crop_p(lat, lon, alt);
            lat_lon.push_back(crop_p);
        }
    }
    
    csv_data.close();
    return 0;
}

/**
 * @brief 获取经纬度导航线数据
 * @param in_IMUfirst IMU信息
 * @param lat_lon 经纬度点列表（输入/输出，用于缓存）
 * @param out_nav_line_data 输出的导航线数据
 * @param out_filter_points 输出的过滤点（当前未使用）
 * @param out_pixel_points 输出的二维像素坐标
 * @return 成功返回1
 * 
 */


int get_lat_lon(const imu_information_AR& in_IMUcurrent,
    const vector<Point3i>& first_frame_lat_lon,
    list<Point3i>& out_nav_line_data,
    vector<Point3f>& out_filter_points,
    vector<Point2f>& out_pixel_points,
    double distance_m) {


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
    GeoPoint_AR radius1 = moveAlongYaw(ref_lat, ref_lon, ref_alt, std::fmod((in_IMUcurrent.yaw - 90.0f), 360.0), distance_m);
    GeoPoint_AR radius2 = moveAlongYaw(ref_lat, ref_lon, ref_alt, std::fmod((in_IMUcurrent.yaw + 90.0f), 360.0), distance_m);
    GeoPoint_AR radius3 = moveAlongYaw(ref_lat, ref_lon, ref_alt, std::fmod((in_IMUcurrent.yaw - 180.0f), 360.0), distance_m);

    corners.push_back(GeoPoint_AR{ref_lat, ref_lon,ref_alt});
    corners.push_back(radius);
    corners.push_back(radius1);
    corners.push_back(radius2);
    corners.push_back(radius3);
    // 将第一帧的经纬度点转化到当前帧的无人机坐标系下，然后投影到图片
    for (size_t i = 0; i < corners.size(); i++) {
        double north, east, down;

        // 第一帧的经纬度
        double lat_f = ((double)first_frame_lat_lon[0].x) / 10000000.0;
        double lon_f = ((double)first_frame_lat_lon[0].y) / 10000000.0;
        double alt_f = ((double)first_frame_lat_lon[0].z) / 1000.0;
        GeoPoint_AR corner_curr = corners[i];
        // latLonToNED(目标点, 参考点) → 返回目标点相对于参考点的 NED 坐标
        // 将第一帧的点相对于当前帧参考点的NED坐标
        latLonToNED( lat_f, lon_f, alt_f,corner_curr.lat, corner_curr.lon, corner_curr.h,
                    north, east, down);

        Vector3d curr_NED_point(north, east, down);
        Vector3d body_point;
        body_point = R_n_b.transpose() * curr_NED_point;


//        // 无人机坐标系转相机坐标系
//        Eigen::Matrix3d R_cam2car;
//        R_cam2car(0, 0) = 6.8632927222194318e-01;
//        R_cam2car(0, 1) = 1.4648920012008764e-03;
//        R_cam2car(0, 2) = 7.2728947756909190e-01;
//        R_cam2car(1, 0) = 8.2216792062564416e-03;
//        R_cam2car(1, 1) = 9.9991844624366866e-01;
//        R_cam2car(1, 2) = -9.7726584242415586e-03;
//        R_cam2car(2, 0) = -7.2724448026941202e-01;
//        R_cam2car(2, 1) = 1.2686802318642266e-02;
//        R_cam2car(2, 2) = 6.8626125561960771e-01;


        Eigen::Matrix3d R_cam2car;

        // Yaw = 0.686°, Pitch = 44.0°, Roll = 1.059°
        R_cam2car(0, 0) = 7.1928833075242502e-01;
        R_cam2car(0, 1) = 8.6826622437599264e-04;
        R_cam2car(0, 2) = 6.9487900725514605e-01;

        R_cam2car(1, 0) = 8.6169976722245209e-03;
        R_cam2car(1, 1) = 9.9991844624366866e-01;
        R_cam2car(1, 2) = -1.1116244439169641e-02;

        R_cam2car(2, 0) = -6.9465837045899736e-01;
        R_cam2car(2, 1) = 1.3296412122606821e-02;
        R_cam2car(2, 2) = 7.1921639726266012e-01;
        Eigen::Matrix3d R_b_c = R_cam2car.transpose(); // body -> cam
//        Eigen::Vector3d T_b_c(0.15, 0.0, -0.2);
        Eigen::Vector3d T_b_c(0.15,0.1,0.15);

        Eigen::Vector3d point_cam = R_b_c * (body_point + T_b_c);

        if (point_cam(2) <= 0){
            out_pixel_points.emplace_back(-1.0f, -1.0f);
            continue;
        }

        // // 相机坐标系下的 3D 点
        // std::vector<cv::Point3f> objectPoints;
        // objectPoints.emplace_back(
        //     static_cast<float>(point_cam(0)),
        //     static_cast<float>(point_cam(1)),
        //     static_cast<float>(point_cam(2))
        // );
        
        // // 投影到像素坐标系
        // cv::Mat K = (cv::Mat_<double>(3, 3) <<
        //     771.99, 0.0, 657.31,
        //     0.0, 772.02, 479.53,
        //     0.0, 0.0, 1.0
        // );
        // // 畸变参数（用你真实标定值）
        // cv::Mat distCoeffs = (cv::Mat_<double>(1, 5) <<
        //     -0.32494, 0.12246, 0, 0, -0.02236
        // );
        // // 因为点已经在相机坐标系
        // cv::Mat rvec = cv::Mat::zeros(3, 1, CV_64F);
        // cv::Mat tvec = cv::Mat::zeros(3, 1, CV_64F);

        // std::vector<cv::Point2f> imagePoints;

        // cv::projectPoints(
        //     objectPoints,
        //     rvec,
        //     tvec,
        //     K,
        //     distCoeffs,
        //     imagePoints
        // );
        //------------鱼眼相机----
        std::vector<cv::Point3f> objectPoints;
        objectPoints.emplace_back(
            static_cast<float>(point_cam(0)),
            static_cast<float>(point_cam(1)),
            static_cast<float>(point_cam(2))
        );
        
        // 投影到像素坐标系
        cv::Mat K = (cv::Mat_<double>(3, 3) <<
            7.67256397e+02, 0.00000000e+00, 1.34182306e+03,
            0.00000000e+00, 7.67321244e+02,7.69085916e+02,
            0.0, 0.0, 1.0
        );
        cv::Mat D = (cv::Mat_<double>(4, 1) <<
            -2.60655472e-02,
            2.63068296e-03,
            -8.62698459e-04,
            1.24626602e-05
        );
        cv::Mat rvec = cv::Mat::zeros(3, 1, CV_64F);
        cv::Mat tvec = cv::Mat::zeros(3, 1, CV_64F);
        std::vector<cv::Point2f> imagePoints;
        cv::fisheye::projectPoints(
            objectPoints,
            imagePoints,
            rvec,
            tvec,
            K,
            D
        );

        // ---------- 5. 保存结果 ----------
        out_pixel_points.push_back(imagePoints[0]);

        std::cout << "原始图像像素点 = "
                << imagePoints[0] << std::endl;
    }





    return 1;
}


// 辅助函数：分割字符串
std::vector<std::string> split(const std::string& s, char delimiter) {
    std::vector<std::string> tokens;
    std::string token;
    std::istringstream tokenStream(s);
    while (std::getline(tokenStream, token, delimiter)) {
        tokens.push_back(token);
    }
    return tokens;
}

// 辅助函数：从CSV文件读取指定列的数据
std::vector<std::string> getColumnDataFromCSV(const std::string& filename, int columnIndex) {
    std::vector<std::string> columnData;
    std::ifstream file(filename);
    if (file) {
        std::string line;
        while (std::getline(file, line)) {
            std::vector<std::string> columns = split(line, ',');
            if (columnIndex < columns.size()) {
                columnData.push_back(columns[columnIndex]);
            }
        }
        file.close();
    }
    return columnData;
}

// 辅助函数：移除字符串中的空格
std::string removeSpaces(const std::string& str) {
    std::string result;
    for (char ch : str) {
        if (ch != ' ') {
            result += ch;
        }
    }
    return result;
}

cv::Mat crop(cv::Mat frame)
{
    int inputWidth = frame.cols;
    int inputHeight = frame.rows;
    int targetWidth = 1320;
    int targetHeight = 960;
    // 计算裁剪区域的起始坐标（中心对称）
    int startX = (inputWidth - targetWidth) / 2;
    int startY = (inputHeight - targetHeight) / 2;

    // 确保裁剪区域在图像范围内
    startX = std::max(0, startX);
    startY = std::max(0, startY);

    // 调整目标尺寸以适应原图大小
    int actualWidth = std::min(targetWidth, inputWidth - startX);
    int actualHeight = std::min(targetHeight, inputHeight - startY);
    auto start = std::chrono::high_resolution_clock::now();

    // 执行裁剪
    cv::Mat cropped = frame(cv::Rect(startX, startY, actualWidth, actualHeight));
    return cropped;
}


int main() {
    cout << "=== get_lat_lon 视频生成演示 ===" << endl;
    std::ofstream file("output.txt");
    double alpha = 0.6;
    double time_all = 0;
    double distance_m = 1.5;
    // CSV文件路径和图片目录路径（请根据实际情况修改）
//    std::string csv_path = "/home/huidacv02/data/AR/20260207/img/matched_imu_image_data.csv";  // CSV文件，包含经纬度数据（格式：lat,lon,alt）
    std::string csv_path = "/media/huidacv02/data1/AR/20260611/AR_1/merged_ar_90.csv";  // CSV文件（merged_ar：lat,lon,alt,roll,pitch,yaw,angle_h,angle_v,imutime,imagetime）
//    std::string csv_path = "/home/huidacv02/data/AR/20260116/AR10_22/test105.csv";  // CSV文件，包含经纬度数据（格式：lat,lon,alt）
    std::string dataset_dir = "/media/huidacv02/data1/AR/20260611/AR_1/img_1/";  // 图片目录路径（merged_ar 的 imagetime 对应 img_1/<imagetime>.jpg）
//        std::string csv_path = "/work/data/ljl/data/temp//matched_imu_image_data.csv";  // CSV文件，包含经纬度数据（格式：lat,lon,alt）
//    std::string dataset_dir = "/work/data/ljl/data/temp/";  // 图片目录路径
    std::string output_video_path = "./test20260611_90_1.mp4";  // 输出视频路径
    std::string img_path = "/media/huidacv02/data1/AR/result/xx/";
    std::string output_csv_path = "/media/huidacv02/data1/AR/20260611/AR_1/test_90_with_pixel_0611.csv";  // 输出CSV路径（原数据+像素坐标）
    double fps = 30;  // 视频帧率

    if (!ensureDirExists(img_path)) {
        cerr << "错误：无法创建图片输出目录: " << img_path << endl;
        return 1;
    }

    // 读取原始CSV的所有原始行（保留完整内容，便于追加新列）
    std::vector<std::string> raw_csv_lines;
    {
        std::ifstream raw_in(csv_path);
        std::string raw_line;
        while (std::getline(raw_in, raw_line)) {
            if (!raw_line.empty() && raw_line.back() == '\r') raw_line.pop_back();
            raw_csv_lines.push_back(raw_line);
        }
    }

    // 打开输出CSV文件（流式写入：每处理一张图片就写入一行）
    std::ofstream csv_out(output_csv_path);
    if (!csv_out.is_open()) {
        cerr << "错误：无法写入新CSV文件: " << output_csv_path << endl;
        return 1;
    }
    // 写入表头（追加可变数量像素点列名，这里给出列含义说明）
    if (!raw_csv_lines.empty()) {
        csv_out << raw_csv_lines[0] << ",num_points,pixels(x;y;...)\n";
    }

    // 从CSV文件读取数据
    cout << "读取CSV文件: " << csv_path << endl;
    
    // 检查文件是否存在
    if (!fileExists(csv_path)) {
        cerr << "错误：CSV文件不存在: " << csv_path << endl;
        cerr << "当前工作目录可能需要调整，或者请使用绝对路径" << endl;
        return 1;
    }
    
    // 读取CSV中的所有数据（用于获取每一帧的IMU信息）
    // merged_ar.csv 列布局：lat(0),lon(1),alt(2),roll(3),pitch(4),yaw(5),angle_h(6),angle_v(7),imutime(8),imagetime(9)
    std::vector<std::string> test_lat = getColumnDataFromCSV(csv_path, 0);    // 第1列：纬度
    std::vector<std::string> test_lon = getColumnDataFromCSV(csv_path, 1);    // 第2列：经度
    std::vector<std::string> test_alt = getColumnDataFromCSV(csv_path, 2);    // 第3列：高度
    std::vector<std::string> test_roll = getColumnDataFromCSV(csv_path, 3);   // 第4列：roll
    std::vector<std::string> test_pitch = getColumnDataFromCSV(csv_path, 4);  // 第5列：pitch
    std::vector<std::string> test_yaw = getColumnDataFromCSV(csv_path, 5);    // 第6列：yaw
    std::vector<std::string> test_image_name = getColumnDataFromCSV(csv_path, 9);  // 第10列：imagetime = 图片文件名(img_1/<imagetime>.jpg)
    std::vector<std::string> test_visualar = getColumnDataFromCSV(csv_path, 8);    // 第9列：imutime（merged_ar 无 visualar_utctime，用 imutime 代替显示）

    // 读取 img_1 目录下所有 .jpg 文件名（即小图的时间戳），用于按时间戳查找最近的一张
    std::string img_list_dir = "/media/huidacv02/data1/AR/20260520/AR_2/img_1/";
    std::vector<long long> img_list_ts;
    {
        DIR* d = opendir(img_list_dir.c_str());
        if (d) {
            struct dirent* ent;
            while ((ent = readdir(d)) != nullptr) {
                std::string nm = ent->d_name;
                if (nm.size() < 5) continue;
                if (nm.substr(nm.size() - 4) != ".jpg") continue;
                try { img_list_ts.push_back(std::stoll(nm.substr(0, nm.size() - 4))); }
                catch (const std::exception&) { continue; }
            }
            closedir(d);
            std::sort(img_list_ts.begin(), img_list_ts.end());
        } else {
            cerr << "警告：无法打开 img_1 目录: " << img_list_dir << endl;
        }
    }
    cout << "img_1 目录文件数: " << img_list_ts.size() << endl;

    auto findNearestImgTs = [&](long long t) -> long long {
        if (img_list_ts.empty()) return -1;
        auto it = std::lower_bound(img_list_ts.begin(), img_list_ts.end(), t);
        if (it == img_list_ts.begin()) return *it;
        if (it == img_list_ts.end()) return img_list_ts.back();
        auto prev = it - 1;
        return (t - *prev <= *it - t) ? *prev : *it;
    };
    
    if (test_lat.empty() || test_lat.size() < 2) {
        cerr << "错误：CSV文件中数据不足，至少需要2行数据（第一行是表头，第二行是第一帧数据）" << endl;
        return 1;
    }

    // 定义固定的第一帧经纬度点（不从CSV读取）
    vector<Point3i> first_frame_lat_lon;
    // 固定的第一帧经纬度点（格式：lat,lon,alt，lat和lon是度*10000000，alt是米*1000）
    //302137687,1209481464,4878 这个对应的数据集是aerial跟aerial
    //这个视频打点是飞飞拿着遥控器，打点器没有高度，高度是拿的记录的imu第一个点的高度拼接的
    // int32_t first_lat = 302137687;   // 固定的纬度 (度 * 10000000)
    // int32_t first_lon = 1209481464;  // 固定的经度 (度 * 10000000)
    // int32_t first_alt = 4878;        // 固定的高度 (米 * 1000)
    // 313419705,1210368100,4789 这个对应的是154729wacm
    //这个是在空地上拿着遥控器的，打点器也是没有高度的，高度是拿的记录的imu第一个点的高度拼接的
//     int32_t first_lat = 313419705;   // 固定的纬度 (度 * 10000000)
//     int32_t first_lon = 1210368100;  // 固定的经度 (度 * 10000000)
//     int32_t first_alt = 4789;        // 固定的高度 (米 * 1000)
    // 313286349,1210414275,3752 这个对应的是160646aerial跟160646wcam
    //这个是版本没有办法打点，拿的最后落地的点作为home进行模拟的
//    int32_t first_lat = 313286349;   // 固定的纬度 (度 * 10000000)
//    int32_t first_lon = 1210414275;  // 固定的经度 (度 * 10000000)
//    int32_t first_alt =  3752;        // 固定的高度 (米 * 1000)//
//    int32_t first_lat = 31293983082;   // 固定的纬度 (度 * 10000000)
//    int32_t first_lon = 121026448473;  // 固定的经度 (度 * 10000000)
//20260116
//        int32_t first_lat = 312939842;   // 固定的纬度 (度 * 10000000)
//    int32_t first_lon = 1210264464;  // 固定的经度 (度 * 10000000)
////20260126
//        int32_t first_lat = 312940643.000000;   // 固定的纬度 (度 * 10000000)
//    int32_t first_lon = 1210265224.000000;  // 固定的经度 (度 * 10000000)
//        int32_t first_lat = 312940643.000000;   // 固定的纬度 (度 * 10000000)
//    int32_t first_lon = 1210265224.000000;  // 固定的经度 (度 * 10000000)
//            int32_t first_lat = 312938921.000000;   // 固定的纬度 (度 * 10000000)
//    int32_t first_lon = 1210265392.000000;  // 固定的经度 (度 * 10000000)
//20260128
//    int32_t first_lat = 312938927.000000;   // 固定的纬度 (度 * 10000000)
//    int32_t first_lon = 1210265393.000000;  // 固定的经度 (度 * 10000000)
//20260127
//        int32_t first_lat = 312940206.000000;   // 固定的纬度 (度 * 10000000)
//    int32_t first_lon = 1210264959.000000;  // 固定的经度 (度 * 10000000)

//20260207
//        int32_t first_lat = 312940752.000000;   // 固定的纬度 (度 * 10000000)
//    int32_t first_lon = 1210265737.000000;  // 固定的经度 (度 * 10000000)


//20260319
//        int32_t first_lat = 312939573.000000;   // 固定的纬度 (度 * 10000000)
//    int32_t first_lon = 1210266117.000000;  // 固定的经度 (度 * 10000000)
//    int32_t first_alt =  -1759;        // 固定的高度 (米 * 1000)


//20260320
    // int32_t first_lat = 312943323.000000;   // 固定的纬度 (度 * 10000000)
    // int32_t first_lon = 1210266890.000000;  // 固定的经度 (度 * 10000000)
    // int32_t first_alt =  4185;        // 固定的高度 (米 * 1000)

//20260323
    // int32_t first_lat = 312945245.000000;   // 固定的纬度 (度 * 10000000)
    // int32_t first_lon = 1210264790.000000;  // 固定的经度 (度 * 10000000)
    //
    // int32_t first_alt =  4310;        // 固定的高度 (米 * 1000)



    // //20260520
    // int32_t first_lat = 312921211.000000;   // 固定的纬度 (度 * 10000000)
    // int32_t first_lon = 1210240183.000000;  // 固定的经度 (度 * 10000000)
    //
    // int32_t first_alt =  20000;        // 固定的高度 (米 * 1000)
    //
    // //20260608
    // int32_t first_lat = 312943021.000000;   // 固定的纬度 (度 * 10000000)
    // int32_t first_lon = 1210265860.000000;  // 固定的经度 (度 * 10000000)
    // int32_t first_alt =  4195;        // 固定的高度 (米 * 1000)
    // //20260609
    // int32_t first_lat = 312943280.000000;   // 固定的纬度 (度 * 10000000)
    // int32_t first_lon = 1210266547.000000;  // 固定的经度 (度 * 10000000)
    // int32_t first_alt =  4121;        // 固定的高度 (米 * 1000)

    //20260611
    int32_t first_lat = 312943207.000000;   // 固定的纬度 (度 * 10000000)
    int32_t first_lon = 1210266504.000000;  // 固定的经度 (度 * 10000000)
    int32_t first_alt =  4132;        // 固定的高度 (米 * 1000)

    Point3i first_point(first_lat, first_lon, first_alt);
    first_frame_lat_lon.push_back(first_point);
    AR2DK ar2Dk(first_lat, first_lon, first_alt);
//    ar2Dk.initparms("/home/huidacv02/ljl/code/AR/IMU_SLAM_carlibration_shoudong.yaml", "/home/huidacv02/data/AR/20260116/AR10_8/53740600_intrinsics.yaml");
//    ar2Dk.initparms("/home/huidacv02/data/drone_mono/20251014/IMU_SLAM_carlibration_shoudong.yaml", "/home/huidacv02/data/AR/20260116/AR10_8/53740600_intrinsics.yaml");
    ar2Dk.initparms("/media/huidacv02/data1/AR/shoudong.yaml", "/media/huidacv02/data1/AR/20260116/eyefish.yaml");
    // ar2Dk.initparms("/media/huidacv02/data1/drone_mono/20260317/shoudong.yaml", "/media/huidacv02/data1/AR/20260116/eyefish.yaml");

    // ar2Dk.initparms("/media/huidacv02/data1/drone_mono/20260317/shoudong.yaml", "/media/huidacv02/data1/AR/20260116/eyefish.yaml");
//    ar2Dk.initparms("/media/huidacv02/data1/drone_mono/20251014/IMU_SLAM_carlibration_0204_1.yaml", "/media/huidacv02/data1/AR/20260323/intrinsics.txt");
    //pitch 正数是抬头   yaw 正数镜头向左转
//    ar2Dk.updateOffsetAngle(-0.5, -1,0); //20260323
    // ar2Dk.updateOffsetAngle(-1, 0,0);
    // ar2Dk.updateOffsetAngle(0, 0,0);
//    ar2Dk.updateOffsetAngle(-1.2, -1,0);
//    ar2Dk.updateOffsetAngle(-2.5, 2,0);

//    first_frame_lat_lon.push_back(first_point);
    cout << "固定第一帧经纬度点: lat=" << first_lat << ", lon=" << first_lon << ", alt=" << first_alt << endl;

    cout << "CSV中共有 " << test_lat.size() << " 帧数据（包含表头）" << endl;

    // 视频写入器（先初始化为空，等读取第一张图片后确定尺寸）
    VideoWriter video_writer;
    bool video_initialized = false;
    int frame_width = 0;
    int frame_height = 0;
    int frame_count = 0;

    // 处理每一帧数据（从第二帧开始，因为第一帧是参考帧）
    // 根据CSV中的图片名字来读取对应的图片
//    for (size_t i = 1; i < test_lat.size(); i++) {  // 从索引1开始，跳过表头
    cv::Mat prev_img;
    std::vector<cv::Point2f> prev_point;
    int track_count = 0;
    for (size_t i =0; i < test_lat.size(); i++) {  // 从索引1开始，跳过表头
        cout << "\n处理第 " << (i + 1) << " 帧（索引 " << i << "）..." << endl;
        
        // 根据CSV中的图片名字构建图片路径
        string image_name = test_image_name[i];
        // 移除可能的空格
        image_name = removeSpaces(image_name);
        
        // 构建完整的图片路径
        string imagePath = dataset_dir;
        // 确保路径以/结尾
        if (imagePath.back() != '/') {
            imagePath += "/";
        }
        image_name.erase(std::remove(image_name.begin(), image_name.end(), '\n'), image_name.end());
        image_name.erase(std::remove(image_name.begin(), image_name.end(), '\r'), image_name.end());
        imagePath = imagePath + image_name + ".jpg";
        
        cout << "图片名字: " << image_name << endl;
        cout << "图片路径: " << imagePath << endl;

        // 读取图片
        cv::Mat img = cv::imread(imagePath);
//        img = crop(img);



        if (img.empty()) {
            cerr << "无法读取图片: " << imagePath << endl;
            continue;
        }
        
        // 如果是第一张有效图片，初始化视频写入器
        if (!video_initialized) {
            frame_width = img.cols;
            frame_height = img.rows;
            // 使用MP4V编码器（需要确保系统支持）
            int fourcc = VideoWriter::fourcc('m', 'p', '4', 'v');
            video_writer.open(output_video_path, fourcc, fps, Size(frame_width, frame_height), true);
            if (!video_writer.isOpened()) {
                cerr << "错误：无法创建视频文件: " << output_video_path << endl;
                cerr << "尝试使用其他编码器..." << endl;
                // 尝试使用XVID编码器
                fourcc = VideoWriter::fourcc('X', 'V', 'I', 'D');
                video_writer.open(output_video_path, fourcc, fps, Size(frame_width, frame_height), true);
                if (!video_writer.isOpened()) {
                    cerr << "错误：无法创建视频文件，请检查编码器支持" << endl;
                    return 1;
                }
            }
            video_initialized = true;
            cout << "视频写入器初始化成功: " << frame_width << "x" << frame_height << ", FPS=" << fps << endl;
        }
        
        // 打印图片尺寸信息
        cout << "图片尺寸: 宽度=" << img.cols << ", 高度=" << img.rows << endl;

        // 创建当前帧的IMU信息（从CSV读取）
        imu_information_AR current_imu;
        try {
            // 使用CSV中对应帧的IMU数据（索引i，因为从索引1开始循环）
            current_imu.lat = std::stoi(test_lat[i]);
            current_imu.lon = std::stoi(test_lon[i]);
            current_imu.alt = std::stoi(test_alt[i]);
            current_imu.roll = std::stof(test_roll[i]);
            current_imu.pitch = std::stof(test_pitch[i]);
            current_imu.yaw = std::stof(test_yaw[i]);
            current_imu.isFirst = false;
            current_imu.fixtype = 4;
            current_imu.fixtype = 3;
        } catch (const std::exception& e) {
            cerr << "解析CSV数据错误: " << e.what() << " 索引: " << i << endl;
            continue;
        }

        // 输出容器
        list<Point3i> nav_line_data;
        vector<Point3f> filter_points;
        vector<Point2f> pixel_points;  // 二维像素坐标
        pixel_points.clear();

        // 使用当前帧的IMU信息和第一帧的经纬度点，调用 get_lat_lon 函数
        // 计算第一帧的点在当前帧图片上的投影
        cout << "调用 get_lat_lon 函数，计算第一帧的点在当前帧的投影..." << endl;
        auto start = std::chrono::high_resolution_clock::now();
        int result1 = ar2Dk.get_lat_lon(current_imu, distance_m, pixel_points);
//        std::vector<cv::Point2f> current_points;
//        std::cout<<track_count<<std::endl;
//        int interval = 10000;
//        Point2f pt = pixel_points[0];
//        if(pt.x >= 0 && pt.x < img.cols && pt.y >= 0 && pt.y < img.rows)
//        {
//            if(track_count % interval ==1)
//            {
//
//                bool track_flag = ar2Dk.track(prev_img,prev_point,img, current_points);
//                if(track_flag)
//                {
//                    pixel_points = current_points;
//                    prev_point = current_points;
//                }
//                else
//                {
//                    track_count =0;
//                    prev_point = pixel_points;
//                }
//            }
//            else if(track_count % interval !=0)
//            {
//                bool track_flag = ar2Dk.track(prev_img,prev_point,img, current_points);
//                if(track_flag)
//                {
//                    pixel_points = current_points;
//                    prev_point = current_points;
//                }
//                else
//                {
//                    track_count =0;
//                    prev_point = pixel_points;
//                }
//            }
//            else if(track_count == interval ||track_count == 0)
//            {
//                track_count = 0;
//
//                prev_point = pixel_points;
//            }
//            track_count += 1;
//        }
//        else
//        {
//            track_count = 0;
//        }


//        int result = get_lat_lon(current_imu, first_frame_lat_lon, nav_line_data, filter_points, pixel_points, 2);
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        std::cout << "执行时间: " << duration.count() << " 毫秒" << std::endl;
        time_all += duration.count();
        // 立即将本帧结果写入CSV（一张图片一次写入；一张图可能有多个像素点）
        if (i < raw_csv_lines.size()) {
            csv_out << raw_csv_lines[i] << "," << pixel_points.size();
            for (const auto& p : pixel_points) {
                csv_out << "," << p.x << "," << p.y;
            }
            csv_out << "\n";
            csv_out.flush();
        }

        if (result1 == 1) {
            cout << "函数执行成功！获得 " << pixel_points.size() << " 个像素点" << endl;

            // 在图片上绘制点
            cv::Mat img_draw = img.clone();
            int points_in_image = 0;
            int points_out_image = 0;
            
            size_t draw_count = std::min<size_t>(2, pixel_points.size());
            for (size_t j = 0; j < draw_count; j++) {
                Point2f pt = pixel_points[j];
//                Point2f pt1 = pixel_points[0];
                // 检查点是否在图片范围内
                if (pt.x >= 0 && pt.x < img.cols && pt.y >= 0 && pt.y < img.rows) {
                    // 点在图片范围内，绘制醒目的点
                    // 使用亮红色实心圆（BGR格式：0,0,255 = 红色）
                    cv::circle(img_draw, pt, 2, cv::Scalar(0, 0, 255), -1);  // 红色实心圆，半径12像素
                    // 添加白色边框，更醒目
                    cv::circle(img_draw, pt, 12, cv::Scalar(255, 255, 255), 2);  // 白色圆圈边框，线宽2
                    // 再添加一个更大的外圈，增强可见性
                    cv::circle(img_draw, pt, 16, cv::Scalar(0, 255, 255), 2);   // 黄色外圈，半径16，线宽2

//                    // 使用亮红色实心圆（BGR格式：0,0,255 = 红色）
//                    cv::circle(img_draw, pt1, 12, cv::Scalar(0, 255, 0), -1);  // 红色实心圆，半径12像素
//                    // 添加白色边框，更醒目
//                    cv::circle(img_draw, pt1, 12, cv::Scalar(255, 255, 255), 2);  // 白色圆圈边框，线宽2
//                    // 再添加一个更大的外圈，增强可见性
//                    cv::circle(img_draw, pt1, 16, cv::Scalar(0, 255, 255), 2);   // 黄色外圈，半径16，线宽2

                    points_in_image++;

                } else {
                    // 点不在图片范围内
                    points_out_image++;
                }
            }

            std::string gps = "GPS:" + test_lat[i] + "  "+ test_lon[i] + " " + test_alt[i];
            std::string pose = "pose:" + test_roll[i] + "  "+ test_pitch[i] + " " + test_yaw[i];


            // 设置字体参数
            int fontFace = cv::FONT_HERSHEY_SIMPLEX;
            double fontScale = 1;
            int thickness = 2;
            cv::Scalar color = cv::Scalar(0, 0, 255); // 白色

            // 第一行文本位置（GPS信息）
            cv::Point gpsPos(500, 30);  // 左上角开始，向下30像素
            cv::putText(img_draw, gps, gpsPos, fontFace, fontScale, color, thickness);

            // 第二行文本位置（姿态信息）
            cv::Point posePos(500, 60);  // 在第一行下方30像素
            cv::putText(img_draw, pose, posePos, fontFace, fontScale, color, thickness);

            // 三个时间戳：
            //   1) img_1/ 目录下离 visualar_utctime 最近的小图文件名（图片列表时间戳）
            //   2) image_filename 列（原始大图时间戳，即变量 image_name）
            //   3) visualar_utctime 列
            std::string visualar_str = (i < test_visualar.size()) ? test_visualar[i] : std::string("");
            long long visualar_ll = 0;
            try { if (!visualar_str.empty()) visualar_ll = std::stoll(visualar_str); }
            catch (const std::exception&) { visualar_ll = 0; }
            long long nearest_img_ts = (visualar_ll > 0) ? findNearestImgTs(visualar_ll) : -1;
            std::string img1_ts_str = (nearest_img_ts > 0) ? std::to_string(nearest_img_ts) : std::string("-");

            std::vector<std::string> ts_lines;
            ts_lines.push_back("img1_ts: "   + img1_ts_str);                                     // img_1 文件名
            ts_lines.push_back("big_img_ts: " + image_name);                                     // 大图时间戳 = image_filename
            ts_lines.push_back("visualar: "  + (visualar_str.empty() ? std::string("-") : visualar_str));

            {
                int ts_font = cv::FONT_HERSHEY_SIMPLEX;
                double ts_fs = fontScale;
                int ts_th = thickness;
                int line_h = 36;
                int base_x = 500, base_y = 100;
                int max_w = 0;
                std::vector<cv::Size> sizes;
                for (const std::string& s : ts_lines) {
                    cv::Size sz = cv::getTextSize(s, ts_font, ts_fs, ts_th, nullptr);
                    sizes.push_back(sz);
                    if (sz.width > max_w) max_w = sz.width;
                }
                int box_top = base_y - sizes[0].height - 6;
                int box_bot = base_y + (int)(ts_lines.size() - 1) * line_h + 8;
                cv::rectangle(img_draw,
                              cv::Point(base_x - 5, box_top),
                              cv::Point(base_x + max_w + 5, box_bot),
                              cv::Scalar(0, 0, 0), -1);
                for (size_t k = 0; k < ts_lines.size(); ++k) {
                    cv::putText(img_draw, ts_lines[k],
                                cv::Point(base_x, base_y + (int)k * line_h),
                                ts_font, ts_fs, cv::Scalar(0, 255, 255), ts_th);
                }
            }
//            if(points_out_image <1)
//            {
//                // 2. 转为 int 点（OpenCV fillPoly 需要）
//                std::vector<cv::Point> poly;
//                size_t n = std::min<size_t>(4, pixel_points.size());
//                poly = judge7correct(pixel_points, img.cols,img.rows);
//                if(poly.size()> 0)
//                {
//                    std::vector<std::vector<cv::Point>> polys = { poly };
//                    cv::Mat imgtemp = img_draw.clone();
//                    // 3. 填充绿色（BGR）
//                    cv::fillPoly(
//                            imgtemp,
//                            polys,
//                            cv::Scalar(0, 255, 0) // Green
//                    );
//
//                    // 4. alpha 融合
//                    cv::addWeighted(
//                            imgtemp, alpha,
//                            img_draw, 1.0 - alpha,
//                            0.0,
//                            img_draw
//                    );
//                }
//
//            }



            
            // 如果有点在图片范围外，在左上角绘制醒目的"out"标记
            if (points_out_image > 0) {
                // 绘制醒目的"out"文字（红色，大字体，粗线）
                string out_text = "OUT: " + std::to_string(points_out_image);
                int font_scale = 2;  // 字体大小
                int thickness = 3;   // 线宽
                // 添加白色背景框，让文字更醒目
                cv::Size text_size = cv::getTextSize(out_text, cv::FONT_HERSHEY_SIMPLEX, font_scale, thickness, nullptr);
                cv::rectangle(img_draw, cv::Point(5, 5), 
                             cv::Point(15 + text_size.width, 60), 
                             cv::Scalar(255, 255, 255), -1);  // 白色填充
                cv::putText(img_draw, out_text, cv::Point(10, 50), 
                           cv::FONT_HERSHEY_SIMPLEX, font_scale, cv::Scalar(0, 0, 255), thickness);
                cout << "有 " << points_out_image << " 个点在图片范围外，已标记'out'" << endl;
            }
            if(points_out_image > 0)
            {
                file << image_name << std::endl;

            }
            else
            {
                file << image_name <<" " << std::endl;
            }
            cout << "图片范围内: " << points_in_image << " 个点，范围外: " << points_out_image << " 个点" << endl;

            // 确保图片尺寸与视频尺寸一致（如果不一致则调整）
            if (img_draw.cols != frame_width || img_draw.rows != frame_height) {
                cv::resize(img_draw, img_draw, Size(frame_width, frame_height));
            }


            // 写入视频帧
            video_writer.write(img_draw);
            std::string resultname = img_path + image_name + ".jpg";
            bool save_ok = cv::imwrite(resultname, img_draw);
            if (!save_ok) {
                cerr << "错误：图片保存失败: " << resultname << endl;
            } else {
                cout << "图片已保存: " << resultname << endl;
            }
            frame_count++;
            cout << "已写入第 " << frame_count << " 帧到视频" << endl;
            cv::imshow("xx",img_draw);
            cv::waitKey(1);
        } else {
            cout << "函数执行失败，未保存绘制图！" << endl;
        }
        prev_img = img;

    }

    // 关闭新CSV文件
    if (csv_out.is_open()) {
        csv_out.close();
        cout << "\n新CSV文件保存到: " << output_csv_path << endl;
    }

    // 释放视频写入器
    if (video_writer.isOpened()) {
        video_writer.release();
        cout << "\n视频保存完成！共写入 " << frame_count << " 帧" << endl;
        cout << "视频文件保存到: " << output_video_path << endl;
    }

    cout << "\n处理完成！" << endl;
    std::cout<<"平均耗时： "<<time_all/test_lat.size()<<std::endl;
    return 0;
}

