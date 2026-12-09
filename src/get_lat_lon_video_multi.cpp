#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <array>
#include <list>
#include <map>
#include <memory>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <Eigen/Dense>
#include <opencv2/calib3d.hpp>
#include "corner.h"
#include "common.h"
#include "AR2DK.h"

using namespace std;
using namespace cv;
using namespace Eigen;

// ============================================================================
// 基于 get_lat_lon_video_1.cpp 修改：支持同时可视化【多个经纬高点】
// 思路：复用已标定好的 AR2DK（内参/外参/畸变/投影模型都一致），
//       每个目标点对应一个 AR2DK 对象，新接口一次返回中心和四角共5点，
//       再把所有点用不同颜色 + 编号画到同一帧上。
// ============================================================================

/**
 * @brief 检查文件是否存在
 */
bool fileExists(const string& filename) {
    ifstream file(filename);
    return file.good();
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
            if (columnIndex < (int)columns.size()) {
                columnData.push_back(columns[columnIndex]);
            }
        }
        file.close();
    }
    return columnData;
}

// 按列名从 CSV 读取时间戳，不使用 video/SEI 解析值。
std::vector<long long> loadTimestampColumn(
        const std::string& filename, const std::string& timestamp_column) {
    std::vector<long long> records;
    std::ifstream file(filename);
    if (!file) return records;

    std::string line;
    if (!std::getline(file, line)) return records;
    const std::vector<std::string> header = split(line, ',');

    auto columnIndex = [&header](const std::string& name) -> int {
        for (size_t i = 0; i < header.size(); ++i) {
            std::string value = header[i];
            // 兼容 UTF-8 BOM。
            if (i == 0 && value.size() >= 3 &&
                static_cast<unsigned char>(value[0]) == 0xEF &&
                static_cast<unsigned char>(value[1]) == 0xBB &&
                static_cast<unsigned char>(value[2]) == 0xBF) {
                value.erase(0, 3);
            }
            if (value == name) return static_cast<int>(i);
        }
        return -1;
    };

    const int timestamp_col = columnIndex(timestamp_column);
    if (timestamp_col < 0) return records;

    while (std::getline(file, line)) {
        const std::vector<std::string> columns = split(line, ',');
        if (timestamp_col >= static_cast<int>(columns.size())) continue;
        try {
            records.push_back(std::stoll(columns[timestamp_col]));
        } catch (const std::exception&) {
            continue;
        }
    }

    std::sort(records.begin(), records.end());
    records.erase(std::unique(records.begin(), records.end()), records.end());
    return records;
}

const long long* findNearestTimestamp(
        const std::vector<long long>& records, long long image_timestamp_ms) {
    if (records.empty()) return nullptr;
    auto it = std::lower_bound(records.begin(), records.end(), image_timestamp_ms);
    if (it == records.begin()) return &(*it);
    if (it == records.end()) return &records.back();
    const long long& before = *(it - 1);
    // 与 H265TimestampExtractionNearest.py 一致：等距时选更早的一条。
    return (image_timestamp_ms - before <= *it - image_timestamp_ms)
        ? &before : &(*it);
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

// 为第 idx 个点生成一个区分度高的颜色（BGR）
cv::Scalar colorForIndex(int idx) {
    static const cv::Scalar palette[] = {
        cv::Scalar(0,   0,   255),   // 红
        cv::Scalar(0,   255, 0),     // 绿
        cv::Scalar(255, 0,   0),     // 蓝
        cv::Scalar(0,   255, 255),   // 黄
        cv::Scalar(255, 0,   255),   // 品红
        cv::Scalar(255, 255, 0),     // 青
        cv::Scalar(0,   128, 255),   // 橙
        cv::Scalar(128, 0,   255),   // 玫红
        cv::Scalar(0,   200, 128),   // 草绿
        cv::Scalar(200, 128, 0),     // 钢蓝
    };
    const int n = sizeof(palette) / sizeof(palette[0]);
    return palette[idx % n];
}

// 将 RGBA 图标透视贴到地面四边形。dst 固定为西北、东北、东南、西南。
bool overlayPerspectiveIcon(cv::Mat& image, const cv::Mat& icon_rgba,
                            const std::array<cv::Point2f, 4>& dst) {
    if (image.empty() || icon_rgba.empty() || icon_rgba.channels() != 4) return false;
    for (const cv::Point2f& p : dst) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
    }

    std::vector<cv::Point2f> polygon(dst.begin(), dst.end());
    if (std::abs(cv::contourArea(polygon)) < 2.0) return false;

    cv::Rect bounds = cv::boundingRect(polygon) & cv::Rect(0, 0, image.cols, image.rows);
    if (bounds.empty()) return false;

    const std::array<cv::Point2f, 4> src = {{
        cv::Point2f(0.f, 0.f),
        cv::Point2f(static_cast<float>(icon_rgba.cols - 1), 0.f),
        cv::Point2f(static_cast<float>(icon_rgba.cols - 1),
                    static_cast<float>(icon_rgba.rows - 1)),
        cv::Point2f(0.f, static_cast<float>(icon_rgba.rows - 1))
    }};
    std::array<cv::Point2f, 4> local_dst = dst;
    for (cv::Point2f& p : local_dst) {
        p.x -= static_cast<float>(bounds.x);
        p.y -= static_cast<float>(bounds.y);
    }

    cv::Mat transform = cv::getPerspectiveTransform(src.data(), local_dst.data());
    cv::Mat warped(bounds.height, bounds.width, CV_8UC4, cv::Scalar(0, 0, 0, 0));
    cv::warpPerspective(icon_rgba, warped, transform, warped.size(),
                        cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0, 0));

    if (std::getenv("AR_DEBUG_QUAD")) {
        std::vector<cv::Mat> channels;
        cv::split(warped, channels);
        cout << "warp bounds=" << bounds << " alpha_nonzero="
             << cv::countNonZero(channels[3]) << endl;
    }

    cv::Mat image_roi = image(bounds);
    for (int y = 0; y < warped.rows; ++y) {
        const cv::Vec4b* src_row = warped.ptr<cv::Vec4b>(y);
        cv::Vec3b* dst_row = image_roi.ptr<cv::Vec3b>(y);
        for (int x = 0; x < warped.cols; ++x) {
            const int alpha = src_row[x][3];
            if (alpha == 0) continue;
            const int inverse_alpha = 255 - alpha;
            for (int c = 0; c < 3; ++c) {
                dst_row[x][c] = static_cast<uchar>(
                    (src_row[x][c] * alpha + dst_row[x][c] * inverse_alpha + 127) / 255);
            }
        }
    }
    return true;
}

// 在 HOME 点周围构造一个同高度的水平正方形，并投影其四个角和中心。
// 因为四角都在地面平面上，侧视时贴图会自然压扁，而不会立起来。
bool projectGroundQuad(AR2DK& ar2Dk, const imu_information_AR& imu,
                       double side_length_m,
                       cv::Point2f& center,
                       std::array<cv::Point2f, 4>& quad) {
    std::vector<cv::Point2f> pixels;
    if (!ar2Dk.get_lat_lon_4points(imu, side_length_m, pixels) || pixels.size() != 5) {
        return false;
    }
    for (size_t i = 0; i < quad.size(); ++i) {
        quad[i] = pixels[i];
        if (!std::isfinite(quad[i].x) || !std::isfinite(quad[i].y) ||
            (quad[i].x == -1.f && quad[i].y == -1.f)) return false;
    }
    center = pixels[4];
    if (!std::isfinite(center.x) || !std::isfinite(center.y) ||
        (center.x == -1.f && center.y == -1.f)) return false;
    return true;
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
    cout << "=== get_lat_lon 多点可视化 ===" << endl;
    std::ofstream file("output_multi.txt");
    double distance_m = 1.5;
    double time_all = 0;

    // ---------------- 路径配置（按需修改） ----------------
    std::string csv_path     = "/media/huidacv02/data1/AR/20261119/AR_1/frame_timestamp_map_74ms.csv";
    std::string dataset_dir  = "/media/huidacv02/data1/AR/20261119/AR_1/img";
    std::string imu_csv_path =
        "/media/huidacv02/data1/AR/20261119/AR_1/"
        "54070749-541603a6-1794991665-md_outlog/uavimu_168.csv";
    std::string visualar_csv_path =
        "/media/huidacv02/data1/AR/20261119/AR_1/"
        "54070749-541603a6-1794991665-md_outlog/visualar_179.csv";
    std::string home_icon_path = "/media/huidacv02/data1/AR/icon_home_2d.png";
    // 必须小于 get_lat_lon 内部的 1.5 m 参考距离，否则近距离时
    // 地面四边形会跨过相机，角点落到相机后方而无法绘制。
    double home_icon_ground_size_m = 1.0;  // 图标在地面上的边长（米），对应飞机约 1m x 1m
    try {
        if (const char* value = std::getenv("AR_ICON_SIZE_M")) {
            home_icon_ground_size_m = std::stod(value);
            if (!std::isfinite(home_icon_ground_size_m) || home_icon_ground_size_m <= 0.0) {
                throw std::invalid_argument("AR_ICON_SIZE_M 必须是正数");
            }
        }
    } catch (const std::exception& e) {
        cerr << "图标地面尺寸参数无效: " << e.what() << endl;
        return 1;
    }
    cout << "HOME图标地面尺寸: " << home_icon_ground_size_m << "m x "
         << home_icon_ground_size_m << "m" << endl;
    // 默认使用新四角点接口显示地面透视图标。
    // 设置 AR_USE_4POINT_ICON=0 可切回原 get_lat_lon() 圆点显示。
    const bool use_four_point_icon = []() {
        const char* value = std::getenv("AR_USE_4POINT_ICON");
        return !value || std::string(value) != "0";
    }();
    cout << "投影模式: "
         << (use_four_point_icon ? "新四角点接口+地面图标" : "原get_lat_lon接口+圆点")
         << endl;
    std::string output_video_path = "./test_multi_1119.mp4";
    std::string img_path     = "/media/huidacv02/data1/AR/result/test_multi_1119/";  // 单帧结果输出目录（需已存在）
    double fps = 30;

    // ---------------- 多个目标经纬高点（按需增删） ----------------
    // 格式：lat(度*1e7), lon(度*1e7), alt(米*1000)
    // 用 Point3i 存：x=lat, y=lon, z=alt
    std::vector<cv::Point3i> target_points = {
        // 示例：0616 home 点
        // cv::Point3i(312941888, 1210265296, 3400),
        // cv::Point3i(312939560, 1210264864, 3400),
        // cv::Point3i(312940039, 1210265615, 3400),
        // cv::Point3i(312940087, 1210266229, 3400),
        // cv::Point3i(312941081, 1210266088, 3400),
        // cv::Point3i(312941885, 1210265293, 3200),
        //
        // cv::Point3i(312942597, 1210264869, 4000),
        // cv::Point3i(312944414, 1210268207, 4000),
        // cv::Point3i(312942511, 1210266020, 4000),
        // cv::Point3i(312944936, 1210264866, 3670),
        // cv::Point3i(312959435, 1210262323, 3670),
        // cv::Point3i(312957731, 1210263155, 3670),
        // 0722 home
        // cv::Point3i(312942856, 1210265482, 3600),
        // // 0723 home
        // cv::Point3i(312942628, 1210265078, 3600),

        // // 0724 home
        // cv::Point3i(312942465, 1210265387, 3600),
        // cv::Point3i(312942718, 1210265460, 3600),

        //0728 home
           // cv::Point3i(312942496, 1210265314, 3600),
        //0805 home
           // cv::Point3i(312940744, 1210258807, 4583),
        //0806 home
           // cv::Point3i(312943189, 1210265608, 2206),


        // 0822 home
            // cv::Point3i(311961453, 1212598883, 4104),
        //0918  home
            // cv::Point3i(312942768, 1210265499, 4444),

        //1113  home
        cv::Point3i(312937607, 1210265742, 4468),
        cv::Point3i(312937260, 1210265523, 3818),
        cv::Point3i(312939184, 1210266040, 3872),
        cv::Point3i(312937607, 1210265742, 4468),
        cv::Point3i(312937260, 1210265524, 3804),

        //1119 home
        cv::Point3i(312940402, 1210265543, 3945),
        cv::Point3i(312938547, 1210266168, 3827),
        // 在此继续添加更多点，例如：
        // cv::Point3i(312943280, 1210266547, 4121),
        // cv::Point3i(312945245, 1210264790, 4310),
    };

    if (target_points.empty()) {
        cerr << "错误：未配置任何目标点 target_points" << endl;
        return 1;
    }
    cout << "共配置 " << target_points.size() << " 个目标点" << endl;

    // ---------------- 读取 CSV ----------------
    cout << "读取CSV文件: " << csv_path << endl;
    if (!fileExists(csv_path)) {
        cerr << "错误：CSV文件不存在: " << csv_path << endl;
        return 1;
    }
    std::vector<std::string> test_lat        = getColumnDataFromCSV(csv_path, 2);
    std::vector<std::string> test_lon        = getColumnDataFromCSV(csv_path, 3);
    std::vector<std::string> test_alt        = getColumnDataFromCSV(csv_path, 4);
    std::vector<std::string> test_roll       = getColumnDataFromCSV(csv_path, 5);
    std::vector<std::string> test_pitch      = getColumnDataFromCSV(csv_path, 6);
    std::vector<std::string> test_yaw        = getColumnDataFromCSV(csv_path, 7);
    std::vector<std::string> test_image_name = getColumnDataFromCSV(csv_path, 26);

    if (test_lat.size() < 2) {
        cerr << "错误：CSV数据不足" << endl;
        return 1;
    }
    cout << "CSV中共有 " << test_lat.size() << " 行（含表头）" << endl;

    // 复现 test_90_with_pixel_0918.csv 的原始链路：
    // 图片时间 -> 最近 168.utctime (imu_utctime_interp)
    //            -> 与 179.timestamp 精确相等时才认为有 AR。
    const std::vector<long long> imu_timestamps =
        loadTimestampColumn(imu_csv_path, "utctime");
    const std::vector<long long> visualar_timestamps =
        loadTimestampColumn(visualar_csv_path, "timestamp");
    if (imu_timestamps.empty()) {
        cerr << "警告：无法从 uavimu_168.csv 读取 utctime: "
             << imu_csv_path << endl;
    }
    if (visualar_timestamps.empty()) {
        cerr << "警告：无法从 visualar_179.csv 读取 timestamp: "
             << visualar_csv_path << endl;
    }
    cout << "读取到 " << imu_timestamps.size() << " 条 168.utctime，"
         << visualar_timestamps.size() << " 条 179.timestamp" << endl;

    const cv::Mat home_icon = cv::imread(home_icon_path, cv::IMREAD_UNCHANGED);
    if (home_icon.empty() || home_icon.channels() != 4) {
        cerr << "错误：HOME 图标不存在或不是 RGBA PNG: " << home_icon_path << endl;
        return 1;
    }

    // ---------------- 每个目标点创建一个 AR2DK 对象 ----------------
    // 每个对象在构造时保存自己的 home_，与原单点接口的使用方式完全一致。
    std::vector<std::unique_ptr<AR2DK>> ar_objects;
    ar_objects.reserve(target_points.size());
    // ar2Dk.initparms("/media/huidacv02/data1/AR/shoudong.yaml",
    //                 "/media/huidacv02/data1/AR/20260116/eyefish.yaml");
    // ar2Dk.initparms("/media/huidacv02/data1/drone_mono/20260317/shoudong.yaml", "/media/huidacv02/data1/AR/20260116/eyefish.yaml");
    // ar2Dk.initparms("/media/huidacv02/data1/drone_mono/20260317/shoudong.yaml", "/media/huidacv02/data1/AR/20260611/AR_1/53740913_intrinsics.yaml");
    // ar2Dk.initparms("/media/huidacv02/data1/AR/shoudong_0618.yaml", "/media/huidacv02/data1/AR/20260116/eyefish.yaml");
    // 用已烤入统一补偿(pitch+1.57,yaw+2.15,roll+1.65)的外参; 0722+0723全24点<=7px
    // ar2Dk.initparms("/media/huidacv02/data1/biaodingban/20260710/shoudong_calibrated_comp.yaml", "/media/huidacv02/data1/AR/20260116/eyefish.yaml");
    for (const cv::Point3i& target : target_points) {
        std::unique_ptr<AR2DK> ar2Dk(new AR2DK(target.x, target.y, target.z));
        ar2Dk->initparms("/home/huidacv02/ljl/code/AR_Refineextrinsic/data/0728/extrinsic_refined_from_example.yaml",
                        "/media/huidacv02/data1/AR/20260116/eyefish.yaml");
        // 补偿已固化进 yaml, 此处不再叠加
        ar2Dk->updateOffsetAngle(0, 0, 0);
        ar_objects.push_back(std::move(ar2Dk));
    }

    // ---------------- 视频写入器 ----------------
    VideoWriter video_writer;
    bool video_initialized = false;
    int frame_width = 0, frame_height = 0, frame_count = 0;

    // 本地快速预览：默认行为仍从0开始处理4000行；可通过环境变量跳到指定帧。
    size_t start_index = 0;
    size_t max_frames = 4000;
    try {
        if (const char* value = std::getenv("AR_START_INDEX")) {
            start_index = static_cast<size_t>(std::stoull(value));
        }
        if (const char* value = std::getenv("AR_MAX_FRAMES")) {
            max_frames = static_cast<size_t>(std::stoull(value));
        }
    } catch (const std::exception& e) {
        cerr << "预览范围参数无效: " << e.what() << endl;
        return 1;
    }
    const size_t end_index = std::min(test_lat.size(), start_index + max_frames);
    cout << "处理CSV索引范围: [" << start_index << ", " << end_index << ")" << endl;

    for (size_t i = start_index; i < end_index; i++) {
        cout << "\n处理第 " << (i + 1) << " 行（索引 " << i << "）..." << endl;

        // 构建图片路径
        string image_name = removeSpaces(test_image_name[i]);
        image_name.erase(std::remove(image_name.begin(), image_name.end(), '\n'), image_name.end());
        image_name.erase(std::remove(image_name.begin(), image_name.end(), '\r'), image_name.end());
        long long image_timestamp_ms = 0;
        try {
            image_timestamp_ms = std::stoll(image_name);
        } catch (const std::exception& e) {
            cerr << "无法解析图片时间戳: " << image_name << " " << e.what() << endl;
        }
        const long long* matched_imu_timestamp =
            findNearestTimestamp(imu_timestamps, image_timestamp_ms);
        const long long ar_match_dt_ms = matched_imu_timestamp
            ? std::llabs(*matched_imu_timestamp - image_timestamp_ms)
            : -1;
        const bool has_visualar_exact_match = matched_imu_timestamp &&
            std::binary_search(visualar_timestamps.begin(),
                               visualar_timestamps.end(),
                               *matched_imu_timestamp);
        const long long ar_timestamp_ms =
            matched_imu_timestamp ? *matched_imu_timestamp : 0;
        string imagePath = dataset_dir;
        if (imagePath.back() != '/') imagePath += "/";
        imagePath += image_name + ".jpg";

        cv::Mat img = cv::imread(imagePath);
        // img = crop(img);
        if (img.empty()) {
            cerr << "无法读取图片: " << imagePath << endl;
            continue;
        }

        if (!video_initialized) {
            frame_width = img.cols;
            frame_height = img.rows;
            int fourcc = VideoWriter::fourcc('m', 'p', '4', 'v');
            video_writer.open(output_video_path, fourcc, fps, Size(frame_width, frame_height), true);
            if (!video_writer.isOpened()) {
                fourcc = VideoWriter::fourcc('X', 'V', 'I', 'D');
                video_writer.open(output_video_path, fourcc, fps, Size(frame_width, frame_height), true);
                if (!video_writer.isOpened()) {
                    cerr << "错误：无法创建视频文件" << endl;
                    return 1;
                }
            }
            video_initialized = true;
            cout << "视频写入器初始化: " << frame_width << "x" << frame_height << endl;
        }

        // 当前帧 IMU
        imu_information_AR current_imu;
        try {
            current_imu.lat   = std::stoi(test_lat[i]);
            current_imu.lon   = std::stoi(test_lon[i]);
            current_imu.alt   = std::stoi(test_alt[i]);
            current_imu.roll  = std::stof(test_roll[i]);
            current_imu.pitch = std::stof(test_pitch[i]);
            current_imu.yaw   = std::stof(test_yaw[i]);
            current_imu.isFirst = false;
            current_imu.fixtype = 3;
        } catch (const std::exception& e) {
            cerr << "解析CSV数据错误: " << e.what() << " 索引: " << i << endl;
            continue;
        }

        // ---------------- 对每个目标点投影 ----------------
        auto start = std::chrono::high_resolution_clock::now();
        std::vector<cv::Point2f> projected(target_points.size(), cv::Point2f(-1.f, -1.f));
        std::vector<std::array<cv::Point2f, 4>> ground_quads(target_points.size());
        std::vector<bool> ground_quad_valid(target_points.size(), false);
        for (size_t k = 0; k < target_points.size(); k++) {
            if (use_four_point_icon) {
                ground_quad_valid[k] = projectGroundQuad(
                    *ar_objects[k], current_imu, home_icon_ground_size_m,
                    projected[k], ground_quads[k]);
            } else {
                std::vector<cv::Point2f> legacy_pixels;
                if (ar_objects[k]->get_lat_lon(current_imu, distance_m, legacy_pixels) &&
                    !legacy_pixels.empty()) {
                    projected[k] = legacy_pixels[0];
                }
            }
            if (std::getenv("AR_DEBUG_QUAD")) {
                std::vector<cv::Point2f> debug_polygon(ground_quads[k].begin(), ground_quads[k].end());
                cout << "P" << k << " center=" << projected[k]
                     << " quad_valid=" << ground_quad_valid[k]
                     << " area=" << std::abs(cv::contourArea(debug_polygon));
                for (size_t q = 0; q < ground_quads[k].size(); ++q) {
                    cout << " q" << q << "=" << ground_quads[k][q];
                }
                cout << endl;
            }
        }
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        time_all += duration.count();

        // ---------------- 绘制 ----------------
        cv::Mat img_draw = img.clone();
        int points_in_image = 0, points_out_image = 0;
        for (size_t k = 0; k < projected.size(); k++) {
            cv::Point2f pt = projected[k];
            cv::Scalar col = colorForIndex((int)k);
            const auto isInImage = [&img](const cv::Point2f& p) {
                return p.x >= 0 && p.x < img.cols && p.y >= 0 && p.y < img.rows;
            };
            const bool center_in_image = isInImage(pt);
            bool any_corner_in_image = false;
            if (ground_quad_valid[k]) {
                for (const cv::Point2f& corner : ground_quads[k]) {
                    any_corner_in_image = any_corner_in_image || isInImage(corner);
                }
            }
            const bool target_in_image = ground_quad_valid[k] ? any_corner_in_image : center_in_image;

            if (target_in_image) {
                const bool icon_drawn = ground_quad_valid[k] &&
                    overlayPerspectiveIcon(img_draw, home_icon, ground_quads[k]);
                if (std::getenv("AR_DEBUG_QUAD")) {
                    cout << "P" << k << " icon_drawn=" << icon_drawn << endl;
                }
                // 正常情况用 HOME 图标替代原来的圆点；只有透视贴图失败时才回退画点。
                if (!icon_drawn && center_in_image) {
                    cv::circle(img_draw, pt, 4, col, -1);
                    cv::circle(img_draw, pt, 12, cv::Scalar(255, 255, 255), 2);
                    cv::circle(img_draw, pt, 16, col, 2);
                }
                if (center_in_image) {
                    std::string label = cv::format("P%zu (%d,%d)", k, cvRound(pt.x), cvRound(pt.y));
                    cv::putText(img_draw, label, cv::Point(cvRound(pt.x) + 18, cvRound(pt.y) - 18),
                                cv::FONT_HERSHEY_SIMPLEX, 0.7, col, 2);
                }
                points_in_image++;
            } else {
                points_out_image++;
            }
        }

        // 文本信息
        std::string gps  = "GPS:" + test_lat[i] + "  " + test_lon[i] + " " + test_alt[i];
        std::string pose = "pose:" + test_roll[i] + "  " + test_pitch[i] + " " + test_yaw[i];
        cv::putText(img_draw, gps,  cv::Point(500, 30),  cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0,0,255), 2);
        cv::putText(img_draw, pose, cv::Point(500, 60),  cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0,0,255), 2);
        const std::string image_timestamp_text =
            "image_timestamp_ms:" + image_name;
        const std::string ar_timestamp_text = matched_imu_timestamp
            ? "ar_timestamp_ms:" + std::to_string(ar_timestamp_ms) +
              "  ar_dt_ms:" + std::to_string(ar_match_dt_ms) +
              "  179_exact:" + (has_visualar_exact_match ? "YES" : "NO")
            : "ar_timestamp_ms:N/A";
        cv::putText(img_draw, image_timestamp_text, cv::Point(500, 100),
                    cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0,0,255), 2);
        cv::putText(img_draw, ar_timestamp_text, cv::Point(500, 140),
                    cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0,0,255), 2);

        if (points_out_image > 0) {
            string out_text = "OUT: " + std::to_string(points_out_image) + "/" + std::to_string((int)projected.size());
            cv::Size ts = cv::getTextSize(out_text, cv::FONT_HERSHEY_SIMPLEX, 2, 3, nullptr);
            cv::rectangle(img_draw, cv::Point(5, 5), cv::Point(15 + ts.width, 60), cv::Scalar(255,255,255), -1);
            cv::putText(img_draw, out_text, cv::Point(10, 50), cv::FONT_HERSHEY_SIMPLEX, 2, cv::Scalar(0,0,255), 3);
        }
        file << image_name
             << " ar_timestamp_ms="
             << (matched_imu_timestamp ? std::to_string(ar_timestamp_ms) : "N/A")
             << " visualar_179_exact="
             << (has_visualar_exact_match ? "YES" : "NO")
             << " in=" << points_in_image << " out=" << points_out_image << std::endl;
        cout << "范围内: " << points_in_image << " 个，范围外: " << points_out_image << " 个" << endl;

        if (img_draw.cols != frame_width || img_draw.rows != frame_height) {
            cv::resize(img_draw, img_draw, Size(frame_width, frame_height));
        }
        video_writer.write(img_draw);
        cv::imwrite(img_path + image_name + ".jpg", img_draw);
        frame_count++;
        cv::imshow("multi", img_draw);
        cv::waitKey(1);
    }

    if (video_writer.isOpened()) {
        video_writer.release();
        cout << "\n视频保存完成！共写入 " << frame_count << " 帧 -> " << output_video_path << endl;
    }
    if (frame_count > 0)
        cout << "平均每帧耗时(所有点)： " << time_all / frame_count << " 毫秒" << endl;
    return 0;
}
