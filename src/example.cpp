#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <list>
#include <map>
#include <cmath>
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <Eigen/Dense>
#include <opencv2/calib3d.hpp>
#include "corner.h"
#include "common.h"
#include "AR2DK_1.h"

using namespace std;
using namespace cv;
using namespace Eigen;




/**
 * @brief 检查文件是否存在
 * @param filename 文件路径
 * @return 存在返回true，不存在返回false
 */
bool fileExists(const string& filename) {
    ifstream file(filename);
    return file.good();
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

int main() {
    cout << "=== get_lat_lon 视频生成演示 ===" << endl;
    double distance_m = 2;
    // CSV文件路径和图片目录路径（请根据实际情况修改）
    std::string csv_path = "/home/huidacv02/data/AR/20260113/160646wcam/matched_imu_image_data.csv";  // CSV文件，包含经纬度数据（格式：lat,lon,alt）
    std::string dataset_dir = "/home/huidacv02/data/AR/20260113/160646wcam";  // 图片目录路径
    std::string output_video_path = "./test.mp4";  // 输出视频路径
    double fps = 30.0;  // 视频帧率

    // 从CSV文件读取数据
    cout << "读取CSV文件: " << csv_path << endl;
    //这个csv文件就是图片和imu信息匹配最近的，和之前航测方法一致
    // 检查文件是否存在
    if (!fileExists(csv_path)) {
        cerr << "错误：CSV文件不存在: " << csv_path << endl;
        cerr << "当前工作目录可能需要调整，或者请使用绝对路径" << endl;
        return 1;
    }
    // 读取CSV中的所有数据（用于获取每一帧的IMU信息）
    std::vector<std::string> test_lat = getColumnDataFromCSV(csv_path, 2);    // 第3列：纬度
    std::vector<std::string> test_lon = getColumnDataFromCSV(csv_path, 3);    // 第4列：经度
    std::vector<std::string> test_alt = getColumnDataFromCSV(csv_path, 4);    // 第5列：高度
    std::vector<std::string> test_roll = getColumnDataFromCSV(csv_path, 5);   // 第6列：roll
    std::vector<std::string> test_pitch = getColumnDataFromCSV(csv_path, 6);  // 第7列：pitch
    std::vector<std::string> test_yaw = getColumnDataFromCSV(csv_path, 7);    // 第8列：yaw
    std::vector<std::string> test_image_name = getColumnDataFromCSV(csv_path, 25);  // 第26列：图片名字

    if (test_lat.empty() || test_lat.size() < 2) {
        cerr << "错误：CSV文件中数据不足，至少需要2行数据（第一行是表头，第二行是第一帧数据）" << endl;
        return 1;
    }

    //这个是版本没有办法打点，拿的最后落地的点作为home进行模拟的
    int32_t first_lat = 313286349;   // 固定的纬度 (度 * 10000000)
    int32_t first_lon = 1210414275;  // 固定的经度 (度 * 10000000)
    int32_t first_alt =  3752;        // 固定的高度 (米 * 1000)
    AR2DK_1 ar2Dk(first_lat, first_lon, first_alt);
    ar2Dk.initparms("/home/huidacv02/ljl/code/AR/IMU_SLAM_carlibration_shoudong.yaml", "/home/huidacv02/ljl/code/AR/intrinsics.txt");

    // 根据CSV中的图片名字来读取对应的图片
    for (size_t i = 1; i < test_lat.size(); i++) {  // 从索引1开始，跳过表头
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
        // 读取图片
        cv::Mat img = cv::imread(imagePath);
        if (img.empty()) {
            cerr << "无法读取图片: " << imagePath << endl;
            continue;
        }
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
        } catch (const std::exception& e) {
            cerr << "解析CSV数据错误: " << e.what() << " 索引: " << i << endl;
            continue;
        }

        // 输出容器
        vector<Point2f> pixel_points;  // 二维像素坐标
        pixel_points.clear();

        // 计算第一帧的点在当前帧图片上的投影
        cout << "调用 get_lat_lon 函数，计算第一帧的点在当前帧的投影..." << endl;
        int result1 = ar2Dk.get_lat_lon(current_imu, distance_m, pixel_points);

        if (result1 == 1) {
            Point2f pt = pixel_points[1];
            Point2f pt1 = pixel_points[0];
            std::cout<<"点在画面内"<<std::endl;
            }
        else
        {
            std::cout<<"点不在画面内"<<std::endl;
        }

    }


    return 0;
}

