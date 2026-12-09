//
// Created by lijinlei on 2026/4/16.
//
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <list>
#include <map>
#include <string>
#include <algorithm>
#include <sys/stat.h>
#include <sys/types.h>
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/video/tracking.hpp>
#include "corner.h"
#include "common.h"
#include "AR2DK_1.h"
#include <chrono>
#include <iostream>
using namespace std;
using namespace cv;

bool fileExists(const string& filename) {
    ifstream file(filename);
    return file.good();
}

static void ensureDir(const string& dir) {
    struct stat st;
    if (stat(dir.c_str(), &st) != 0) {
        mkdir(dir.c_str(), 0755);
    }
}

static vector<string> split(const string& s, char delimiter) {
    vector<string> tokens;
    string token;
    istringstream tokenStream(s);
    while (getline(tokenStream, token, delimiter)) {
        tokens.push_back(token);
    }
    return tokens;
}

struct ARItem {
    int ar_type = 0;
    int draw_type = 0;
    float center_x = 0.0f;
    float center_y = 0.0f;
    float border_x = 0.0f;
    float border_y = 0.0f;
};

/**
 * @brief 读取 yaokongqi.csv（parse_h265_sei_ar 的输出）
 *
 * 按 sys_ms 聚合为 { sys_ms -> [AR 项...] }。
 * 空记录（ar_num == 0）也会插入空 vector，以便遍历图片时保留该帧。
 */
int loadARFromCSV(const string& filename,
                  map<long long, vector<ARItem>>& sei_to_items) {
    if (!fileExists(filename)) {
        cerr << "错误：CSV 文件不存在: " << filename << endl;
        return 1;
    }
    ifstream csv_data(filename, ios::in);
    if (!csv_data.is_open()) {
        cerr << "错误：无法打开文件: " << filename << endl;
        return 1;
    }

    string line;
    bool is_first_line = true;
    while (getline(csv_data, line)) {
        if (is_first_line) { is_first_line = false; continue; }
        if (line.empty()) continue;

        vector<string> cols = split(line, ',');
        if (cols.size() < 11) continue;

        try {
            long long sys_ms = stoll(cols[2]);
            int ar_num       = stoi(cols[3]);
            int item_index   = stoi(cols[4]);

            if (sei_to_items.find(sys_ms) == sei_to_items.end()) {
                sei_to_items[sys_ms] = vector<ARItem>();
            }

            if (ar_num == 0 || item_index < 0) continue;
            if (cols[7].empty() || cols[8].empty()) continue;

            ARItem item;
            item.ar_type   = cols[5].empty() ? 0 : stoi(cols[5]);
            item.draw_type = cols[6].empty() ? 0 : stoi(cols[6]);
            item.center_x  = stof(cols[7]);
            item.center_y  = stof(cols[8]);
            item.border_x  = cols[9].empty()  ? 0.0f : stof(cols[9]);
            item.border_y  = cols[10].empty() ? 0.0f : stof(cols[10]);
            sei_to_items[sys_ms].push_back(item);
        } catch (const exception&) {
            continue;
        }
    }
    csv_data.close();
    return 0;
}

int main() {
    cout << "=== 从 CSV 读取像素点并生成视频 + 保存绘制图片 ===" << endl;

    // 输入/输出路径
    string csv_path          = "/work/data/ljl/data/AR/yaokongqi.csv";
    string dataset_dir       = "/work/data/ljl/data/AR//img_1";
    string output_image_dir  = "/work/data/ljl/data/AR//test_0410";
    string output_video_path = "./test.mp4";
    double fps               = 30.0;

    // 确保输出图片目录存在
    ensureDir(output_image_dir);

    // 读取 CSV 聚合
    map<long long, vector<ARItem>> sei_to_items;
    if (loadARFromCSV(csv_path, sei_to_items) != 0) return 1;
    cout << "CSV 中唯一 sys_ms 数量: " << sei_to_items.size() << endl;

    VideoWriter video_writer;
    bool video_initialized = false;
    int frame_width = 0, frame_height = 0;
    int frame_count = 0;

    // ====== 光流追踪相关状态（与原 get_lat_lon_video.cpp 对齐） ======
    // 仅把 AR2DK 当做 track() 的载体使用：构造所需的 first_lat/lon/alt 为占位值。
    AR2DK_1 ar2Dk(0, 0, 0);
    ar2Dk.initparms("/work/data/ljl/data/AR/shoudong.yaml",
                    "/work/data/ljl/data/AR/eyefish.yaml");
    ar2Dk.updateOffsetAngle(-1, 0, 0);

    cv::Mat prev_img;
    std::vector<cv::Point2f> prev_point;
    int track_count = 0;
    int interval = 10000;

    for (const auto& kv : sei_to_items) {
        long long ts = kv.first;
        const vector<ARItem>& items = kv.second;

        // 输入图片：与原来格式一致： <sys_ms>.jpg
        string imagePath = dataset_dir;
        if (imagePath.back() != '/') imagePath += "/";
        imagePath += to_string(ts) + ".jpg";

        cv::Mat img = cv::imread(imagePath);
        if (img.empty()) {
            cerr << "无法读取图片: " << imagePath << endl;
            continue;
        }

        if (!video_initialized) {
            frame_width  = img.cols;
            frame_height = img.rows;
            int fourcc = VideoWriter::fourcc('m', 'p', '4', 'v');
            video_writer.open(output_video_path, fourcc, fps,
                              Size(frame_width, frame_height), true);
            if (!video_writer.isOpened()) {
                fourcc = VideoWriter::fourcc('X', 'V', 'I', 'D');
                video_writer.open(output_video_path, fourcc, fps,
                                  Size(frame_width, frame_height), true);
                if (!video_writer.isOpened()) {
                    cerr << "错误：无法创建视频文件" << endl;
                    return 1;
                }
            }
            video_initialized = true;
            cout << "视频初始化: " << frame_width << "x" << frame_height
                 << ", FPS=" << fps << endl;

        }

        // ====== 从 CSV 构造 pixel_points（原本来自 get_lat_lon 投影） ======
        std::vector<cv::Point2f> pixel_points;
        pixel_points.reserve(items.size());
        for (const ARItem& it : items) {
            pixel_points.emplace_back(it.center_x, it.center_y);
        }
//        pixel_points.emplace_back(50, 20);
//        pixel_points.emplace_back(100, 200);
//        pixel_points.emplace_back(300, 500);
//        pixel_points.emplace_back(300, 600);
//        pixel_points.emplace_back(500, 500);
//        pixel_points.emplace_back(600, 500);
//        pixel_points.emplace_back(700, 500);
//        pixel_points.emplace_back(1000, 600);
//        pixel_points.emplace_back(1000, 700);
//        pixel_points.emplace_back(1000, 100);
//        pixel_points.emplace_back(1200, 100);
//        pixel_points.emplace_back(200, 100);
//        pixel_points.emplace_back(800, 100);
//        pixel_points.emplace_back(900, 100);
//        pixel_points.emplace_back(1100, 100);
//        pixel_points.emplace_back(100, 400);
//        pixel_points.emplace_back(100, 500);
//        pixel_points.emplace_back(100, 600);
//        pixel_points.emplace_back(200, 100);
//        pixel_points.emplace_back(200, 500);
//        pixel_points.emplace_back(200, 400);
//        pixel_points.emplace_back(200, 200);
//        pixel_points.emplace_back(200, 300);
        // 保留 CSV 原始像素点（不受光流追踪覆盖），用于画蓝色参考点。
        std::vector<cv::Point2f> csv_points = pixel_points;

        // ====== 光流追踪：与原 get_lat_lon_video.cpp 逻辑一致 ======
        // tracked_from_flow[j] = true 表示第 j 个点来自光流追踪，否则来自 CSV。
        // track_status: 0=未进行光流追踪, 1=光流追踪成功, 2=光流追踪失败
        int track_status = 0;
        std::vector<bool> tracked_from_flow(pixel_points.size(), false);
        if (!pixel_points.empty() && !prev_img.empty()) {
            cv::Point2f pt0 = pixel_points[0];
            if (pt0.x >= 0 && pt0.x < img.cols &&
                pt0.y >= 0 && pt0.y < img.rows) {
                std::vector<cv::Point2f> current_points;
                if (track_count % interval == 1) {
                    auto start = std::chrono::high_resolution_clock::now();
                    bool track_flag = ar2Dk.track(prev_img, prev_point, img, current_points);
                    // 结束计时
                    auto end = std::chrono::high_resolution_clock::now();

// 计算耗时（毫秒）
                    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

// 输出运行时间
                    std::cout << "ar2Dk.track runtime: " << duration.count() << " us" << std::endl;
                    if (track_flag) {
                        pixel_points = current_points;
                        prev_point   = current_points;
                        tracked_from_flow.assign(pixel_points.size(), true);
                        track_status = 1;
                    } else {
                        track_count = 0;
                        prev_point  = pixel_points;
                        track_status = 2;
                    }
                } else if (track_count % interval != 0) {
                    auto start = std::chrono::high_resolution_clock::now();
                    bool track_flag = ar2Dk.track(prev_img, prev_point, img, current_points);
                    // 结束计时
                    auto end = std::chrono::high_resolution_clock::now();

// 计算耗时（毫秒）
                    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

// 输出运行时间
                    std::cout << "ar2Dk.track runtime: " << duration.count() << " us" << std::endl;
                    if (track_flag) {
                        pixel_points = current_points;
                        prev_point   = current_points;
                        tracked_from_flow.assign(pixel_points.size(), true);
                        track_status = 1;
                    } else {
                        track_count = 0;
                        prev_point  = pixel_points;
                        track_status = 2;
                    }
                } else if (track_count == interval || track_count == 0) {
                    track_count = 0;
                    prev_point  = pixel_points;
                }
                track_count += 1;
            } else {
                track_count = 0;
            }
        } else if (!pixel_points.empty()) {
            // 第一帧：仅记录 prev_point
            prev_point  = pixel_points;
            track_count = 1;
        }
        else if (pixel_points.empty())
        {
            track_count = 0;
        }

        cv::Mat img_draw = img.clone();
        int points_in_image  = 0;
        int points_out_image = 0;

        // 先把 CSV 原始像素点用蓝色画出来（小一点的圆圈，避免和追踪/CSV 点混淆）
        for (const cv::Point2f& cp : csv_points) {
            if (cp.x >= 0 && cp.x < img.cols && cp.y >= 0 && cp.y < img.rows) {
                cv::circle(img_draw, cp, 8, cv::Scalar(255, 0, 0), -1);        // 蓝色实心
                cv::circle(img_draw, cp, 8, cv::Scalar(255, 255, 255), 1);     // 白色细边
            }
        }

        for (size_t j = 0; j < pixel_points.size(); ++j) {
            Point2f pt = pixel_points[j];
            const ARItem& it = (j < items.size()) ? items[j] : ARItem{};
            bool is_tracked = (j < tracked_from_flow.size()) && tracked_from_flow[j];
            if (pt.x >= 0 && pt.x < img.cols &&
                pt.y >= 0 && pt.y < img.rows) {
                // 光流追踪出的点 -> 黄色实心；CSV 直读的点 -> 红色实心
                cv::Scalar fill_color = is_tracked
                                        ? cv::Scalar(0, 255, 255)   // 黄色 (BGR)
                                        : cv::Scalar(0, 0, 255);    // 红色 (BGR)
                cv::circle(img_draw, pt, 12, fill_color, -1);
                cv::circle(img_draw, pt, 12, cv::Scalar(255, 255, 255), 2);
                cv::circle(img_draw, pt, 16, fill_color, 2);

                if (it.border_x > 0.0f && it.border_y > 0.0f) {
                    cv::Rect rect(
                    cv::Point(cvRound(pt.x - it.border_x),
                    cvRound(pt.y - it.border_y)),
                    cv::Point(cvRound(pt.x + it.border_x),
                              cvRound(pt.y + it.border_y))
                    );
                    cv::rectangle(img_draw, rect, cv::Scalar(0, 255, 0), 2);
                }
                points_in_image++;
            } else {
                points_out_image++;
            }
        }

        if (points_out_image > 0) {
            string out_text = "OUT: " + to_string(points_out_image);
            int font_scale = 2, thickness = 3;
            cv::Size text_size = cv::getTextSize(
                    out_text, cv::FONT_HERSHEY_SIMPLEX, font_scale, thickness, nullptr);
            cv::rectangle(img_draw, cv::Point(5, 5),
                          cv::Point(15 + text_size.width, 60),
                          cv::Scalar(255, 255, 255), -1);
            cv::putText(img_draw, out_text, cv::Point(10, 50),
                        cv::FONT_HERSHEY_SIMPLEX, font_scale,
                        cv::Scalar(0, 0, 255), thickness);
        }

        // ====== 光流追踪状态标记 ======
        // 0/-  = 未进行光流追踪   (灰色)
        // 1/OK = 光流追踪成功     (绿色)
        // 2/X  = 光流追踪失败     (红色)
        {
            std::string label;
            cv::Scalar label_color;
            std::string tc = " | TC:" + std::to_string(track_count);
            if (track_status == 1) {
                label = "FLOW: OK" + tc;
                label_color = cv::Scalar(0, 255, 0);
            } else if (track_status == 2) {
                label = "FLOW: X" + tc;
                label_color = cv::Scalar(0, 0, 255);
            } else {
                label = "FLOW: -" + tc;
                label_color = cv::Scalar(200, 200, 200);
            }
            int font_face   = cv::FONT_HERSHEY_SIMPLEX;
            double fs       = 1.0;
            int thickness   = 2;
            cv::Size ts_sz  = cv::getTextSize(label, font_face, fs, thickness, nullptr);
            cv::Point org(10, img_draw.rows - 20);
            cv::rectangle(img_draw,
                          cv::Point(org.x - 5, org.y - ts_sz.height - 6),
                          cv::Point(org.x + ts_sz.width + 5, org.y + 6),
                          cv::Scalar(0, 0, 0), -1);
            cv::putText(img_draw, label, org, font_face, fs, label_color, thickness);
        }

        if (img_draw.cols != frame_width || img_draw.rows != frame_height) {
            cv::resize(img_draw, img_draw, Size(frame_width, frame_height));
        }

        // 保存绘制后的图片（文件名与原来格式一致： <sys_ms>.jpg）
        string outImagePath = output_image_dir;
        if (outImagePath.back() != '/') outImagePath += "/";
        outImagePath += to_string(ts) + ".jpg";
        cv::imwrite(outImagePath, img_draw);

        video_writer.write(img_draw);
        frame_count++;
        if (frame_count % 100 == 0) {
            cout << "已写入 " << frame_count << " 帧 (ts=" << ts
                 << ", in=" << points_in_image
                 << ", out=" << points_out_image << ")" << endl;
        }

        // 保存当前帧作为下一帧的 prev_img（光流追踪用）
        prev_img = img;
    }

    if (video_writer.isOpened()) {
        video_writer.release();
        cout << "\n视频保存完成！共写入 " << frame_count << " 帧" << endl;
        cout << "视频文件: " << output_video_path << endl;
        cout << "绘制后图片目录: " << output_image_dir << endl;
    }

    return 0;
}
