#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>
#include <cstdlib>
#include <map>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/videoio.hpp>

using namespace std;
using namespace cv;

static const int IMG_W = 1280;
static const int IMG_H = 720;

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

struct PixelRow {
    long long ts = 0;        // visualar_utctime
    long long img_file_ts = 0; // image_filename：原始大图时间戳（ts 前 1 列）
    float angle_v = 0;       // ts 后第 1 列
    float angle_h = 0;       // ts 后第 2 列
    float x1 = 0, y1 = 0;    // point 1
    float x2 = 0, y2 = 0;    // point 2
    int error1 = -1, error2 = -1;
};

struct ImageFrame {
    long long ts = 0;
    string filename;
    string path;
};

// test_matched.csv 中一行的目标像素点（dst_*）
struct MatchedPoint {
    float center_x = 0, center_y = 0;  // dst_center_x, dst_center_y
    float border_x = 0, border_y = 0;  // dst_border_x, dst_border_y
};

// 读取 CSV，提取 visualar_utctime 与最后 4 个 ROI 坐标 (roi_x1,roi_y1,roi_x2,roi_y2)
// 通过 header 名定位列索引，避免硬编码。
int loadCSV(const string& filename, vector<PixelRow>& rows) {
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
    if (!getline(csv_data, line)) {
        cerr << "错误：CSV 为空: " << filename << endl;
        return 1;
    }
    vector<string> header = split(line, ',');
    int idx_ts = -1, idx_img_ts = -1, idx_angle_v = -1, idx_angle_h = -1;
    for (size_t i = 0; i < header.size(); ++i) {
        if (header[i] == "imu_utctime_interp") idx_ts = (int)i;
        else if (header[i] == "image_filename") idx_img_ts = (int)i;
        else if (header[i] == "angle_v") idx_angle_v = (int)i;
        else if (header[i] == "angle_h") idx_angle_h = (int)i;
    }
    if (idx_ts < 0) {
        cerr << "错误：CSV 缺少 imu_utctime_interp 列" << endl;
        return 1;
    }
    // 像素坐标按数据行的最后 6 列定位：x1, y1, flag1, x2, y2, flag2（忽略 flag）
    // header 与数据列数可能不对齐，所以这里用相对末尾的索引。

    while (getline(csv_data, line)) {
        if (line.empty()) continue;
        vector<string> cols = split(line, ',');
        if ((int)cols.size() < 6) continue;
        if (idx_ts >= (int)cols.size()) continue;
        int n = (int)cols.size();
        try {
            PixelRow r;
            r.ts = stoll(cols[idx_ts]);
            if (idx_img_ts >= 0 && idx_img_ts < n) {
                try { r.img_file_ts = stoll(cols[idx_img_ts]); }
                catch (const exception&) { r.img_file_ts = 0; }
            }
            if (idx_angle_v >= 0 && idx_angle_v < n && !cols[idx_angle_v].empty())
                r.angle_v = stof(cols[idx_angle_v]);
            if (idx_angle_h >= 0 && idx_angle_h < n && !cols[idx_angle_h].empty())
                r.angle_h = stof(cols[idx_angle_h]);
            r.x1 = stof(cols[n - 6]);
            r.y1 = stof(cols[n - 5]);
            r.error1 = stoi(cols[n - 4]);
            r.x2 = stof(cols[n - 3]);
            r.y2 = stof(cols[n - 2]);
            r.error2 = stoi(cols[n - 1]);
            rows.push_back(r);
        } catch (const exception&) {
            continue;
        }
    }
    csv_data.close();

    // 按 image_filename(大图时间戳)排序，便于按图片时间戳二分查找
    sort(rows.begin(), rows.end(),
         [](const PixelRow& a, const PixelRow& b) { return a.img_file_ts < b.img_file_ts; });
    return 0;
}

// 读取 img_1/test_matched.csv：
//   image_timestamp 列即 img_1 目录下的图片文件名（<image_timestamp>.jpg）
//   提取 dst_center_x/dst_center_y/dst_border_x/dst_border_y 作为绿色绘制点。
// 一个 image_timestamp 可能对应多行，全部保存到 map 中。
int loadMatchedCSV(const string& filename,
                   map<long long, vector<MatchedPoint>>& matched) {
    if (!fileExists(filename)) {
        cerr << "警告：matched CSV 不存在，跳过绿色点绘制: " << filename << endl;
        return 1;
    }
    ifstream csv_data(filename, ios::in);
    if (!csv_data.is_open()) {
        cerr << "警告：无法打开 matched CSV: " << filename << endl;
        return 1;
    }

    string line;
    if (!getline(csv_data, line)) {
        cerr << "警告：matched CSV 为空: " << filename << endl;
        return 1;
    }
    vector<string> header = split(line, ',');
    int idx_img_ts = -1, idx_cx = -1, idx_cy = -1, idx_bx = -1, idx_by = -1;
    for (size_t i = 0; i < header.size(); ++i) {
        if (header[i] == "image_timestamp") idx_img_ts = (int)i;
        else if (header[i] == "dst_center_x") idx_cx = (int)i;
        else if (header[i] == "dst_center_y") idx_cy = (int)i;
        else if (header[i] == "dst_border_x") idx_bx = (int)i;
        else if (header[i] == "dst_border_y") idx_by = (int)i;
    }
    if (idx_img_ts < 0 || idx_cx < 0 || idx_cy < 0 || idx_bx < 0 || idx_by < 0) {
        cerr << "警告：matched CSV 缺少必要列(image_timestamp/dst_center_*/dst_border_*)" << endl;
        return 1;
    }

    int max_idx = max({idx_img_ts, idx_cx, idx_cy, idx_bx, idx_by});
    while (getline(csv_data, line)) {
        if (line.empty()) continue;
        vector<string> cols = split(line, ',');
        if ((int)cols.size() <= max_idx) continue;
        try {
            long long img_ts = stoll(cols[idx_img_ts]);
            MatchedPoint mp;
            mp.center_x = stof(cols[idx_cx]);
            mp.center_y = stof(cols[idx_cy]);
            mp.border_x = stof(cols[idx_bx]);
            mp.border_y = stof(cols[idx_by]);
            matched[img_ts].push_back(mp);
        } catch (const exception&) {
            continue;
        }
    }
    csv_data.close();
    return 0;
}

// 用 image_filename(大图时间戳, img_file_ts) 匹配。
// 优先取 >= ts 的较大一侧（避免在 ts 两侧来回抖动）；
// 若不存在更大的，则退化到最大可用的较小一侧。
static const PixelRow* findNearest(const vector<PixelRow>& rows, long long ts) {
    if (rows.empty()) return nullptr;
    auto it = lower_bound(rows.begin(), rows.end(), ts,
        [](const PixelRow& a, long long v) { return a.img_file_ts < v; });
    if (it != rows.end()) return &(*it);   // 大侧优先
    return &rows.back();                   // 都比 ts 小：用最大那条
}

// 列出目录下的所有 jpg，按文件名（数值）升序返回
static vector<ImageFrame> listImageFrames(const string& dir) {
    vector<ImageFrame> out;
    DIR* d = opendir(dir.c_str());
    if (!d) {
        cerr << "错误：无法打开图片目录: " << dir << endl;
        return out;
    }
    struct dirent* ent;
    while ((ent = readdir(d)) != nullptr) {
        string name = ent->d_name;
        if (name.size() < 5) continue;
        if (name.substr(name.size() - 4) != ".jpg") continue;
        string stem = name.substr(0, name.size() - 4);
        size_t underscore = stem.rfind('_');
        string timestamp_text = underscore == string::npos
            ? stem : stem.substr(underscore + 1);
        try {
            ImageFrame frame;
            frame.ts = stoll(timestamp_text);
            frame.filename = name;
            frame.path = dir + (dir.back() == '/' ? "" : "/") + name;
            out.push_back(frame);
        } catch (const exception&) {
            continue;
        }
    }
    closedir(d);
    sort(out.begin(), out.end(), [](const ImageFrame& a, const ImageFrame& b) {
        return a.ts < b.ts;
    });
    return out;
}

static const ImageFrame* findNearestFrame(const vector<ImageFrame>& frames,
                                          long long ts) {
    if (frames.empty()) return nullptr;
    auto it = lower_bound(frames.begin(), frames.end(), ts,
        [](const ImageFrame& frame, long long value) { return frame.ts < value; });
    if (it == frames.begin()) return &(*it);
    if (it == frames.end()) return &frames.back();
    const ImageFrame& before = *(it - 1);
    return (ts - before.ts <= it->ts - ts) ? &before : &(*it);
}

static inline bool inFrame(float x, float y) {
    return x > 0 && x < IMG_W && y > 0 && y < IMG_H;
}

int main() {
    cout << "=== 从 CSV 读取像素点（按图片时间戳匹配最近行）并绘制视频 ===" << endl;

    string csv_path          = "/media/huidacv02/data1/27FishEYE_PTZ_three_lib/test_90_with_pixel_1113.result.csv";
    string dataset_dir       = "/media/huidacv02/data1/AR/20261113/camvideo_sei_center_visualization_live/frames";
    string output_image_dir  = "/media/huidacv02/data1/27FishEYE_PTZ_three_lib/test_90_with_pixel_1113_annotated_frames";
    string output_video_path = "/media/huidacv02/data1/27FishEYE_PTZ_three_lib/test_90_with_pixel_1113_annotated.mp4";
    double fps               = 30.0;
    const long long max_match_dt_ms = 50;

    ensureDir(output_image_dir);

    vector<PixelRow> rows;
    if (loadCSV(csv_path, rows) != 0) return 1;
    cout << "CSV 有效行数: " << rows.size() << endl;
    if (rows.empty()) return 1;

    map<long long, vector<MatchedPoint>> matched;

    vector<ImageFrame> image_frames = listImageFrames(dataset_dir);
    cout << "图片数量: " << image_frames.size() << endl;
    if (image_frames.empty()) return 1;

    VideoWriter video_writer;
    bool video_initialized = false;
    int frame_width = 0, frame_height = 0;
    int frame_count = 0;

    int skipped_no_matching_frame = 0;
    for (size_t row_index = 0; row_index < rows.size(); ++row_index) {
        const PixelRow* row = &rows[row_index];
        const ImageFrame* frame = findNearestFrame(image_frames, row->img_file_ts);
        if (!frame || llabs(frame->ts - row->img_file_ts) > max_match_dt_ms) {
            skipped_no_matching_frame++;
            continue;
        }
        long long ts = frame->ts;
        string imagePath = frame->path;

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

        long long dt = llabs(row->img_file_ts - ts);

        cv::Mat img_draw = img.clone();

        struct Pt { float x, y; int error; const char* name; cv::Scalar color; };
        Pt pts[2] = {
            { row->x1, row->y1, row->error1, "P1", cv::Scalar(0, 0, 255)   },
            { row->x2, row->y2, row->error2, "P2", cv::Scalar(0, 255, 255) }
        };

        vector<string> out_msgs;
        int points_in = 0;
        for (const Pt& p : pts) {
            if (p.error == 0 && inFrame(p.x, p.y)) {
                cv::Point2f cp(p.x, p.y);
                cv::circle(img_draw, cp, 12, p.color, -1);
                cv::circle(img_draw, cp, 12, cv::Scalar(255, 255, 255), 2);
                cv::putText(img_draw, p.name, cv::Point(cvRound(p.x) + 16, cvRound(p.y) - 16),
                            cv::FONT_HERSHEY_SIMPLEX, 0.8, p.color, 2);
                points_in++;
            } else {
                ostringstream os;
                os << p.name << " OUT/ERR (" << (int)p.x << "," << (int)p.y
                   << ") e=" << p.error;
                out_msgs.push_back(os.str());
            }
        }

        // ===== 绿色点：来自 test_matched.csv，按当前图片文件名(image_timestamp)匹配 =====
        // 该图片被存储（即出现在 img_1 目录）才会执行到这里，因此满足
        // “如果这个图片被存储下来了就绘制”的要求。
        int matched_in = 0;
        auto mit = matched.find(ts);
        if (mit != matched.end()) {
            const cv::Scalar green(0, 255, 0);
            for (const MatchedPoint& mp : mit->second) {
                if (inFrame(mp.center_x, mp.center_y)) {
                    cv::Point2f cp(mp.center_x, mp.center_y);
                    cv::circle(img_draw, cp, 10, green, -1);
                    cv::circle(img_draw, cp, 10, cv::Scalar(255, 255, 255), 2);
                    matched_in++;
                }
                if (inFrame(mp.border_x, mp.border_y)) {
                    cv::Point2f bp(mp.border_x, mp.border_y);
                    cv::circle(img_draw, bp, 8, green, 2);
                    matched_in++;
                }
                // 连接 center 与 border，便于观察目标轮廓方向
                if (inFrame(mp.center_x, mp.center_y) && inFrame(mp.border_x, mp.border_y)) {
                    cv::line(img_draw,
                             cv::Point2f(mp.center_x, mp.center_y),
                             cv::Point2f(mp.border_x, mp.border_y),
                             green, 2);
                }
            }
        }

        // 左上角告知：哪些点不在画面中
        if (!out_msgs.empty()) {
            int font_face = cv::FONT_HERSHEY_SIMPLEX;
            double fs = 0.8;
            int thickness = 2;
            int y_cursor = 30;
            int max_w = 0;
            vector<cv::Size> sizes;
            for (const string& m : out_msgs) {
                cv::Size sz = cv::getTextSize(m, font_face, fs, thickness, nullptr);
                sizes.push_back(sz);
                if (sz.width > max_w) max_w = sz.width;
            }
            cv::rectangle(img_draw,
                          cv::Point(5, 5),
                          cv::Point(15 + max_w, 15 + (int)out_msgs.size() * 32),
                          cv::Scalar(255, 255, 255), -1);
            for (size_t i = 0; i < out_msgs.size(); ++i) {
                cv::putText(img_draw, out_msgs[i], cv::Point(10, y_cursor),
                            font_face, fs, cv::Scalar(0, 0, 255), thickness);
                y_cursor += 32;
            }
        }

        // 在图片上显示 angle_v / angle_h / 图像时间戳 / CSV 匹配时间戳
        {
            vector<string> info_lines;
            {
                ostringstream os;
                os << "angle_v=" << row->angle_v << "  angle_h=" << row->angle_h;
                info_lines.push_back(os.str());
            }
            {
                ostringstream os;
                os << "img_ts="     << ts;          // 当前图片(img_1/<ts>.jpg)文件名时间戳
                info_lines.push_back(os.str());
            }
            {
                ostringstream os;
                os << "big_img_ts=" << row->img_file_ts;  // CSV 中 image_filename：原始大图时间戳
                info_lines.push_back(os.str());
            }
            {
                ostringstream os;
                os << "visualar="   << row->ts;     // visualar_utctime：匹配到的 CSV 时间戳
                info_lines.push_back(os.str());
            }

            int font_face = cv::FONT_HERSHEY_SIMPLEX;
            double fs = 0.8;
            int thickness = 2;
            int line_h = 32;
            int y_top = 15 + (int)out_msgs.size() * 32 + 10;
            int max_w = 0;
            vector<cv::Size> sizes;
            for (const string& s : info_lines) {
                cv::Size sz = cv::getTextSize(s, font_face, fs, thickness, nullptr);
                sizes.push_back(sz);
                if (sz.width > max_w) max_w = sz.width;
            }
            int box_top = y_top - sizes[0].height - 6;
            int box_bot = y_top + ((int)info_lines.size() - 1) * line_h + 8;
            cv::rectangle(img_draw,
                          cv::Point(5, box_top),
                          cv::Point(15 + max_w, box_bot),
                          cv::Scalar(0, 0, 0), -1);
            for (size_t i = 0; i < info_lines.size(); ++i) {
                cv::putText(img_draw, info_lines[i],
                            cv::Point(10, y_top + (int)i * line_h),
                            font_face, fs, cv::Scalar(0, 255, 255), thickness);
            }
        }

        // 右下角显示匹配的时间差，便于调试
        {
            ostringstream os;
            os << "dt=" << dt << "ms in=" << points_in << "/2 green=" << matched_in;
            string info = os.str();
            int font_face = cv::FONT_HERSHEY_SIMPLEX;
            double fs = 0.7;
            int thickness = 2;
            cv::Size sz = cv::getTextSize(info, font_face, fs, thickness, nullptr);
            cv::Point org(img_draw.cols - sz.width - 10, img_draw.rows - 10);
            cv::rectangle(img_draw,
                          cv::Point(org.x - 5, org.y - sz.height - 5),
                          cv::Point(org.x + sz.width + 5, org.y + 5),
                          cv::Scalar(0, 0, 0), -1);
            cv::putText(img_draw, info, org, font_face, fs,
                        cv::Scalar(0, 255, 0), thickness);
        }

        if (img_draw.cols != frame_width || img_draw.rows != frame_height) {
            cv::resize(img_draw, img_draw, Size(frame_width, frame_height));
        }

        string outImagePath = output_image_dir;
        if (outImagePath.back() != '/') outImagePath += "/";
        char output_name[160];
        snprintf(output_name, sizeof(output_name), "%06zu_csv_%lld_frame_%lld.jpg",
                 row_index, row->img_file_ts, ts);
        outImagePath += output_name;
        cv::imwrite(outImagePath, img_draw);

        video_writer.write(img_draw);
        frame_count++;
        if (frame_count % 100 == 0) {
            cout << "已写入 " << frame_count << " 帧 (ts=" << ts
                 << ", dt=" << dt << "ms, in=" << points_in << "/2, green=" << matched_in << ")" << endl;
        }
    }

    if (video_writer.isOpened()) {
        video_writer.release();
        cout << "\n视频保存完成！共写入 " << frame_count << " 帧" << endl;
        cout << "视频文件: " << output_video_path << endl;
        cout << "绘制后图片目录: " << output_image_dir << endl;
        cout << "无 50ms 内对应图片的 CSV 行: " << skipped_no_matching_frame << endl;
    }

    return 0;
}
