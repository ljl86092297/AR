//
// Created by EDY on 2026/1/13.
//
#include "corner.h"


// 根据中心点计算四个角点，并将中心点一并返回。
std::vector<GeoPoint_AR> computeSquareCorners(
        double lat_deg,
        double lon_deg,
        double h)
{
    constexpr double EARTH_RADIUS = 6378137.0; // WGS84
    constexpr double METERS_PER_DEGREE = 111320.0;

    // 中心到边的距离 = 1 米
    double half_size = 1.0;

    double lat_rad = lat_deg * M_PI / 180.0;

    double dlat = half_size / METERS_PER_DEGREE;
    double dlon = half_size / (METERS_PER_DEGREE * std::cos(lat_rad));

    std::vector<GeoPoint_AR> points(5);

    // NW
    points[0] = {
            lat_deg + dlat,
            lon_deg - dlon,
            h
    };

    // NE
    points[1] = {
            lat_deg + dlat,
            lon_deg + dlon,
            h
    };

    // SE
    points[2] = {
            lat_deg - dlat,
            lon_deg + dlon,
            h
    };

    // SW
    points[3] = {
            lat_deg - dlat,
            lon_deg - dlon,
            h
    };

    // Center
    points[4] = {
            lat_deg,
            lon_deg,
            h
    };

    return points;
};

std::vector<cv::Point> judge7correct(std::vector<cv::Point2f> pixel_points,int w,int h)
{
    std::vector<cv::Point> poly;
    poly.reserve(4);


// 1. 统计是否至少有一个点在图像内
    bool any_inside = false;
    for (size_t i = 0; i < 4; ++i)
    {
        if (isInsideImage(pixel_points[i], w, h))
        {
            any_inside = true;
            break;
        }
    }

// 2. 如果完全不在图像内，直接返回（不画）
    if (!any_inside)
        return {};

// 3. clamp 4 个点，保证仍是矩形
    for (size_t i = 0; i < 4; ++i)
    {
        cv::Point2f p = pixel_points[i];

        if (!isInsideImage(p, w, h))
        {
            p = clampToImage(p, w, h);
        }

        poly.emplace_back(
                static_cast<int>(std::round(p.x)),
                static_cast<int>(std::round(p.y))
        );
    }
    return poly;
}


inline bool isInsideImage(const cv::Point2f& p, int w, int h)
{
    return p.x >= 0 && p.x < w && p.y >= 0 && p.y < h;
}


inline cv::Point2f clampToImage(
        const cv::Point2f& p,
        int w,
        int h)
{
    cv::Point2f q;
    q.x = std::min(std::max(p.x, 0.0f), static_cast<float>(w - 1));
    q.y = std::min(std::max(p.y, 0.0f), static_cast<float>(h - 1));
    return q;
}

GeoPoint_AR moveAlongYaw(
        double lat_deg,
        double lon_deg,
        double alt_deg,
        double yaw_deg,
        double distance_m)
{
    constexpr double R = 6378137.0; // Earth radius (WGS84)
    double yaw_rad = (yaw_deg + 180.0) * M_PI / 180.0;
    double lat_rad = lat_deg * M_PI / 180.0;
//    double yaw_rad = yaw_deg * M_PI / 180.0;
    double dNorth;
    double dEast;
    if(yaw_rad > 0)
    {
        //NED
        dNorth = distance_m * std::cos(yaw_rad); // East
        dEast   = distance_m * std::sin(yaw_rad); // North
    }
    else
    {
        dNorth =  -distance_m * std::cos(yaw_rad); // East
        dEast  = distance_m * std::sin(yaw_rad); // North
    }


    // Convert to lat/lon delta
    double dlat = dNorth  / R;
    double dlon = dEast   / (R * std::cos(lat_rad));

    GeoPoint_AR result;
    result.lat = lat_deg + dlat * 180.0 / M_PI;
    result.lon = lon_deg + dlon * 180.0 / M_PI;
    result.h =alt_deg;
    return result;
}
