//
// Created by EDY on 2026/1/13.
//

#ifndef GET_LAT_LON_DEMO_CORNER_H
#define GET_LAT_LON_DEMO_CORNER_H

#include <cmath>
#include <vector>
#include "common.h"
#include <opencv2/core/core.hpp>
std::vector<GeoPoint_AR> computeSquareCorners(
        double lat_deg,
        double lon_deg,
        double h);
std::vector<cv::Point> judge7correct(std::vector<cv::Point2f> pixel_points,int w,int h);
inline bool isInsideImage(const cv::Point2f& p, int w, int h);
inline cv::Point2f clampToImage(
        const cv::Point2f& p,
        int w,
        int h);


GeoPoint_AR moveAlongYaw(
        double lat_deg,
        double lon_deg,
        double yaw_deg,
        double alt_deg,
        double distance_m);
#endif //GET_LAT_LON_DEMO_CORNER_H
