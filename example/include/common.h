//
// Created by EDY on 2026/1/13.
//

#ifndef GET_LAT_LON_DEMO_COMMON_H
#define GET_LAT_LON_DEMO_COMMON_H
#include <stdint.h>
struct GeoPoint_AR
{
    double lat; // degrees
    double lon; // degrees
    double h;   // meters
};

struct imu_information_AR {
    int32_t lat;
    int32_t lon;
    int32_t alt;
    float roll;
    float pitch;
    float yaw;
    bool isFirst;
    int fixtype;
    int state;
};

// WGS84 椭球参数
const double WGS84_A = 6378137.0;          // 长半轴 (米)
const double WGS84_F = 1.0 / 298.257223563; // 扁率
const double WGS84_E_SQ = WGS84_F * (2 - WGS84_F); // 第一偏心率的平方

#endif //GET_LAT_LON_DEMO_COMMON_H
