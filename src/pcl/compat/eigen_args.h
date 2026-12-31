// Take Eigen-typed ARGUMENTS as plain floats.
//
// The mirror of eigen_results.h: that one copies Eigen values OUT of PCL,
// this one passes them IN. Same reason either way — a mirror header may
// not name Eigen (it has to stay self-contained so pxd generation runs
// without Eigen installed), and Cython has no way to build an
// Eigen::Vector4f.
//
// One overload per concrete type rather than a template, so Cython can
// call it directly.
#pragma once

#include <stdexcept>

#include <pcl/filters/crop_box.h>
#include <pcl/filters/frustum_culling.h>
#include <pcl/pcl_config.h>
#include <pcl/point_types.h>
#include <pcl/segmentation/sac_segmentation.h>

namespace pclcompat {

using Point = pcl::PointXYZ;

/// The box corners. The fourth component of PCL's Vector4f is unused for
/// a position, and passing 1.0 is what every PCL example does.
inline void setCropBoxMin(pcl::CropBox<Point>& box,
                          float x, float y, float z) {
    box.setMin(Eigen::Vector4f(x, y, z, 1.0f));
}

inline void setCropBoxMax(pcl::CropBox<Point>& box,
                          float x, float y, float z) {
    box.setMax(Eigen::Vector4f(x, y, z, 1.0f));
}

inline void setCropBoxTranslation(pcl::CropBox<Point>& box,
                                  float x, float y, float z) {
    box.setTranslation(Eigen::Vector3f(x, y, z));
}

/// Rotation as roll/pitch/yaw in radians, which is what PCL's Vector3f
/// overload means here.
inline void setCropBoxRotation(pcl::CropBox<Point>& box,
                               float roll, float pitch, float yaw) {
    box.setRotation(Eigen::Vector3f(roll, pitch, yaw));
}

/// The axis a perpendicular/parallel model is measured against.
inline void setFrustumCameraPose(pcl::FrustumCulling<pcl::PointXYZ>& culling,
                                 const float* column_major16) {
    Eigen::Matrix4f m;
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            m(row, col) = column_major16[col * 4 + row];
        }
    }
    culling.setCameraPose(m);
}

#if PCL_VERSION_COMPARE(>=, 1, 13, 0)
inline void setFrustumHorizontalBounds(pcl::FrustumCulling<Point>& culling,
                                       float left, float right) {
    culling.setHorizontalFOV(left, right);
}

inline void setFrustumVerticalBounds(pcl::FrustumCulling<Point>& culling,
                                     float lower, float upper) {
    culling.setVerticalFOV(lower, upper);
}
#else
/// Before 1.13 there is one angle, centred on the viewing direction.
inline float symmetricAngle(float low, float high) {
    if (!(low == -high && high > 0.0f)) {
        throw std::runtime_error(
            "a field of view with two different bounds needs PCL 1.13 or "
            "newer; pass one symmetric angle");
    }
    return 2.0f * high;
}

inline void setFrustumHorizontalBounds(pcl::FrustumCulling<Point>& culling,
                                       float left, float right) {
    culling.setHorizontalFOV(symmetricAngle(left, right));
}

inline void setFrustumVerticalBounds(pcl::FrustumCulling<Point>& culling,
                                     float lower, float upper) {
    culling.setVerticalFOV(symmetricAngle(lower, upper));
}
#endif

inline void setSegmentationAxis(pcl::SACSegmentation<Point>& seg,
                                float x, float y, float z) {
    seg.setAxis(Eigen::Vector3f(x, y, z));
}

inline void setSegmentationAxis(
        pcl::SACSegmentationFromNormals<Point, pcl::Normal>& seg,
        float x, float y, float z) {
    seg.setAxis(Eigen::Vector3f(x, y, z));
}

}  // namespace pclcompat
