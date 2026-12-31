// Mirror header: self-contained stand-in for the C++ shim at
// src/pcl/compat/eigen_args.h.
#pragma once

#include <pcl/filters/crop_box.h>
#include <pcl/filters/frustum_culling.h>
#include <pcl/point_types.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/segmentation/sac_segmentation_normals.h>

namespace pclcompat {

void setCropBoxMin(pcl::CropBox<pcl::PointXYZ>& box,
                   float x, float y, float z);
void setCropBoxMax(pcl::CropBox<pcl::PointXYZ>& box,
                   float x, float y, float z);
void setCropBoxTranslation(pcl::CropBox<pcl::PointXYZ>& box,
                           float x, float y, float z);
void setCropBoxRotation(pcl::CropBox<pcl::PointXYZ>& box,
                        float roll, float pitch, float yaw);

// FrustumCulling::setCameraPose takes an Eigen::Matrix4f; this takes the
// 16 floats column-major (Eigen's own storage order).
void setFrustumCameraPose(pcl::FrustumCulling<pcl::PointXYZ>& culling,
                          const float* matrix16);

// The two-bound setHorizontalFOV / setVerticalFOV, which arrived in PCL
// 1.13; before that, bounds that are not symmetric throw.
void setFrustumHorizontalBounds(pcl::FrustumCulling<pcl::PointXYZ>& culling,
                                float left, float right);
void setFrustumVerticalBounds(pcl::FrustumCulling<pcl::PointXYZ>& culling,
                              float lower, float upper);

void setSegmentationAxis(pcl::SACSegmentation<pcl::PointXYZ>& seg,
                         float x, float y, float z);
void setSegmentationAxis(
    pcl::SACSegmentationFromNormals<pcl::PointXYZ, pcl::Normal>& seg,
    float x, float y, float z);

}  // namespace pclcompat
