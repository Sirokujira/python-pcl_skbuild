// Mirror header: self-contained stand-in for the C++ shim at
// src/pcl/compat/input_checks.h.
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <pcl/point_cloud.h>

namespace pclcompat {

template <typename PointT>
bool isFinitePoint(const PointT& point);

template <typename PointT>
void updateDense(pcl::PointCloud<PointT>& cloud);

template <typename PointT>
void requirePoints(const pcl::PointCloud<PointT>& cloud, const std::string& who,
                   std::size_t minimum, bool all_finite);

template <typename AlgorithmT>
void requireInput(const AlgorithmT& algorithm, const std::string& who,
                  std::size_t minimum, bool all_finite);

template <typename AlgorithmT>
void requireNormals(const AlgorithmT& algorithm, const std::string& who);

template <typename AlgorithmT>
void requireOrganized(const AlgorithmT& algorithm, const std::string& who);

template <typename NormalT, typename PointT>
std::shared_ptr<pcl::PointCloud<NormalT>>
normalsAsImage(const pcl::PointCloud<NormalT>& normals,
               const pcl::PointCloud<PointT>& cloud, const std::string& who);

template <typename AlgorithmT>
void useFinitePoints(AlgorithmT& algorithm, std::vector<int>& kept);

template <typename PointT>
void requireGrid(const pcl::PointCloud<PointT>& cloud, double cell, double most,
                 const std::string& who);

template <typename FilterT>
void requireBilateralGrid(const FilterT& filter);

template <typename OctreeT>
void requireOctreeBox(const OctreeT& octree, double x0, double y0, double z0,
                      double x1, double y1, double z1);

template <typename OctreeT>
void requireOctree(const OctreeT& octree);

template <typename PointT>
void keepFinite(const pcl::PointCloud<PointT>& in, pcl::PointCloud<PointT>& out,
                std::vector<int>& kept);

template <typename AlgorithmT>
void requireNotCollinear(const AlgorithmT& algorithm, const std::string& who);

}  // namespace pclcompat
