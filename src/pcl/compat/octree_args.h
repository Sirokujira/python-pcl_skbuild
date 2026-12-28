// Octree calls Cython cannot state directly.
//
// getIntersectedVoxelCenters / getIntersectedVoxelIndices take the ray
// as two Eigen::Vector3f by value, and getVoxelCentroids /
// getOccupiedVoxelCenters fill an `AlignedPointTVector` -- a std::vector
// with Eigen's aligned allocator, which is a different C++ type from the
// std::vector Cython can name. Each function here takes plain floats
// and fills a plain vector. Templates on the octree type: the mirror
// declares one overload per class the wrappers use, and C++ deduces.
//
// VoxelCentroidOctree exists because PCL 1.14's header-only
// OctreePointCloudVoxelCentroid::getVoxelCentroidAtPoint does not
// compile: it calls genOctreeKeyforPoint, a member of a dependent base,
// without `this->`, which two-phase lookup rejects ("not declared in
// this scope ... use this->genOctreeKeyforPoint instead"). PCL never
// instantiates the class itself ("Don't precompile this octree type"),
// so nothing upstream notices. The subclass does the same lookup with
// the qualification, and nothing here ever calls the broken member.
#pragma once

#include <vector>

#include <algorithm>
#include <cmath>
#include <map>

#include <pcl/octree/octree_pointcloud_adjacency.h>
#include <pcl/octree/octree_pointcloud_density.h>
#include <pcl/octree/octree_pointcloud_occupancy.h>
#include <pcl/octree/octree_pointcloud_pointvector.h>
#include <pcl/octree/octree_pointcloud_singlepoint.h>
#include <pcl/octree/octree_pointcloud_voxelcentroid.h>
#include <pcl/octree/octree_search.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace pclcompat {

class VoxelCentroidOctree
    : public pcl::octree::OctreePointCloudVoxelCentroid<pcl::PointXYZ> {
public:
    explicit VoxelCentroidOctree(double resolution)
        : pcl::octree::OctreePointCloudVoxelCentroid<pcl::PointXYZ>(resolution) {}

    bool centroidAtPoint(const pcl::PointXYZ& point,
                         pcl::PointXYZ& centroid) const {
        pcl::octree::OctreeKey key;
        this->genOctreeKeyforPoint(point, key);
        const LeafContainer* leaf = this->findLeaf(key);
        if (leaf != nullptr) {
            leaf->getCentroid(centroid);
        }
        return leaf != nullptr;
    }
};

// PCL's ray casting applies `max_voxel_count` per subtree: every
// recursion level compares its OWN count with the global maximum, so the
// result can hold more voxels than asked for (measured: 3 for a maximum
// of 2). The list is in ray order, so the first `max_count` entries are
// exactly the voxels the limit means; the centres are truncated to them,
// and the limited index query is answered from those voxels.
/// Whether `point` has a voxel key at all: voxelSearch casts
/// `(p - min) / resolution` to unsigned and asserts on what a point
/// outside the bounding box (or NaN) gives, and an empty tree has no box.
template <typename Octree>
inline bool insideTree(const Octree& octree, const pcl::PointXYZ& point) {
    if (octree.getLeafCount() == 0) {
        return false;
    }
    double x0, y0, z0, x1, y1, z1;
    octree.getBoundingBox(x0, y0, z0, x1, y1, z1);
    return point.x >= x0 && point.x < x1 && point.y >= y0 && point.y < y1 &&
           point.z >= z0 && point.z < z1;
}

template <typename Octree>
inline void intersectedVoxelCenters(const Octree& octree,
                                    const float* origin3,
                                    const float* direction3,
                                    unsigned int max_count,
                                    std::vector<pcl::PointXYZ>& out) {
    typename Octree::AlignedPointTVector centers;
    octree.getIntersectedVoxelCenters(
        Eigen::Vector3f(origin3[0], origin3[1], origin3[2]),
        Eigen::Vector3f(direction3[0], direction3[1], direction3[2]),
        centers, max_count);
    if (max_count > 0 && centers.size() > max_count) {
        centers.resize(max_count);
    }
    out.assign(centers.begin(), centers.end());
}

template <typename Octree>
inline void intersectedVoxelIndices(Octree& octree, const float* origin3,
                                    const float* direction3,
                                    unsigned int max_count,
                                    std::vector<int>& out) {
    out.clear();
    if (max_count == 0) {
        pcl::Indices indices;
        octree.getIntersectedVoxelIndices(
            Eigen::Vector3f(origin3[0], origin3[1], origin3[2]),
            Eigen::Vector3f(direction3[0], direction3[1], direction3[2]),
            indices, 0);
        out.assign(indices.begin(), indices.end());
        return;
    }
    std::vector<pcl::PointXYZ> centers;
    intersectedVoxelCenters(octree, origin3, direction3, max_count, centers);
    for (const auto& center : centers) {
        pcl::Indices in_voxel;
        octree.voxelSearch(center, in_voxel);
        out.insert(out.end(), in_voxel.begin(), in_voxel.end());
    }
}

template <typename Octree>
inline void voxelCentroids(const Octree& octree,
                           std::vector<pcl::PointXYZ>& out) {
    typename Octree::AlignedPointTVector centroids;
    octree.getVoxelCentroids(centroids);
    out.assign(centroids.begin(), centroids.end());
}

template <typename Octree>
inline void occupiedVoxelCentersOf(const Octree& octree,
                                   std::vector<pcl::PointXYZ>& out) {
    typename Octree::AlignedPointTVector centers;
    octree.getOccupiedVoxelCenters(centers);
    out.assign(centers.begin(), centers.end());
}

// --- occupancy / point-vector / single-point / adjacency octrees --------

using OccupancyOctree = pcl::octree::OctreePointCloudOccupancy<pcl::PointXYZ>;
using PointVectorOctree =
    pcl::octree::OctreePointCloudPointVector<pcl::PointXYZ>;
using SinglePointOctree =
    pcl::octree::OctreePointCloudSinglePoint<pcl::PointXYZ>;
using AdjacencyOctree = pcl::octree::OctreePointCloudAdjacency<pcl::PointXYZ>;

/// Centre of every leaf (3 floats each), in the iterator's order.
template <typename Octree>
inline void leafCenters(Octree& octree, std::vector<float>& centers) {
    centers.clear();
    for (auto it = octree.leaf_depth_begin(); it != octree.leaf_depth_end();
         ++it) {
        Eigen::Vector3f lo, hi;
        octree.getVoxelBounds(it, lo, hi);
        const Eigen::Vector3f c = 0.5f * (lo + hi);
        centers.insert(centers.end(), {c[0], c[1], c[2]});
    }
}

/// The point indices every leaf holds: `counts[i]` of them for leaf i,
/// taken in order from `flat`; `centers` as leafCenters.
template <typename Octree>
inline void leafIndices(Octree& octree, std::vector<int>& flat,
                        std::vector<int>& counts, std::vector<float>& centers) {
    flat.clear();
    counts.clear();
    for (auto it = octree.leaf_depth_begin(); it != octree.leaf_depth_end();
         ++it) {
        pcl::Indices indices;
        it.getLeafContainer().getPointIndices(indices);
        counts.push_back(static_cast<int>(indices.size()));
        flat.insert(flat.end(), indices.begin(), indices.end());
    }
    leafCenters(octree, centers);
}

/// The voxel adjacency OctreePointCloudAdjacency computed: one entry per
/// leaf (its centre and point count) and each neighbour pair once.
inline void adjacencyGraph(AdjacencyOctree& octree, std::vector<float>& centers,
                           std::vector<int>& counts, std::vector<int>& edges) {
    using Container = AdjacencyOctree::LeafContainer;
    std::map<const Container*, int> ids;
    std::vector<const Container*> leaves;
    counts.clear();
    edges.clear();
    for (auto it = octree.leaf_depth_begin(); it != octree.leaf_depth_end();
         ++it) {
        const Container* leaf = &it.getLeafContainer();
        ids[leaf] = static_cast<int>(leaves.size());
        leaves.push_back(leaf);
        counts.push_back(static_cast<int>(leaf->getPointCounter()));
    }
    leafCenters(octree, centers);
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        for (auto nb = leaves[i]->cbegin(); nb != leaves[i]->cend(); ++nb) {
            const auto found = ids.find(*nb);
            if (found != ids.end() && static_cast<int>(i) < found->second) {
                edges.push_back(static_cast<int>(i));
                edges.push_back(found->second);
            }
        }
    }
}

/// OctreePointCloudAdjacency::testForOcclusion, walking from the point's
/// voxel towards the camera, but stopping where the walk leaves the
/// octree's bounding box. PCL's own walk keeps going and casts the
/// negative offsets to unsigned keys, so outside the box the keys wrap
/// and hit unrelated voxels: in plain C++ against 1.14, a lone point with
/// a camera outside the box was "occluded" by nothing (same on master).
/// Nothing outside the box can occlude, so stopping there is exact.
inline bool adjacencyOccluded(const AdjacencyOctree& octree,
                              const pcl::PointXYZ& point,
                              const pcl::PointXYZ& camera) {
    double lo[3], hi[3];
    octree.getBoundingBox(lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]);
    const double res = octree.getResolution();
    const double p[3] = {point.x, point.y, point.z};
    long start[3];
    Eigen::Vector3d centre;
    for (int i = 0; i < 3; ++i) {
        start[i] = static_cast<long>(std::floor((p[i] - lo[i]) / res));
        centre[i] = lo[i] + (static_cast<double>(start[i]) + 0.5) * res;
    }
    Eigen::Vector3d direction =
        Eigen::Vector3d(camera.x, camera.y, camera.z) - centre;
    const double distance = direction.norm();
    if (distance == 0.0) {
        return false;
    }
    direction /= distance;
    const std::size_t steps =
        std::max<std::size_t>(1, static_cast<std::size_t>(distance / res));
    Eigen::Vector3d q = centre;
    for (std::size_t step = 0; step < steps; ++step) {
        q += direction * res;
        bool inside = true;
        bool same = true;
        for (int i = 0; i < 3; ++i) {
            inside = inside && q[i] >= lo[i] && q[i] < hi[i];
            same = same &&
                   static_cast<long>(std::floor((q[i] - lo[i]) / res)) == start[i];
        }
        if (!inside) {
            return false;
        }
        if (!same && octree.isVoxelOccupiedAtPoint(q[0], q[1], q[2])) {
            return true;
        }
    }
    return false;
}

}  // namespace pclcompat
