// The rest of pcl/registration behind Cython-expressible functions and
// classes; the mirror header states each contract.
//
// Correspondences cross as the flat (pairs, distances) pair of
// registration_args.h (pairs = source, target, source, target, ...;
// distances squared), transforms as column-major float[16], and every
// estimator, rejector or framework is built, configured and run here, so
// none of their template parameters, Eigen arguments, boost graphs or
// shared_ptr-to-const inputs has to reach a pxd.
//
// Not here: CorrespondenceRejectorFeatures, whose job
// pcl.reject_by_features does without it (see the rules for what it gets
// wrong), and, listed in the README, CorrespondenceRejectorSampleConsensus2D / SACMODEL_REGISTRATION_2D
// (they read .u and .v from points that also need x, y, z, a point type
// PCL does not define).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>

#include <pcl/registration/correspondence_estimation_backprojection.h>
#include <pcl/registration/correspondence_estimation_normal_shooting.h>
#include <pcl/registration/correspondence_estimation_organized_projection.h>
#include <pcl/registration/correspondence_rejection_organized_boundary.h>
#include <pcl/registration/correspondence_rejection_poly.h>
#include <pcl/registration/elch.h>
#include <pcl/registration/gicp6d.h>
#include <pcl/registration/ia_fpcs.h>
#include <pcl/registration/icp.h>
#include <pcl/registration/incremental_registration.h>
#include <pcl/registration/joint_icp.h>
#include <pcl/registration/lum.h>
#include <pcl/registration/meta_registration.h>
#include <pcl/registration/ndt_2d.h>
#include <pcl/registration/ppf_registration.h>
#include <pcl/registration/pyramid_feature_matching.h>
#include <pcl/registration/transformation_estimation_2D.h>
#include <pcl/registration/transformation_estimation_3point.h>
#include <pcl/registration/transformation_estimation_dual_quaternion.h>
#include <pcl/registration/transformation_estimation_point_to_plane.h>
#include <pcl/registration/transformation_estimation_point_to_plane_lls.h>
#include <pcl/registration/transformation_estimation_point_to_plane_lls_weighted.h>
#include <pcl/registration/transformation_estimation_point_to_plane_weighted.h>
#include <pcl/registration/transformation_estimation_svd_scale.h>
#include <pcl/registration/transformation_estimation_symmetric_point_to_plane_lls.h>
#include <pcl/features/ppf.h>

#include "pcl/compat/input_checks.h"
#include "pcl/compat/ppf_voting.h"
#include "pcl/compat/registration_args.h"

namespace pclcompat {

using PNPoint = pcl::PointNormal;
using PNCloud = pcl::PointCloud<PNPoint>;
using PNCloudPtr = std::shared_ptr<PNCloud>;
using RGBAPoint = pcl::PointXYZRGBA;
using RGBACloud = pcl::PointCloud<RGBAPoint>;
using RGBACloudPtr = std::shared_ptr<RGBACloud>;

template <typename Estimator, typename Points>
inline void runEstimation(Estimator& estimator, const Points& source,
                          const Points& target, const std::vector<int>& pairs,
                          Eigen::Matrix4f& m) {
    const std::vector<float> no_distances;
    if (pairs.empty()) {
        estimator.estimateRigidTransformation(source, target, m);
    } else {
        estimator.estimateRigidTransformation(
            source, target, toCorrespondences(pairs, no_distances), m);
    }
}

// --- transformation estimation ------------------------------------------

inline bool estimateTransformationExtra(int method, const CloudPtr& source,
                                        const CloudPtr& target,
                                        const std::vector<int>& pairs,
                                        float* out_matrix16) {
    Eigen::Matrix4f m = Eigen::Matrix4f::Identity();
    switch (method) {
    case 2: {
        pcl::registration::TransformationEstimationDualQuaternion<Point, Point> e;
        runEstimation(e, *source, *target, pairs, m);
        break;
    }
    case 3: {
        pcl::registration::TransformationEstimationSVDScale<Point, Point> e;
        runEstimation(e, *source, *target, pairs, m);
        break;
    }
    case 4: {
        pcl::registration::TransformationEstimation2D<Point, Point> e;
        runEstimation(e, *source, *target, pairs, m);
        break;
    }
    case 5: {
        pcl::registration::TransformationEstimation3Point<Point, Point> e;
        runEstimation(e, *source, *target, pairs, m);
        break;
    }
    default:
        return false;
    }
    copyMatrix(m, out_matrix16);
    return true;
}

inline bool estimateTransformationNormals(int method, const PNCloudPtr& source,
                                          const PNCloudPtr& target,
                                          const std::vector<int>& pairs,
                                          const std::vector<double>& weights,
                                          float* out_matrix16) {
    Eigen::Matrix4f m = Eigen::Matrix4f::Identity();
    switch (method) {
    case 0: {
        pcl::registration::TransformationEstimationPointToPlane<PNPoint, PNPoint> e;
        runEstimation(e, *source, *target, pairs, m);
        break;
    }
    case 1: {
        pcl::registration::TransformationEstimationPointToPlaneLLS<PNPoint, PNPoint> e;
        runEstimation(e, *source, *target, pairs, m);
        break;
    }
    case 2: {
        pcl::registration::TransformationEstimationPointToPlaneLLSWeighted<PNPoint, PNPoint> e;
        e.setCorrespondenceWeights(std::vector<float>(weights.begin(), weights.end()));
        runEstimation(e, *source, *target, pairs, m);
        break;
    }
    case 3: {
        pcl::registration::TransformationEstimationSymmetricPointToPlaneLLS<PNPoint, PNPoint> e;
        runEstimation(e, *source, *target, pairs, m);
        break;
    }
    case 4: {
        pcl::registration::TransformationEstimationPointToPlaneWeighted<PNPoint, PNPoint> e;
        e.setWeights(weights);
        runEstimation(e, *source, *target, pairs, m);
        break;
    }
    default:
        return false;
    }
    copyMatrix(m, out_matrix16);
    return true;
}

// --- correspondence estimation ------------------------------------------

template <typename Estimation>
inline void finishEstimation(Estimation& estimation, double max_distance,
                             std::vector<int>& pairs,
                             std::vector<float>& distances) {
    pcl::Correspondences found;
    estimation.determineCorrespondences(
        found, max_distance > 0 ? max_distance
                                : std::numeric_limits<double>::max());
    fromCorrespondences(found, pairs, distances);
}

inline void correspondencesNormalShooting(const CloudPtr& source,
                                          const NormalCloudPtr& source_normals,
                                          const CloudPtr& target, int k,
                                          double max_distance,
                                          std::vector<int>& pairs,
                                          std::vector<float>& distances) {
    pcl::registration::CorrespondenceEstimationNormalShooting<Point, Point, pcl::Normal> e;
    e.setInputSource(source);
    e.setSourceNormals(source_normals);
    e.setInputTarget(target);
    e.setKSearch(static_cast<unsigned int>(k));
    finishEstimation(e, max_distance, pairs, distances);
}

inline void correspondencesBackProjection(const CloudPtr& source,
                                          const NormalCloudPtr& source_normals,
                                          const CloudPtr& target,
                                          const NormalCloudPtr& target_normals,
                                          int k, double max_distance,
                                          std::vector<int>& pairs,
                                          std::vector<float>& distances) {
    pcl::registration::CorrespondenceEstimationBackProjection<Point, Point, pcl::Normal> e;
    e.setInputSource(source);
    e.setSourceNormals(source_normals);
    e.setInputTarget(target);
    e.setTargetNormals(target_normals);
    e.setKSearch(static_cast<unsigned int>(k));
    finishEstimation(e, max_distance, pairs, distances);
}

inline void correspondencesOrganizedProjection(
    const CloudPtr& source, const CloudPtr& target, float fx, float fy,
    float cx, float cy, float depth_threshold, double max_distance,
    std::vector<int>& pairs, std::vector<float>& distances) {
    pcl::registration::CorrespondenceEstimationOrganizedProjection<Point, Point> e;
    e.setInputSource(source);
    e.setInputTarget(target);
    e.setFocalLengths(fx, fy);
    e.setCameraCenters(cx, cy);
    e.setDepthThreshold(depth_threshold);
    finishEstimation(e, max_distance, pairs, distances);
}

// --- correspondence rejection -------------------------------------------

/// pcl::registration::CorrespondenceRejectorVarTrimmed's criterion, not
/// its code (1.11 through master): optimizeInlierRatio sorts the scores
/// in place, so the test after it compares the i-th SMALLEST score with
/// the i-th pair and keeps the first pairs of the list, whichever they
/// are (60 bad pairs at the front: all 60 kept), and its FRMSD adds only
/// the last score instead of every score up to it. The scores are the
/// squared distances between the paired points, as in PCL; `lambda` is
/// PCL's 0.95. Returns the kept pairs in their original order.
inline void rejectVarTrimmed(const CloudPtr& source, const CloudPtr& target,
                             const std::vector<int>& pairs,
                             const std::vector<float>& distances,
                             double min_ratio, double max_ratio,
                             std::vector<int>& out_pairs,
                             std::vector<float>& out_distances,
                             double* out_trimmed_distance,
                             double* out_trim_factor) {
    const pcl::Correspondences given = toCorrespondences(pairs, distances);
    out_pairs.clear();
    out_distances.clear();
    *out_trimmed_distance = 0.0;
    *out_trim_factor = 0.0;
    std::vector<double> scores(given.size());
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < given.size(); ++i) {
        const Point& a = source->at(given[i].index_query);
        const Point& b = target->at(given[i].index_match);
        scores[i] = (a.getVector3fMap() - b.getVector3fMap()).squaredNorm();
        if (std::isfinite(scores[i])) {
            order.push_back(i);
        }
    }
    if (order.empty()) {
        return;
    }
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return scores[a] < scores[b];
    });
    const double total = static_cast<double>(given.size());
    const auto lowest = std::min<std::size_t>(
        order.size(), std::max(1.0, std::floor(min_ratio * total)));
    const auto highest = std::min<std::size_t>(
        order.size(), std::max<double>(lowest, std::floor(max_ratio * total)));
    double sum = 0.0;
    double best = std::numeric_limits<double>::max();
    std::size_t keep = lowest;
    for (std::size_t n = 1; n <= highest; ++n) {
        sum += scores[order[n - 1]];
        const double frmsd = sum / n / std::pow(n / total, 2 * 0.95);
        // On a tie (exact pairs score 0) the larger overlap wins.
        if (n >= lowest && frmsd <= best) {
            best = frmsd;
            keep = n;
        }
    }
    *out_trimmed_distance = scores[order[keep - 1]];
    *out_trim_factor = keep / total;
    order.resize(keep);
    std::sort(order.begin(), order.end());
    pcl::Correspondences kept;
    for (const std::size_t i : order) {
        kept.push_back(given[i]);
    }
    fromCorrespondences(kept, out_pairs, out_distances);
}

inline void rejectPoly(const CloudPtr& source, const CloudPtr& target,
                       const std::vector<int>& pairs,
                       const std::vector<float>& distances, int cardinality,
                       float similarity_threshold, int iterations,
                       std::vector<int>& out_pairs,
                       std::vector<float>& out_distances) {
    pcl::registration::CorrespondenceRejectorPoly<Point, Point> rejector;
    rejector.setInputSource(source);
    rejector.setInputTarget(target);
    rejector.setCardinality(cardinality);
    rejector.setSimilarityThreshold(similarity_threshold);
    rejector.setIterations(iterations);
    pcl::Correspondences kept;
    rejector.getRemainingCorrespondences(toCorrespondences(pairs, distances), kept);
    fromCorrespondences(kept, out_pairs, out_distances);
}

inline void rejectOrganizedBoundary(const CloudPtr& source,
                                    const CloudPtr& target,
                                    const std::vector<int>& pairs,
                                    const std::vector<float>& distances,
                                    int boundary_nans,
                                    std::vector<int>& out_pairs,
                                    std::vector<float>& out_distances) {
    pcl::registration::CorrespondenceRejectionOrganizedBoundary rejector;
    rejector.setNumberOfBoundaryNaNs(boundary_nans);
    rejector.setInputSource<Point>(source);
    rejector.setInputTarget<Point>(target);
    pcl::Correspondences kept;
    rejector.getRemainingCorrespondences(toCorrespondences(pairs, distances), kept);
    fromCorrespondences(kept, out_pairs, out_distances);
}

// --- align-style registrations ------------------------------------------

template <typename Registration, typename Cloud>
inline bool finishAlign(Registration& reg, Cloud& out, float* out_matrix16,
                        double* out_fitness) {
    reg.align(out);
    copyMatrix(reg.getFinalTransformation(), out_matrix16);
    *out_fitness = reg.getFitnessScore();
    return reg.hasConverged();
}

inline bool gicp6dAlign(const RGBACloudPtr& source, const RGBACloudPtr& target,
                        float lab_weight, int max_iterations,
                        double max_correspondence_distance,
                        double transformation_epsilon, RGBACloud& out,
                        float* out_matrix16, double* out_fitness) {
    pcl::GeneralizedIterativeClosestPoint6D gicp(lab_weight);
    gicp.setInputSource(source);
    gicp.setInputTarget(target);
    gicp.setMaximumIterations(max_iterations);
    gicp.setMaxCorrespondenceDistance(max_correspondence_distance);
    gicp.setTransformationEpsilon(transformation_epsilon);
    return finishAlign(gicp, out, out_matrix16, out_fitness);
}

inline bool ndt2dAlign(const CloudPtr& source, const CloudPtr& target,
                       const float* grid_centre2, const float* grid_extent2,
                       const float* grid_step2, const double* optimisation_step3,
                       int max_iterations, double transformation_epsilon,
                       Cloud& out, float* out_matrix16, double* out_fitness) {
    pcl::NormalDistributionsTransform2D<Point, Point> ndt;
    ndt.setInputSource(source);
    ndt.setInputTarget(target);
    ndt.setGridCentre(Eigen::Vector2f(grid_centre2[0], grid_centre2[1]));
    ndt.setGridExtent(Eigen::Vector2f(grid_extent2[0], grid_extent2[1]));
    ndt.setGridStep(Eigen::Vector2f(grid_step2[0], grid_step2[1]));
    ndt.setOptimizationStepSize(Eigen::Vector3d(
        optimisation_step3[0], optimisation_step3[1], optimisation_step3[2]));
    ndt.setMaximumIterations(max_iterations);
    ndt.setTransformationEpsilon(transformation_epsilon);
    return finishAlign(ndt, out, out_matrix16, out_fitness);
}

inline bool jointICPAlign(const std::vector<CloudPtr>& sources,
                          const std::vector<CloudPtr>& targets,
                          int max_iterations,
                          double max_correspondence_distance,
                          double transformation_epsilon, float* out_matrix16,
                          double* out_fitness) {
    pcl::JointIterativeClosestPoint<Point, Point> icp;
    for (std::size_t i = 0; i < sources.size(); ++i) {
        icp.addInputSource(sources[i]);
        icp.addInputTarget(targets[i]);
    }
    icp.setMaximumIterations(max_iterations);
    icp.setMaxCorrespondenceDistance(max_correspondence_distance);
    icp.setTransformationEpsilon(transformation_epsilon);
    Cloud out;
    icp.align(out);
    copyMatrix(icp.getFinalTransformation(), out_matrix16);
    *out_fitness = icp.getFitnessScore();
    return icp.hasConverged();
}

inline bool ppfRegister(const PNCloudPtr& model, const PNCloudPtr& scene,
                        float angle_step, float distance_step,
                        unsigned int scene_sampling_rate,
                        float position_threshold, float rotation_threshold,
                        PNCloud& out, float* out_matrix16,
                        double* out_fitness) {
    pcl::PointCloud<pcl::PPFSignature>::Ptr model_features(
        new pcl::PointCloud<pcl::PPFSignature>());
    pcl::PPFEstimation<PNPoint, PNPoint, pcl::PPFSignature> estimation;
    estimation.setInputCloud(model);
    estimation.setInputNormals(model);
    estimation.compute(*model_features);

    pcl::PPFHashMapSearch::Ptr search(
        new pcl::PPFHashMapSearch(angle_step, distance_step));
    search->setInputFeatureCloud(model_features);

    PPFRegistration<PNPoint, PNPoint> ppf;
    ppf.setSceneReferencePointSamplingRate(scene_sampling_rate);
    ppf.setPositionClusteringThreshold(position_threshold);
    ppf.setRotationClusteringThreshold(rotation_threshold);
    ppf.setSearchMethod(search);
    ppf.setInputSource(model);
    ppf.setInputTarget(scene);
    return finishAlign(ppf, out, out_matrix16, out_fitness);
}

// PyramidFeatureHistogram is dense -- every level allocates the product
// of its per-dimension bin counts -- so only low-dimensional features are
// usable (2 bins over FPFH's 33 dimensions is already 2^33 counters).
// The features ride in an FPFHSignature33 (n x dims, flat, dims <= 16)
// and this representation hands the pyramid the leading `dims` values.
// at() does not bounds-check, so the caller keeps every value inside the
// input range and the bin total small; the Python side enforces both.
class LeadingDimensions
    : public pcl::PointRepresentation<pcl::FPFHSignature33> {
public:
    explicit LeadingDimensions(int dims) {
        nr_dimensions_ = dims;
        trivial_ = false;
    }

    void copyToFloatArray(const pcl::FPFHSignature33& p,
                          float* out) const override {
        for (int i = 0; i < nr_dimensions_; ++i) {
            out[i] = p.histogram[i];
        }
    }
};

inline std::shared_ptr<pcl::PointCloud<pcl::FPFHSignature33>> featureCloud(
    const std::vector<float>& flat, int dims) {
    auto cloud = std::make_shared<pcl::PointCloud<pcl::FPFHSignature33>>();
    cloud->resize(flat.size() / dims);
    for (std::size_t i = 0; i < cloud->size(); ++i) {
        for (int j = 0; j < dims; ++j) {
            (*cloud)[i].histogram[j] = flat[dims * i + j];
        }
    }
    return cloud;
}

// a, b: n x dims and m x dims, flat; input_ranges / target_ranges: dims
// (min, max) pairs, flat. Similarity in [0, 1].
inline float pyramidSimilarity(int dims, const std::vector<float>& a,
                               const std::vector<float>& b,
                               const std::vector<float>& input_ranges,
                               const std::vector<float>& target_ranges) {
    std::vector<std::pair<float, float>> input, target;
    for (int i = 0; i < dims; ++i) {
        input.emplace_back(input_ranges[2 * i], input_ranges[2 * i + 1]);
        target.emplace_back(target_ranges[2 * i], target_ranges[2 * i + 1]);
    }
    using Pyramid = pcl::PyramidFeatureHistogram<pcl::FPFHSignature33>;
    auto representation = std::make_shared<const LeadingDimensions>(dims);
    auto build = [&](const std::vector<float>& flat) {
        typename Pyramid::Ptr pyramid(new Pyramid());
        pyramid->setPointRepresentation(representation);
        pyramid->setInputDimensionRange(input);
        pyramid->setTargetDimensionRange(target);
        pyramid->setInputCloud(featureCloud(flat, dims));
        pyramid->compute();
        return pyramid;
    };
    return Pyramid::comparePyramidFeatureHistograms(build(a), build(b));
}

// --- point-to-plane ICP ----------------------------------------------------

/// Passes every estimate through, and throws when it is not finite.
template <typename PointS, typename PointT>
class FiniteEstimation
    : public pcl::registration::TransformationEstimation<PointS, PointT, float> {
    using Base = pcl::registration::TransformationEstimation<PointS, PointT, float>;
    using SourceCloud = pcl::PointCloud<PointS>;
    using TargetCloud = pcl::PointCloud<PointT>;

public:
    using Matrix4 = typename Base::Matrix4;
    explicit FiniteEstimation(const typename Base::Ptr& inner) : inner_(inner) {}

    void estimateRigidTransformation(const SourceCloud& src, const TargetCloud& tgt,
                                     Matrix4& out) const override {
        inner_->estimateRigidTransformation(src, tgt, out);
        check(out);
    }
    void estimateRigidTransformation(const SourceCloud& src, const pcl::Indices& indices,
                                     const TargetCloud& tgt, Matrix4& out) const override {
        inner_->estimateRigidTransformation(src, indices, tgt, out);
        check(out);
    }
    void estimateRigidTransformation(const SourceCloud& src, const pcl::Indices& src_indices,
                                     const TargetCloud& tgt, const pcl::Indices& tgt_indices,
                                     Matrix4& out) const override {
        inner_->estimateRigidTransformation(src, src_indices, tgt, tgt_indices, out);
        check(out);
    }
    void estimateRigidTransformation(const SourceCloud& src, const TargetCloud& tgt,
                                     const pcl::Correspondences& pairs,
                                     Matrix4& out) const override {
        inner_->estimateRigidTransformation(src, tgt, pairs, out);
        check(out);
    }

private:
    static void check(const Matrix4& m) {
        if (!m.allFinite()) {
            throw std::runtime_error(
                "the matched normals do not constrain all six degrees of freedom "
                "(a single plane slides and spins freely), so point-to-plane ICP "
                "has no solution; use point-to-point ICP or a cloud with more shape");
        }
    }
    typename Base::Ptr inner_;
};

/// IterativeClosestPointWithNormals solves its 6 x 6 system with
/// `ATA.inverse()`, which is singular for a plane, a sphere or any other
/// surface that slides along itself. The NaN transform then moves the
/// source, and the next round's kd-tree search asserts on it: aligning
/// two scans of a floor ended the process. alignChecked throws instead.
class CheckedNormalICP
    : public pcl::IterativeClosestPointWithNormals<PNPoint, PNPoint> {
public:
    void alignChecked(PNCloud& out, float* out_matrix16) {
        const auto original = transformation_estimation_;
        transformation_estimation_ =
            std::make_shared<FiniteEstimation<PNPoint, PNPoint>>(original);
        try {
            align(out);
        } catch (...) {
            transformation_estimation_ = original;
            throw;
        }
        transformation_estimation_ = original;
        copyMatrix(getFinalTransformation(), out_matrix16);
    }
};

// --- stateful frameworks --------------------------------------------------

inline std::shared_ptr<pcl::IterativeClosestPoint<Point, Point>> makeICP(
    double max_correspondence_distance, int max_iterations,
    double transformation_epsilon) {
    auto icp = std::make_shared<pcl::IterativeClosestPoint<Point, Point>>();
    icp->setMaxCorrespondenceDistance(max_correspondence_distance);
    icp->setMaximumIterations(max_iterations);
    icp->setTransformationEpsilon(transformation_epsilon);
    return icp;
}

class IncrementalICP {
public:
    IncrementalICP(double max_correspondence_distance, int max_iterations,
                   double transformation_epsilon) {
        reg_.setRegistration(makeICP(max_correspondence_distance,
                                     max_iterations, transformation_epsilon));
    }
    bool registerCloud(const CloudPtr& cloud, const float* delta16) {
        const Eigen::Matrix4f delta =
            delta16 ? readMatrix(delta16) : Eigen::Matrix4f::Identity();
        return reg_.registerCloud(cloud, delta);
    }
    void deltaTransform(float* out16) const { copyMatrix(reg_.getDeltaTransform(), out16); }
    void absoluteTransform(float* out16) const { copyMatrix(reg_.getAbsoluteTransform(), out16); }
    void reset() { reg_.reset(); }

private:
    pcl::registration::IncrementalRegistration<Point> reg_;
};

class MetaICP {
public:
    MetaICP(double max_correspondence_distance, int max_iterations,
            double transformation_epsilon) {
        reg_.setRegistration(makeICP(max_correspondence_distance,
                                     max_iterations, transformation_epsilon));
    }
    bool registerCloud(const CloudPtr& cloud, const float* delta16) {
        const Eigen::Matrix4f delta =
            delta16 ? readMatrix(delta16) : Eigen::Matrix4f::Identity();
        return reg_.registerCloud(cloud, delta);
    }
    void absoluteTransform(float* out16) const { copyMatrix(reg_.getAbsoluteTransform(), out16); }
    /// Empty before the first frame (PCL returns a null pointer then).
    void metaCloud(Cloud& out) const {
        const auto cloud = reg_.getMetaCloud();
        if (cloud) {
            out = *cloud;
        } else {
            out.clear();
        }
    }
    void reset() { reg_.reset(); }

private:
    pcl::registration::MetaRegistration<Point> reg_;
};

class LUMGraph {
public:
    int addCloud(const CloudPtr& cloud, const float* pose6) {
        Eigen::Vector6f pose = Eigen::Vector6f::Zero();
        if (pose6) {
            for (int i = 0; i < 6; ++i) {
                pose[i] = pose6[i];
            }
        }
        return static_cast<int>(lum_.addPointCloud(cloud, pose));
    }
    void setCorrespondences(int source, int target, const std::vector<int>& pairs) {
        auto c = std::make_shared<pcl::Correspondences>(
            toCorrespondences(pairs, std::vector<float>()));
        lum_.setCorrespondences(source, target, c);
    }
    void setMaxIterations(int count) { iterations_ = count; }
    void setConvergenceThreshold(float threshold) { threshold_ = threshold; }
    /// LUM::compute, one iteration at a time. When every correspondence
    /// already agrees PCL solves G x = B with G = 0, which Eigen 3.3
    /// answers with NaN (3.4: with 0): stop there and keep the poses.
    void compute() {
        const int n = size();
        lum_.setMaxIterations(1);
        lum_.setConvergenceThreshold(0.0f);
        for (int i = 0; i < iterations_; ++i) {
            std::vector<Eigen::Vector6f, Eigen::aligned_allocator<Eigen::Vector6f>> before(n);
            for (int v = 0; v < n; ++v) {
                before[v] = lum_.getPose(v);
            }
            lum_.compute();
            float moved = 0.0f;
            for (int v = 1; v < n; ++v) {
                moved += (lum_.getPose(v) - before[v]).norm();
            }
            if (!std::isfinite(moved)) {
                for (int v = 1; v < n; ++v) {
                    lum_.setPose(v, before[v]);
                }
                return;
            }
            if (moved <= threshold_ * static_cast<float>(n - 1)) {
                return;
            }
        }
    }
    int size() const { return static_cast<int>(lum_.getNumVertices()); }
    std::size_t cloudSize(int vertex) const {
        const auto cloud = lum_.getPointCloud(vertex);
        return cloud ? cloud->size() : 0;
    }
    void pose(int vertex, float* out6) const {
        const Eigen::Vector6f p = lum_.getPose(vertex);
        for (int i = 0; i < 6; ++i) {
            out6[i] = p[i];
        }
    }
    void transformation(int vertex, float* out16) const {
        copyMatrix(lum_.getTransformation(vertex).matrix(), out16);
    }
    void transformedCloud(int vertex, Cloud& out) const { out = *lum_.getTransformedCloud(vertex); }
    void concatenatedCloud(Cloud& out) const { out = *lum_.getConcatenatedCloud(); }

private:
    pcl::registration::LUM<Point> lum_;
    int iterations_ = 5;  // PCL's defaults
    float threshold_ = 0.0f;
};

class ELCHLoop {
public:
    ELCHLoop(double max_correspondence_distance, int max_iterations,
             double transformation_epsilon) {
        elch_.setReg(makeICP(max_correspondence_distance, max_iterations,
                             transformation_epsilon));
    }
    int addCloud(const CloudPtr& cloud) {
        // ELCH transforms the clouds in its graph in place; hand it a copy.
        elch_.addPointCloud(std::make_shared<Cloud>(*cloud));
        return count_++;
    }
    void setLoopStart(int vertex) { elch_.setLoopStart(vertex); }
    void setLoopEnd(int vertex) { elch_.setLoopEnd(vertex); }
    void setLoopTransform(const float* matrix16) { elch_.setLoopTransform(readMatrix(matrix16)); }
    void compute() { elch_.compute(); }
    int size() const { return count_; }
    void cloud(int vertex, Cloud& out) { out = *(*elch_.getLoopGraph())[vertex].cloud; }

private:
    pcl::registration::ELCH<Point> elch_;
    int count_ = 0;
};

/// Set the tolerance for one align() and refuse one that cannot finish.
///
/// FPCSInitialAlignment multiplies its own delta by the target's point
/// spacing on EVERY align() when asked to normalise, so the second call
/// runs with the square of the spacing; setting it again undoes that.
///
/// The four-point matches it stores grow as samples^4 (delta / size)^5.
/// Past a few million its OpenMP loop runs out of memory, and a bad_alloc
/// there ends the process (600 points, delta a tenth of the cloud).
template <typename RegT>
void prepareFpcs(RegT& reg, const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& source,
                 const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& target, float delta,
                 bool normalize) {
    reg.setDelta(delta, normalize);
    Extent box;
    box.add(*target);
    const double size = std::hypot(box.hi[0] - box.lo[0], box.hi[1] - box.lo[1],
                                   box.hi[2] - box.lo[2]);
    double tolerance = delta;
    if (normalize) {
        // The overload without indices does not compile in PCL 1.11
        // (`cloud.size()` on a shared_ptr).
        pcl::Indices all(target->size());
        std::iota(all.begin(), all.end(), 0);
        tolerance *= pcl::getMeanPointDensity<pcl::PointXYZ>(
            target, all, static_cast<float>(0.05 * size));
    }
    const double points = static_cast<double>(source->size());
    const int asked = reg.getNumberOfSamples();
    // PCL keeps every k-th point on average, k = points / asked rounded down
    const double samples =
        asked > 0 ? points / std::max(1.0, std::floor(points / asked)) : points;
    const double matches = 128.0 * std::pow(samples, 4) * std::pow(tolerance / size, 5);
    if (size > 0.0 && matches > 3e6) {
        throw std::invalid_argument(
            "delta (" + std::to_string(tolerance) + ") is too large for a cloud " +
            std::to_string(size) + " across with " +
            std::to_string(static_cast<long long>(samples)) +
            " samples; reduce it or set_NumberOfSamples()");
    }
}

}  // namespace pclcompat
