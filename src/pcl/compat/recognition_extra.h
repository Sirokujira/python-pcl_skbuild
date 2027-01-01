// The rest of pcl/recognition behind Cython-expressible names:
// CRHAlignment, TrimmedICP, the organized-scene occlusion filters,
// ObjRecRANSAC, ImplicitShapeModelEstimation, LineRGBD and DOTMOD.
//
// Each one hides a type Cython cannot state (Eigen fixed-size matrices
// in aligned vectors, std::list<Output>, Histogram<153>, MaskMap /
// RegionXY by reference) and returns flat vectors instead. Several also
// absorb an upstream fault, all measured in plain C++ against 1.14:
//
// - ImplicitShapeModelEstimation casts its feature estimator to
//   FeatureFromNormals and calls through the result unchecked, so a
//   spin-image estimator (a plain Feature) segfaults; the tutorial's
//   FPFH into Histogram<153> fills 33 of the 153 values. ShapeModel uses
//   FPFH with 51 + 51 + 51 subdivisions, which fills them all.
// - Its alignYCoordWithNormal() divides by |(ny, nz)| and |(nx, ny)|, so
//   a normal exactly along x or z (any box face) gives a NaN vote, and
//   NaN normals are used as given; NaN votes then reach the kd-tree of
//   the mean-shift peak search. ShapeModel drops non-finite points and
//   tilts axis-aligned normals by 0.1 degree, as PCL already treats
//   normals near those axes.
// - Its calculateSigmas() takes the largest DOT PRODUCT between two
//   points as the object's size, so sigma depends on where the training
//   cloud sits relative to the origin. ShapeModel passes diameter / 10
//   (the stated rule of thumb), with the diameter twice the largest
//   distance from the centroid.
// - Its model loader reads with `>>`, which libc++ fails on the first
//   subnormal float (learned weights underflow routinely), leaving the
//   rest of the model zero and returning true; ShapeModel reads the same
//   format with strtof and refuses a file that does not hold a model.
// - implicit_shape_model.h includes Eigen's private
//   <Eigen/src/Core/Matrix.h> before <Eigen/Core>, which only compiles
//   when something included Eigen first; this header does.
// - LineRGBD::createAndAddTemplate computes the template's 3-D box from
//   whatever cloud it is given; the modalities need the whole organized
//   frame, the box needs only the object, so TemplateMatcher hands it
//   the masked points.
// - DOTMOD measures its template size and anchor in PIXELS (the docs do
//   not say) and reads up to half a bin past the template window with
//   no bounds check; DotMatcher refuses windows that do not fit.
// - ColorGradientDOTModality, its only modality, computes
//   `constexpr float pi = std::tan(1.0f)*4;` -- 6.23 (atan was meant),
//   so every gradient angle comes out scaled by 0.504 -- and std::tan
//   is not constexpr, so clang rejects the header at its definition
//   (GCC folds it as an extension; the Homebrew build failed on it).
//   1.11 through master. ColourGradientDOT is that class copied with pi
//   right and nothing else changed; it never reads the template mask,
//   and neither did PCL's.
#pragma once

#include <Eigen/Core>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <pcl/common/centroid.h>
#include <pcl/features/fpfh.h>
#include <pcl/features/impl/fpfh.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/recognition/crh_alignment.h>
#include <pcl/recognition/dot_modality.h>
#include <pcl/recognition/dotmod.h>
#include <pcl/recognition/point_types.h>
#include <pcl/recognition/quantized_map.h>
#include <pcl/recognition/hv/occlusion_reasoning.h>
#include <pcl/recognition/implicit_shape_model.h>
#include <pcl/recognition/linemod/line_rgbd.h>
#include <pcl/recognition/ransac_based/obj_rec_ransac.h>
#include <pcl/recognition/ransac_based/trimmed_icp.h>

// CRHAlignment calls pcl_common's kiss_fft, built with float; VTK's CMake
// target exports kiss_fft_scalar=double to its consumers, and
// src/pcl/CMakeLists.txt undoes that for every module. Measured before
// that: the same histograms gave the right roll in plain C++ and five
// wrong ones from Python.
static_assert(sizeof(kiss_fft_cpx) == 2 * sizeof(float),
              "kiss_fft_scalar must be float, as in pcl_common");

namespace pclcompat {

using RecCloud = pcl::PointCloud<pcl::PointXYZ>;
using RecNormals = pcl::PointCloud<pcl::Normal>;
using RecColourCloud = pcl::PointCloud<pcl::PointXYZRGBA>;

inline void appendColumnMajor(const Eigen::Matrix4f& m, std::vector<float>& out) {
    const float* data = m.data();
    out.insert(out.end(), data, data + 16);
}

inline Eigen::Matrix4f fromColumnMajor(const float* in16) {
    Eigen::Matrix4f m;
    float* data = m.data();
    for (int i = 0; i < 16; ++i) {
        data[i] = in16[i];
    }
    return m;
}

// --- CRHAlignment -------------------------------------------------------------

/// Candidate rigid transforms taking the input view onto the target view
/// from their CRH histograms (90 values each, as CRHEstimation returns
/// them) and centroids; column-major 4x4 each, best first. Returns how
/// many.
inline int crhAlign(const std::vector<float>& input_crh,
                    const std::vector<float>& target_crh,
                    const float* input_centroid, const float* target_centroid,
                    std::vector<float>& transforms) {
    pcl::PointCloud<pcl::Histogram<90>> input(1, 1), target(1, 1);
    for (int i = 0; i < 90; ++i) {
        input[0].histogram[i] = input_crh[i];
        target[0].histogram[i] = target_crh[i];
    }
    Eigen::Vector3f c_input(input_centroid[0], input_centroid[1],
                            input_centroid[2]);
    Eigen::Vector3f c_target(target_centroid[0], target_centroid[1],
                             target_centroid[2]);
    pcl::CRHAlignment<pcl::PointXYZ, 90> alignment;
    alignment.setInputAndTargetCentroids(c_input, c_target);
    alignment.align(input, target);
    std::vector<Eigen::Matrix4f, Eigen::aligned_allocator<Eigen::Matrix4f>> found;
    alignment.getTransforms(found);
    transforms.clear();
    for (const auto& m : found) {
        appendColumnMajor(m, transforms);
    }
    return static_cast<int>(found.size());
}

// --- TrimmedICP ---------------------------------------------------------------

/// pcl::recognition::TrimmedICP: refine `guess_and_result` (column-major
/// 4x4, source -> target) using only the `num_points` source points
/// closest to the target each round, until an iteration lowers the
/// energy by less than 1 - `ratio`.
inline void trimmedICP(const std::shared_ptr<RecCloud>& source,
                       const std::shared_ptr<RecCloud>& target, int num_points,
                       float ratio, float* guess_and_result) {
    pcl::recognition::TrimmedICP<pcl::PointXYZ, float> icp;
    icp.init(target);
    icp.setNewToOldEnergyRatio(ratio);
    Eigen::Matrix4f m = fromColumnMajor(guess_and_result);
    icp.align(*source, num_points, m);
    const float* data = m.data();
    for (int i = 0; i < 16; ++i) {
        guess_and_result[i] = data[i];
    }
}

// --- occlusion reasoning --------------------------------------------------------

/// The points of `cloud` an organized `scene` does not hide (or, with
/// `occluded`, the ones it does), projecting with focal length `f`
/// about the image centre: pcl::occlusion_reasoning::filter and
/// getOccludedCloud.
inline void occlusionFilter(const std::shared_ptr<RecCloud>& scene,
                            const std::shared_ptr<RecCloud>& cloud, float f,
                            float threshold, bool check_invalid_depth,
                            bool occluded, RecCloud& out) {
    RecCloud::Ptr organized = scene;
    RecCloud::Ptr points = cloud;
    RecCloud::Ptr result =
        occluded ? pcl::occlusion_reasoning::getOccludedCloud<pcl::PointXYZ,
                                                               pcl::PointXYZ>(
                       organized, points, f, threshold, check_invalid_depth)
                 : pcl::occlusion_reasoning::filter<pcl::PointXYZ, pcl::PointXYZ>(
                       organized, points, f, threshold, check_invalid_depth);
    out = *result;
}

// --- ZBuffering ------------------------------------------------------------------

/// pcl::occlusion_reasoning::ZBuffering, corrected: a depth image of an
/// unorganized scene, and the points of a model it does not hide. PCL's
/// (1.11 through master) fills (w/2 - 0.5) * (h/2 - 0.5) of its w * h
/// buffer with NaN and leaves the rest uninitialised, compares against
/// depth_[u * h + v] but writes depth_[u * w + v] (and smooths with the
/// latter), so a non-square image loses or misplaces depths -- 21 of 96
/// visible points kept in plain C++ -- and it leaks the buffer on a
/// second computeDepthMap. Here the buffer is one layout throughout,
/// fully initialised and owned, points at or behind the camera (z <= 0)
/// are ignored rather than projected through it, and smoothing clips its
/// window at the border instead of blanking the border pixels.
/// Projection, focal estimate and the visibility test are PCL's.
class DepthBuffer {
public:
    DepthBuffer(int width, int height, float focal)
        : w_(width), h_(height), f_(focal) {}

    void computeDepthMap(const RecCloud& scene, bool compute_focal,
                         bool smooth, int wsize) {
        if (compute_focal) {
            float max_c = 0.0f;
            for (const auto& p : scene) {
                if (std::isfinite(p.z) && p.z > 0 && std::isfinite(p.x) &&
                    std::isfinite(p.y)) {
                    max_c = std::max({max_c, std::abs(p.x / p.z),
                                      std::abs(p.y / p.z)});
                }
            }
            if (!(max_c > 0)) {
                throw std::invalid_argument(
                    "no scene point off the optical axis to fit a focal "
                    "length to");
            }
            f_ = (static_cast<float>(w_) / 2.0f - 0.5f) / max_c;
        }
        depth_.assign(static_cast<std::size_t>(w_) * h_,
                      std::numeric_limits<float>::quiet_NaN());
        for (const auto& p : scene) {
            int u, v;
            if (!project(p, u, v)) {
                continue;
            }
            float& d = depth_[static_cast<std::size_t>(u) * h_ + v];
            if (!std::isfinite(d) || p.z < d) {
                d = p.z;
            }
        }
        if (smooth) {
            const int half = wsize / 2;
            std::vector<float> out(depth_.size(),
                                   std::numeric_limits<float>::quiet_NaN());
            for (int u = 0; u < w_; ++u) {
                for (int v = 0; v < h_; ++v) {
                    float best = std::numeric_limits<float>::infinity();
                    for (int a = std::max(0, u - half);
                         a <= std::min(w_ - 1, u + half); ++a) {
                        for (int b = std::max(0, v - half);
                             b <= std::min(h_ - 1, v + half); ++b) {
                            const float d =
                                depth_[static_cast<std::size_t>(a) * h_ + b];
                            if (std::isfinite(d) && d < best) {
                                best = d;
                            }
                        }
                    }
                    if (std::isfinite(best)) {
                        out[static_cast<std::size_t>(u) * h_ + v] = best;
                    }
                }
            }
            depth_.swap(out);
        }
    }

    /// Indices of the model points within `threshold` of the depth at
    /// their pixel or in front of it; a point outside the image or over a
    /// pixel with no depth is dropped, as PCL does.
    void filter(const RecCloud& model, float threshold,
                std::vector<int>& kept) const {
        if (depth_.empty()) {
            throw std::logic_error("computeDepthMap first");
        }
        kept.clear();
        for (std::size_t i = 0; i < model.size(); ++i) {
            int u, v;
            if (!project(model[i], u, v)) {
                continue;
            }
            const float d = depth_[static_cast<std::size_t>(u) * h_ + v];
            if (std::isfinite(d) && model[i].z - threshold <= d) {
                kept.push_back(static_cast<int>(i));
            }
        }
    }

    float getFocal() const { return f_; }

    /// The depth image, row-major (height x width); NaN where empty.
    void getDepthMap(std::vector<float>& out) const {
        out.assign(static_cast<std::size_t>(w_) * h_,
                   std::numeric_limits<float>::quiet_NaN());
        for (int u = 0; u < w_ && !depth_.empty(); ++u) {
            for (int v = 0; v < h_; ++v) {
                out[static_cast<std::size_t>(v) * w_ + u] =
                    depth_[static_cast<std::size_t>(u) * h_ + v];
            }
        }
    }

private:
    bool project(const pcl::PointXYZ& p, int& u, int& v) const {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !(p.z > 0)) {
            return false;
        }
        u = static_cast<int>(f_ * p.x / p.z + static_cast<float>(w_) / 2.0f - 0.5f);
        v = static_cast<int>(f_ * p.y / p.z + static_cast<float>(h_) / 2.0f - 0.5f);
        return u >= 0 && v >= 0 && u < w_ && v < h_;
    }

    int w_, h_;
    float f_;
    std::vector<float> depth_;  // depth_[u * h + v], as PCL reads it
};

// --- ObjRecRANSAC ----------------------------------------------------------------

/// The size of an ORROctreeZProjection, which its build() loses: it writes
/// the pixel coordinates of each octree leaf into num_pixels_x_ and
/// num_pixels_y_ themselves (1.11 through 1.15), so they end up being the
/// last leaf's. getPixel() then knows nothing beyond that leaf, and
/// clear() frees only the part before it.
struct ProjectionSize : pcl::recognition::ORROctreeZProjection {
    static void restore(pcl::recognition::ORROctreeZProjection& image) {
        // Through pointers to members, as the object is not one of ours.
        using Self = ProjectionSize;
        const float size = image.*(&Self::pixel_size_);
        image.*(&Self::num_pixels_x_) =
            static_cast<int>(image.*(&Self::extent_x_) / size + 0.5f);
        image.*(&Self::num_pixels_y_) =
            static_cast<int>(image.*(&Self::extent_y_) / size + 0.5f);
    }
};

/// ObjRecRANSAC whose recognize() restores the size above, and deletes the
/// bounded objects PCL leaves behind. With PCL's, an object further along
/// x or y than the scene's last point is never found: the same scene gave
/// confidence 0.64, 0.2 or nothing depending on the order of its points.
/// The steps are PCL's own, in full recognition mode.
class CompleteObjRecRANSAC : public pcl::recognition::ObjRecRANSAC {
public:
    using pcl::recognition::ObjRecRANSAC::ObjRecRANSAC;

    void recognizeAll(const PointCloudIn& scene, const PointCloudN& normals,
                      std::list<Output>& found, double success_probability) {
        using namespace pcl::recognition;
        clearTestData();
        scene_octree_.build(scene, voxel_size_, &normals);
        std::vector<ORROctree::Node*>& leaves = scene_octree_.getFullLeaves();
        if (leaves.empty()) {
            return;     // no point has a normal
        }
        scene_octree_proj_.build(scene_octree_, abs_zdist_thresh_,
                                 abs_zdist_thresh_);
        ProjectionSize::restore(scene_octree_proj_);

        scene_octree_points_ = PointCloudIn::Ptr(new PointCloudIn());
        scene_octree_.getFullLeavesPoints(*scene_octree_points_);
        if (do_icp_hypotheses_refinement_) {
            trimmed_icp_.init(scene_octree_points_);
            trimmed_icp_.setNewToOldEnergyRatio(0.99f);
        }

        const int iterations =
            std::min(computeNumberOfIterations(
                         success_probability >= 1.0 ? 0.99
                                                    : success_probability),
                     static_cast<int>(leaves.size()));
        sampleOrientedPointPairs(iterations, leaves,
                                 sampled_oriented_point_pairs_);

        std::list<HypothesisBase> candidates;
        const int count =
            generateHypotheses(sampled_oriented_point_pairs_, candidates);
        HypothesisOctree grouped;
        groupHypotheses(candidates, count, transform_space_, grouped);
        candidates.clear();

        ORRGraph<Hypothesis> close;
        buildGraphOfCloseHypotheses(grouped, close);
        filterGraphOfCloseHypotheses(close, accepted_hypotheses_);
        close.clear();

        std::vector<std::unique_ptr<BVHH::BoundedObject>> owner;
        std::vector<BVHH::BoundedObject*> objects;
        for (auto& hypothesis : accepted_hypotheses_) {
            owner.emplace_back(new BVHH::BoundedObject(&hypothesis));
            objects.push_back(owner.back().get());
            hypothesis.computeCenterOfMass(objects.back()->getCentroid());
            hypothesis.computeBounds(objects.back()->getBounds());
        }
        BVHH tree;
        tree.build(objects);
        ORRGraph<Hypothesis*> conflicts;
        buildGraphOfConflictingHypotheses(tree, conflicts);
        filterGraphOfConflictingHypotheses(conflicts, found);
        clearTestData();
    }
};

/// The recogniser above with its outputs flattened.
class ObjectRecognizer {
public:
    ObjectRecognizer(float pair_width, float voxel_size)
        : rec_(pair_width, voxel_size) {}

    bool addModel(const RecCloud& points, const RecNormals& normals,
                  const std::string& name) {
        return rec_.addModel(points, normals, name);
    }

    void setMaxCoplanarityAngleDegrees(float degrees) {
        rec_.setMaxCoplanarityAngleDegrees(degrees);
    }
    void setSceneBoundsEnlargementFactor(float factor) {
        rec_.setSceneBoundsEnlargementFactor(factor);
    }
    void ignoreCoplanarPointPairs(bool on) {
        if (on) {
            rec_.ignoreCoplanarPointPairsOn();
        } else {
            rec_.ignoreCoplanarPointPairsOff();
        }
    }
    void icpHypothesesRefinement(bool on) {
        if (on) {
            rec_.icpHypothesesRefinementOn();
        } else {
            rec_.icpHypothesesRefinementOff();
        }
    }

    /// One name, column-major 4x4 (model -> scene) and confidence per
    /// recognised object.
    void recognize(const RecCloud& scene, const RecNormals& normals,
                   double success_probability, std::vector<std::string>& names,
                   std::vector<float>& transforms,
                   std::vector<float>& confidences) {
        std::list<pcl::recognition::ObjRecRANSAC::Output> found;
        rec_.recognizeAll(scene, normals, found, success_probability);
        names.clear();
        transforms.clear();
        confidences.clear();
        for (const auto& o : found) {
            // rigid_transform_ is the rotation row by row, then the
            // translation
            Eigen::Matrix4f m = Eigen::Matrix4f::Identity();
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    m(r, c) = o.rigid_transform_[3 * r + c];
                }
                m(r, 3) = o.rigid_transform_[9 + r];
            }
            names.push_back(o.object_name_);
            appendColumnMajor(m, transforms);
            confidences.push_back(o.match_confidence_);
        }
    }

private:
    CompleteObjRecRANSAC rec_;
};

// --- ImplicitShapeModelEstimation ------------------------------------------------

/// pcl::ism::ImplicitShapeModelEstimation on PointXYZ with FPFH words,
/// plus its model (see the header comment for what it corrects).
class ShapeModel {
    using Histogram = pcl::Histogram<153>;

    struct Estimation
        : pcl::ism::ImplicitShapeModelEstimation<153, pcl::PointXYZ, pcl::Normal> {
        /// How many descriptors training would cluster. The k-means reads
        /// a single one as 153 points of one dimension and indexes past
        /// the matrix, and none at all the same way.
        std::size_t countDescriptors() {
            std::vector<Histogram> histograms;
            std::vector<LocationInfo, Eigen::aligned_allocator<LocationInfo>>
                locations;
            this->extractDescriptors(histograms, locations);
            return histograms.size();
        }
    };

public:
    ShapeModel() : model_(new pcl::features::ISMModel) {}

    void setFeatureRadius(double radius) { feature_radius_ = radius; }
    void setSamplingSize(float size) { ism_.setSamplingSize(size); }
    void setNumberOfClusters(unsigned int n) { ism_.setNumberOfClusters(n); }
    void setNVotState(bool on) { ism_.setNVotState(on); }

    /// Store one training object (non-finite points dropped); returns how
    /// many points were kept.
    std::size_t addTrainingCloud(const RecCloud& points, const RecNormals& normals,
                                 unsigned int class_id) {
        auto p = std::make_shared<RecCloud>();
        auto n = std::make_shared<RecNormals>();
        clean(points, normals, *p, *n);
        if (!p->empty()) {
            clouds_.push_back(p);
            normals_.push_back(n);
            classes_.push_back(class_id);
        }
        return p->size();
    }

    std::size_t numberOfTrainingClouds() const { return clouds_.size(); }

    /// Train; `sigmas` (one per class) empty means diameter / 10 per
    /// class, averaged over its objects.
    bool train(const std::vector<float>& sigmas) {
        if (clouds_.empty()) {
            return false;
        }
        configureEstimator();
        ism_.setTrainingClouds(clouds_);
        ism_.setTrainingNormals(normals_);
        ism_.setTrainingClasses(classes_);
        ism_.setSigmaDists(sigmas.empty() ? defaultSigmas() : sigmas);
        if (ism_.countDescriptors() < 2) {
            throw std::runtime_error(
                "the training clouds give fewer than two descriptors: use "
                "denser clouds, a larger feature_radius or a smaller "
                "sampling_size");
        }
        model_.reset(new pcl::features::ISMModel);
        return ism_.trainISM(model_);
    }

    unsigned int numberOfClasses() const { return model_->number_of_classes_; }
    unsigned int numberOfClusters() const { return model_->number_of_clusters_; }
    unsigned int numberOfVisualWords() const {
        return model_->number_of_visual_words_;
    }
    std::vector<float> sigmas() const { return model_->sigmas_; }

    /// Peaks of the votes for `class_id` as x, y, z, density, strongest
    /// first; `sigma` <= 0 takes the model's for that class.
    void findObjects(const RecCloud& scene, const RecNormals& normals,
                     int class_id, double non_maxima_radius, double sigma,
                     std::vector<float>& peaks) {
        peaks.clear();
        configureEstimator();
        auto p = std::make_shared<RecCloud>();
        auto n = std::make_shared<RecNormals>();
        clean(scene, normals, *p, *n);
        if (p->empty()) {
            return;
        }
        auto votes = ism_.findObjects(model_, p, n, class_id);
        if (votes->getNumberOfVotes() == 0) {
            return;
        }
        if (sigma <= 0) {
            sigma = model_->sigmas_[class_id];
        }
        std::vector<pcl::ISMPeak, Eigen::aligned_allocator<pcl::ISMPeak>> found;
        votes->findStrongestPeaks(found, class_id, non_maxima_radius, sigma);
        for (const auto& peak : found) {
            if (!std::isfinite(peak.x) || !std::isfinite(peak.y) ||
                !std::isfinite(peak.z) || !std::isfinite(peak.density)) {
                continue;
            }
            peaks.push_back(peak.x);
            peaks.push_back(peak.y);
            peaks.push_back(peak.z);
            peaks.push_back(static_cast<float>(peak.density));
        }
    }

    bool save(std::string path) { return model_->saveModelToFile(path); }

    /// Load a model; the search over words uses the estimator's cluster
    /// count, so it follows the file's.
    bool load(std::string path) {
        auto loaded = std::make_shared<pcl::features::ISMModel>();
        if (!readModel(path, *loaded)) {
            return false;
        }
        model_ = loaded;
        ism_.setNumberOfClusters(model_->number_of_clusters_);
        return true;
    }

private:
    /// ISMModel::loadModelFromfile's format, read so that it loads the
    /// same everywhere and fails when the file does not hold a model.
    /// PCL reads it with `>>`, and libc++ sets failbit on a subnormal
    /// float (ERANGE) -- learned weights underflow into that range
    /// routinely -- after which every read fails and the rest of the
    /// model stays zero while `true` is returned (macOS; the same file
    /// loads under libstdc++). strtof takes subnormals; a short, garbled
    /// or inconsistent file is refused, as is one of other than 153-value
    /// words, which the search here would read past.
    static bool readModel(const std::string& path,
                          pcl::features::ISMModel& model) {
        std::ifstream in(path);
        if (!in) {
            return false;
        }
        const std::vector<std::string> tokens{
            std::istream_iterator<std::string>(in),
            std::istream_iterator<std::string>()};
        std::size_t at = 0;
        auto count = [&](unsigned int& out) {
            if (at >= tokens.size() || tokens[at][0] == '-') {
                return false;
            }
            const char* text = tokens[at].c_str();
            char* end = nullptr;
            errno = 0;
            const unsigned long v = std::strtoul(text, &end, 10);
            if (end == text || *end != '\0' || errno == ERANGE ||
                v > std::numeric_limits<unsigned int>::max()) {
                return false;
            }
            out = static_cast<unsigned int>(v);
            ++at;
            return true;
        };
        auto value = [&](float& out) {
            if (at >= tokens.size()) {
                return false;
            }
            const char* text = tokens[at].c_str();
            char* end = nullptr;
            out = std::strtof(text, &end);
            if (end == text || *end != '\0') {
                return false;
            }
            ++at;
            return true;
        };
        unsigned int classes = 0, words = 0, clusters = 0, dims = 0;
        if (!count(classes) || !count(words) || !count(clusters) ||
            !count(dims) || dims != 153) {
            return false;
        }
        // what the counts promise, checked before allocating for them
        const double promised = double(classes) * clusters + 5.0 * words +
                                classes + double(clusters) * dims + clusters;
        if (promised > double(tokens.size() - at)) {
            return false;
        }
        model.reset();
        model.number_of_classes_ = classes;
        model.number_of_visual_words_ = words;
        model.number_of_clusters_ = clusters;
        model.descriptors_dimension_ = dims;
        model.statistical_weights_.assign(classes,
                                          std::vector<float>(clusters, 0.f));
        for (auto& row : model.statistical_weights_) {
            for (float& w : row) {
                if (!value(w)) {
                    return false;
                }
            }
        }
        model.learned_weights_.assign(words, 0.f);
        for (float& w : model.learned_weights_) {
            if (!value(w)) {
                return false;
            }
        }
        model.classes_.assign(words, 0);
        for (unsigned int& c : model.classes_) {
            if (!count(c) || c >= classes) {
                return false;
            }
        }
        model.sigmas_.assign(classes, 0.f);
        for (float& sigma : model.sigmas_) {
            if (!value(sigma)) {
                return false;
            }
        }
        float v = 0.f;
        model.directions_to_center_.resize(words, 3);
        for (unsigned int w = 0; w < words; ++w) {
            for (int d = 0; d < 3; ++d) {
                if (!value(v)) {
                    return false;
                }
                model.directions_to_center_(w, d) = v;
            }
        }
        model.clusters_centers_.resize(clusters, dims);
        for (unsigned int k = 0; k < clusters; ++k) {
            for (unsigned int d = 0; d < dims; ++d) {
                if (!value(v)) {
                    return false;
                }
                model.clusters_centers_(k, d) = v;
            }
        }
        model.clusters_.assign(clusters, {});
        for (auto& cluster : model.clusters_) {
            unsigned int size = 0;
            if (!count(size) || size > tokens.size() - at) {
                return false;
            }
            cluster.assign(size, 0);
            for (unsigned int& word : cluster) {
                if (!count(word) || word >= words) {
                    return false;
                }
            }
        }
        return at == tokens.size();
    }

    void configureEstimator() {
        auto fpfh = std::make_shared<
            pcl::FPFHEstimation<pcl::PointXYZ, pcl::Normal, Histogram>>();
        fpfh->setNrSubdivisions(51, 51, 51);
        fpfh->setRadiusSearch(feature_radius_);
        ism_.setFeatureEstimator(fpfh);
    }

    static void clean(const RecCloud& points, const RecNormals& normals,
                      RecCloud& p, RecNormals& n) {
        const float tilt = std::sin(0.1f * static_cast<float>(M_PI) / 180.f);
        const std::size_t count = std::min(points.size(), normals.size());
        for (std::size_t i = 0; i < count; ++i) {
            const auto& q = points[i];
            pcl::Normal m = normals[i];
            if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) ||
                !std::isfinite(m.normal_x) || !std::isfinite(m.normal_y) ||
                !std::isfinite(m.normal_z)) {
                continue;
            }
            Eigen::Vector3f v(m.normal_x, m.normal_y, m.normal_z);
            if (v.norm() < 1e-6f) {
                continue;
            }
            v.normalize();
            if (std::hypot(v[1], v[2]) < tilt || std::hypot(v[0], v[1]) < tilt) {
                v[1] += tilt;
                v.normalize();
            }
            m.normal_x = v[0];
            m.normal_y = v[1];
            m.normal_z = v[2];
            p.push_back(q);
            n.push_back(m);
        }
    }

    std::vector<float> defaultSigmas() const {
        unsigned int count = 0;
        for (unsigned int c : classes_) {
            count = std::max(count, c + 1);
        }
        std::vector<float> sum(count, 0.f), objects(count, 0.f);
        for (std::size_t i = 0; i < clouds_.size(); ++i) {
            Eigen::Vector4f centroid;
            pcl::compute3DCentroid(*clouds_[i], centroid);
            float radius = 0.f;
            for (const auto& q : *clouds_[i]) {
                radius = std::max(radius,
                                  (q.getVector3fMap() - centroid.head<3>()).norm());
            }
            sum[classes_[i]] += 2.f * radius / 10.f;
            objects[classes_[i]] += 1.f;
        }
        for (unsigned int c = 0; c < count; ++c) {
            sum[c] = objects[c] > 0 ? sum[c] / objects[c] : 0.f;
        }
        return sum;
    }

    Estimation ism_;
    pcl::features::ISMModel::Ptr model_;
    double feature_radius_ = 0.05;
    std::vector<RecCloud::Ptr> clouds_;
    std::vector<RecNormals::Ptr> normals_;
    std::vector<unsigned int> classes_;
};

// --- LineRGBD ----------------------------------------------------------------------

/// pcl::LineRGBD (LINEMOD on colour gradients and surface normals) on
/// organized PointXYZRGBA frames.
class TemplateMatcher {
public:
    /// A template from an organized frame: `mask` is height * width bytes
    /// (non-zero on the object), the region its bounding rectangle.
    int addTemplate(const std::shared_ptr<RecColourCloud>& frame,
                    const std::vector<unsigned char>& mask, int x, int y,
                    int width, int height, std::size_t object_id) {
        lr_.setInputCloud(frame);
        lr_.setInputColors(frame);
        pcl::MaskMap map(frame->width, frame->height);
        RecColourCloud object;
        for (std::size_t v = 0; v < frame->height; ++v) {
            for (std::size_t u = 0; u < frame->width; ++u) {
                const bool on = mask[v * frame->width + u] != 0;
                map(u, v) = on ? 1 : 0;
                if (on) {
                    object.push_back((*frame)(u, v));
                }
            }
        }
        pcl::RegionXY region;
        region.x = x;
        region.y = y;
        region.width = width;
        region.height = height;
        return lr_.createAndAddTemplate(object, object_id, map, map, region);
    }

    void setDetectionThreshold(float t) { lr_.setDetectionThreshold(t); }
    void setGradientMagnitudeThreshold(float t) {
        lr_.setGradientMagnitudeThreshold(t);
    }
    void setIntersectionVolumeThreshold(float t) {
        lr_.setIntersectionVolumeThreshold(t);
    }

    /// Per detection: template id, object id, response, region (x, y,
    /// width, height) and 3-D box (x, y, z, width, height, depth).
    void detect(const std::shared_ptr<RecColourCloud>& frame, bool semi_scale,
                float min_scale, float max_scale, float scale_multiplier,
                std::vector<int>& template_ids, std::vector<int>& object_ids,
                std::vector<float>& responses, std::vector<int>& regions,
                std::vector<float>& boxes) {
        lr_.setInputCloud(frame);
        lr_.setInputColors(frame);
        std::vector<pcl::LineRGBD<pcl::PointXYZRGBA, pcl::PointXYZRGBA>::Detection> found;
        if (semi_scale) {
            lr_.detectSemiScaleInvariant(found, min_scale, max_scale,
                                         scale_multiplier);
        } else {
            lr_.detect(found);
        }
        template_ids.clear();
        object_ids.clear();
        responses.clear();
        regions.clear();
        boxes.clear();
        for (const auto& d : found) {
            template_ids.push_back(static_cast<int>(d.template_id));
            object_ids.push_back(static_cast<int>(d.object_id));
            responses.push_back(d.response);
            regions.insert(regions.end(), {d.region.x, d.region.y, d.region.width,
                                           d.region.height});
            boxes.insert(boxes.end(),
                         {d.bounding_box.x, d.bounding_box.y, d.bounding_box.z,
                          d.bounding_box.width, d.bounding_box.height,
                          d.bounding_box.depth});
        }
    }

private:
    pcl::LineRGBD<pcl::PointXYZRGBA, pcl::PointXYZRGBA> lr_;
};

// --- DOTMOD --------------------------------------------------------------------------

/// pcl::ColorGradientDOTModality<PointXYZRGBA> (color_gradient_dot_modality.h),
/// copied with pi = 3.14159... instead of 4 tan(1); see the header
/// comment for why it cannot be included.
class ColourGradientDOT : public pcl::DOTModality {
public:
    explicit ColourGradientDOT(std::size_t bin_size) : bin_size_(bin_size) {}

    void setGradientMagnitudeThreshold(float t) { gradient_magnitude_threshold_ = t; }
    void setInputCloud(const std::shared_ptr<const RecColourCloud>& cloud) {
        input_ = cloud;
    }

    void processInputData() {
        computeMaxColorGradients();
        computeDominantQuantizedGradients();
    }

    pcl::QuantizedMap& getDominantQuantizedMap() override { return dominant_; }

    pcl::QuantizedMap computeInvariantQuantizedMap(const pcl::MaskMap&,
                                                   const pcl::RegionXY& region) override {
        const std::size_t input_width = input_->width;
        const std::size_t input_height = input_->height;
        const std::size_t sub_start_x = region.x / bin_size_;
        const std::size_t sub_start_y = region.y / bin_size_;
        const std::size_t sub_width = region.width / bin_size_;
        const std::size_t sub_height = region.height / bin_size_;

        pcl::QuantizedMap map;
        map.resize(sub_width, sub_height);
        constexpr std::size_t num_gradient_bins = 7;
        constexpr std::size_t max_num_of_gradients = 7;
        const float divisor = 180.0f / (num_gradient_bins - 1.0f);
        float local_max_gradient = 0.0f;
        unsigned char* peak_pointer = map.getData();

        for (std::size_t row_bin_index = 0; row_bin_index < sub_height; ++row_bin_index) {
            for (std::size_t col_bin_index = 0; col_bin_index < sub_width; ++col_bin_index) {
                std::vector<std::size_t> x_coordinates;
                std::vector<std::size_t> y_coordinates;
                std::vector<float> values;
                const int half = static_cast<int>(bin_size_) / 2;
                for (int row_pixel_index = -half; row_pixel_index <= half;
                     row_pixel_index += half) {
                    const std::size_t y_position =
                        row_pixel_index + (sub_start_y + row_bin_index) * bin_size_;
                    if (y_position >= input_height) {
                        continue;
                    }
                    for (int col_pixel_index = -half; col_pixel_index <= half;
                         col_pixel_index += half) {
                        const std::size_t x_position =
                            col_pixel_index + (sub_start_x + col_bin_index) * bin_size_;
                        std::size_t counter = 0;
                        if (x_position >= input_width) {
                            continue;
                        }
                        local_max_gradient = 0.0f;
                        for (std::size_t r = 0; r < bin_size_; ++r) {
                            for (std::size_t c = 0; c < bin_size_; ++c) {
                                local_max_gradient = std::max(
                                    local_max_gradient,
                                    color_gradients_(c + x_position, r + y_position).magnitude);
                            }
                        }
                        // the strongest gradients first, each taken once
                        while (true) {
                            float max_gradient = 0.0f;
                            std::size_t max_x = 0;
                            std::size_t max_y = 0;
                            for (std::size_t r = 0; r < bin_size_; ++r) {
                                for (std::size_t c = 0; c < bin_size_; ++c) {
                                    const float magnitude =
                                        color_gradients_(c + x_position, r + y_position)
                                            .magnitude;
                                    if (magnitude > max_gradient) {
                                        max_gradient = magnitude;
                                        max_x = c;
                                        max_y = r;
                                    }
                                }
                            }
                            if (local_max_gradient < gradient_magnitude_threshold_ ||
                                counter >= max_num_of_gradients) {
                                break;
                            }
                            ++counter;
                            const auto angle = static_cast<std::size_t>(
                                180 +
                                color_gradients_(max_x + x_position, max_y + y_position).angle +
                                0.5f);
                            const auto bin_index = static_cast<std::size_t>(
                                (angle >= 180 ? angle - 180 : angle) / divisor);
                            *peak_pointer |= 1 << bin_index;
                            x_coordinates.push_back(max_x + x_position);
                            y_coordinates.push_back(max_y + y_position);
                            values.push_back(max_gradient);
                            color_gradients_(max_x + x_position, max_y + y_position).magnitude =
                                -1.0f;
                        }
                        for (std::size_t i = 0; i < values.size(); ++i) {
                            color_gradients_(x_coordinates[i], y_coordinates[i]).magnitude =
                                values[i];
                        }
                    }
                }
                if (*peak_pointer == 0) {
                    *peak_pointer |= 1 << 7;
                }
                ++peak_pointer;
            }
        }
        return map;
    }

private:
    void computeMaxColorGradients() {
        const int width = input_->width;
        const int height = input_->height;
        color_gradients_.resize(width * height);
        color_gradients_.width = width;
        color_gradients_.height = height;
        const float pi = 3.14159265358979323846f;
        for (int row = 0; row < height - 2; ++row) {
            for (int col = 0; col < width - 2; ++col) {
                const auto& p0 = (*input_)[row * width + col];
                const auto& pc = (*input_)[row * width + col + 2];
                const auto& pr = (*input_)[(row + 2) * width + col];
                const float r_dx = static_cast<float>(pc.r) - p0.r;
                const float g_dx = static_cast<float>(pc.g) - p0.g;
                const float b_dx = static_cast<float>(pc.b) - p0.b;
                const float r_dy = static_cast<float>(pr.r) - p0.r;
                const float g_dy = static_cast<float>(pr.g) - p0.g;
                const float b_dy = static_cast<float>(pr.b) - p0.b;
                const float sqr_mag_r = r_dx * r_dx + r_dy * r_dy;
                const float sqr_mag_g = g_dx * g_dx + g_dy * g_dy;
                const float sqr_mag_b = b_dx * b_dx + b_dy * b_dy;
                pcl::GradientXY gradient;
                gradient.x = static_cast<float>(col);
                gradient.y = static_cast<float>(row);
                if (sqr_mag_r > sqr_mag_g && sqr_mag_r > sqr_mag_b) {
                    gradient.magnitude = std::sqrt(sqr_mag_r);
                    gradient.angle = std::atan2(r_dy, r_dx) * 180.0f / pi;
                } else if (sqr_mag_g > sqr_mag_b) {
                    gradient.magnitude = std::sqrt(sqr_mag_g);
                    gradient.angle = std::atan2(g_dy, g_dx) * 180.0f / pi;
                } else {
                    gradient.magnitude = std::sqrt(sqr_mag_b);
                    gradient.angle = std::atan2(b_dy, b_dx) * 180.0f / pi;
                }
                color_gradients_(col + 1, row + 1) = gradient;
            }
        }
    }

    void computeDominantQuantizedGradients() {
        const std::size_t output_width = input_->width / bin_size_;
        const std::size_t output_height = input_->height / bin_size_;
        dominant_.resize(output_width, output_height);
        constexpr std::size_t num_gradient_bins = 7;
        const float divisor = 180.0f / (num_gradient_bins - 1.0f);
        unsigned char* peak_pointer = dominant_.getData();
        std::fill_n(peak_pointer, output_width * output_height, 0);
        for (std::size_t row_bin = 0; row_bin < output_height; ++row_bin) {
            for (std::size_t col_bin = 0; col_bin < output_width; ++col_bin) {
                const std::size_t x_position = col_bin * bin_size_;
                const std::size_t y_position = row_bin * bin_size_;
                float max_gradient = 0.0f;
                std::size_t max_x = 0;
                std::size_t max_y = 0;
                for (std::size_t r = 0; r < bin_size_; ++r) {
                    for (std::size_t c = 0; c < bin_size_; ++c) {
                        const float magnitude =
                            color_gradients_(c + x_position, r + y_position).magnitude;
                        if (magnitude > max_gradient) {
                            max_gradient = magnitude;
                            max_x = c;
                            max_y = r;
                        }
                    }
                }
                if (max_gradient >= gradient_magnitude_threshold_) {
                    const auto angle = static_cast<std::size_t>(
                        180 + color_gradients_(max_x + x_position, max_y + y_position).angle +
                        0.5f);
                    const auto bin_index = static_cast<std::size_t>(
                        (angle >= 180 ? angle - 180 : angle) / divisor);
                    *peak_pointer |= 1 << bin_index;
                }
                if (*peak_pointer == 0) {
                    *peak_pointer |= 1 << 7;
                }
                ++peak_pointer;
            }
        }
    }

    std::shared_ptr<const RecColourCloud> input_;
    std::size_t bin_size_;
    float gradient_magnitude_threshold_ = 80.0f;
    pcl::PointCloud<pcl::GradientXY> color_gradients_;
    pcl::QuantizedMap dominant_;
};

/// pcl::DOTMOD on the colour-gradient DOT modality. Sizes, anchors and
/// detections are in pixels.
class DotMatcher {
public:
    DotMatcher(std::size_t template_width, std::size_t template_height,
               std::size_t bin_size)
        : dot_(template_width, template_height),
          modality_(bin_size),
          width_(template_width),
          height_(template_height),
          bin_(bin_size) {}

    void setGradientMagnitudeThreshold(float t) {
        modality_.setGradientMagnitudeThreshold(t);
    }

    /// A template of the window whose top-left pixel is (x, y). False
    /// when the window plus half a bin does not fit the frame (DOTMOD
    /// would read past it).
    bool addTemplate(const std::shared_ptr<RecColourCloud>& frame, std::size_t x,
                     std::size_t y, std::size_t& id) {
        if (x + width_ + bin_ / 2 > frame->width ||
            y + height_ + bin_ / 2 > frame->height) {
            return false;
        }
        modality_.setInputCloud(frame);
        modality_.processInputData();
        pcl::MaskMap map(frame->width, frame->height);
        pcl::RegionXY region;
        region.x = static_cast<int>(x);
        region.y = static_cast<int>(y);
        region.width = static_cast<int>(width_);
        region.height = static_cast<int>(height_);
        std::vector<pcl::DOTModality*> modalities{&modality_};
        std::vector<pcl::MaskMap*> masks{&map};
        id = dot_.createAndAddTemplate(modalities, masks, x, y, region);
        return true;
    }

    std::size_t numberOfTemplates() { return dot_.getNumOfTemplates(); }

    /// Every window scoring above `threshold`: top-left pixel, template
    /// id, score (the fraction of bins whose gradients agree).
    void detect(const std::shared_ptr<RecColourCloud>& frame, float threshold,
                std::vector<int>& xs, std::vector<int>& ys,
                std::vector<int>& template_ids, std::vector<float>& scores) {
        xs.clear();
        ys.clear();
        template_ids.clear();
        scores.clear();
        if (frame->width / bin_ <= width_ / bin_ ||
            frame->height / bin_ <= height_ / bin_) {
            return;
        }
        modality_.setInputCloud(frame);
        modality_.processInputData();
        std::vector<pcl::DOTModality*> modalities{&modality_};
        std::vector<pcl::DOTMODDetection> found;
        dot_.detectTemplates(modalities, threshold, found, bin_);
        for (const auto& d : found) {
            xs.push_back(static_cast<int>(d.bin_x * bin_));
            ys.push_back(static_cast<int>(d.bin_y * bin_));
            template_ids.push_back(static_cast<int>(d.template_id));
            scores.push_back(d.score);
        }
    }

private:
    pcl::DOTMOD dot_;
    ColourGradientDOT modality_;
    std::size_t width_;
    std::size_t height_;
    std::size_t bin_;
};

}  // namespace pclcompat
