// Point-pair-feature registration for PCL before 1.14, whose voting is
// wrong:
//
// - 1.11 takes the vote's bin as floor(alpha) + floor(pi / step): radians
//   used as a bin number, so all votes fall into about 13 bins and the
//   pose found is not the model's.
// - 1.11 to 1.13 size the accumulator floor(2 pi / step) and write to bin
//   floor((alpha + pi) / step), which is one past the end whenever the
//   step does not divide the circle (or rounds up as a float).
//
// computeTransformation is private and virtual, so it is overridden here:
// the same algorithm (Drost et al., CVPR 2010) with 1.14's bin
// arithmetic. The clustering is private and not virtual, hence restated.
#pragma once

#include <pcl/pcl_config.h>
#include <pcl/registration/ppf_registration.h>

#if PCL_VERSION_COMPARE(>=, 1, 14, 0)

namespace pclcompat {
template <typename Source, typename Target>
using PPFRegistration = pcl::PPFRegistration<Source, Target>;
}  // namespace pclcompat

#else

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include <pcl/common/transforms.h>
#include <pcl/features/pfh_tools.h>
#include <pcl/kdtree/kdtree_flann.h>

namespace pclcompat {

template <typename Source, typename Target>
class PPFRegistration : public pcl::PPFRegistration<Source, Target> {
    using Base = pcl::PPFRegistration<Source, Target>;
    using Pose = typename Base::PoseWithVotes;
    using Poses = typename Base::PoseWithVotesList;

    /// Takes `point` to the origin and its normal to the x axis.
    template <typename Point>
    static Eigen::Affine3f toXAxis(const Point& point) {
        const Eigen::Vector3f position = point.getVector3fMap();
        const Eigen::Vector3f normal = point.getNormalVector3fMap();
        const float angle = std::acos(normal.dot(Eigen::Vector3f::UnitX()));
        Eigen::Vector3f axis = Eigen::Vector3f::UnitY();
        if (normal.y() != 0.0f || normal.z() != 0.0f) {
            axis = normal.cross(Eigen::Vector3f::UnitX()).normalized();
        }
        const Eigen::AngleAxisf rotation(angle, axis);
        return Eigen::Affine3f(Eigen::Translation3f(rotation * (-position)) *
                               rotation);
    }

    bool close(const Eigen::Affine3f& a, const Eigen::Affine3f& b) {
        const Eigen::AngleAxisf turn(
            (a.rotation().inverse() * b.rotation()).eval());
        return (a.translation() - b.translation()).norm() <
                   this->getPositionClusteringThreshold() &&
               std::abs(turn.angle()) < this->getRotationClusteringThreshold();
    }

    /// The average pose of the cluster with the most votes.
    Eigen::Affine3f bestCluster(Poses& poses) {
        std::sort(poses.begin(), poses.end(), [](const Pose& a, const Pose& b) {
            return a.votes > b.votes;
        });
        std::vector<Poses> clusters;
        std::vector<unsigned int> votes;
        for (const auto& pose : poses) {
            std::size_t c = 0;
            while (c < clusters.size() &&
                   !close(pose.pose, clusters[c].front().pose)) {
                ++c;
            }
            if (c == clusters.size()) {
                clusters.emplace_back();
                votes.push_back(0);
            }
            clusters[c].push_back(pose);
            votes[c] += pose.votes;
        }
        const Poses& best = clusters[std::distance(
            votes.begin(), std::max_element(votes.begin(), votes.end()))];
        Eigen::Vector3f translation = Eigen::Vector3f::Zero();
        Eigen::Vector4f rotation = Eigen::Vector4f::Zero();
        for (const auto& pose : best) {
            translation += pose.pose.translation();
            rotation += Eigen::Quaternionf(pose.pose.rotation()).coeffs();
        }
        Eigen::Affine3f average = Eigen::Affine3f::Identity();
        average.translation() = translation / static_cast<float>(best.size());
        average.linear() =
            Eigen::Quaternionf(rotation).normalized().toRotationMatrix();
        return average;
    }

    void computeTransformation(typename Base::PointCloudSource& output,
                               const Eigen::Matrix4f&) override {
        const auto search = this->getSearchMethod();
        const auto& model = *this->input_;
        const auto& scene = *this->target_;
        const float step = search->getAngleDiscretizationStep();
        const auto bins = static_cast<std::size_t>(std::ceil(2 * M_PI / step));

        pcl::KdTreeFLANN<Target> tree;
        tree.setInputCloud(this->target_);
        std::vector<unsigned int> accumulator(model.size() * bins);
        Poses voted;
        pcl::Indices neighbours;
        std::vector<float> distances;
        std::vector<std::pair<std::size_t, std::size_t>> matches;
        for (std::size_t r = 0; r < scene.size();
             r += this->getSceneReferencePointSamplingRate()) {
            const Eigen::Affine3f scene_frame = toXAxis(scene[r]);
            std::fill(accumulator.begin(), accumulator.end(), 0u);
            tree.radiusSearch(scene[r], search->getModelDiameter() / 2,
                              neighbours, distances);
            for (const auto i : neighbours) {
                float f1, f2, f3, f4;
                if (static_cast<std::size_t>(i) == r ||
                    !pcl::computePairFeatures(
                        scene[r].getVector4fMap(),
                        scene[r].getNormalVector4fMap(),
                        scene[i].getVector4fMap(),
                        scene[i].getNormalVector4fMap(), f1, f2, f3, f4)) {
                    continue;
                }
                search->nearestNeighborSearch(f1, f2, f3, f4, matches);
                const Eigen::Vector3f p =
                    scene_frame * scene[i].getVector3fMap();
                float alpha_s = std::atan2(-p(2), p(1));
                if (std::sin(alpha_s) * p(2) < 0.0f) {
                    alpha_s = -alpha_s;
                }
                alpha_s = -alpha_s;
                for (const auto& match : matches) {
                    double alpha =
                        search->alpha_m_[match.first][match.second] - alpha_s;
                    if (alpha < -M_PI) {
                        alpha += 2 * M_PI;
                    } else if (alpha > M_PI) {
                        alpha -= 2 * M_PI;
                    }
                    const auto bin = static_cast<std::size_t>(
                        std::max(0.0, std::floor((alpha + M_PI) / step)));
                    ++accumulator[match.first * bins + std::min(bin, bins - 1)];
                }
            }
            const std::size_t best = std::distance(
                accumulator.begin(),
                std::max_element(accumulator.begin(), accumulator.end()));
            const float angle =
                (static_cast<float>(best % bins) + 0.5f) * step -
                static_cast<float>(M_PI);
            Eigen::Affine3f pose =
                scene_frame.inverse() *
                Eigen::AngleAxisf(angle, Eigen::Vector3f::UnitX()) *
                toXAxis(model[best / bins]);
            voted.push_back(Pose(pose, accumulator[best]));
        }

        const Eigen::Affine3f found = bestCluster(voted);
        pcl::transformPointCloud(model, output, found);
        this->transformation_ = this->final_transformation_ = found.matrix();
        this->converged_ = true;
    }
};

}  // namespace pclcompat

#endif
