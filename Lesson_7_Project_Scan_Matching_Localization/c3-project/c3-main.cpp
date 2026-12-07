#include <carla/client/Client.h>
#include <carla/client/ActorBlueprint.h>
#include <carla/client/BlueprintLibrary.h>
#include <carla/client/Map.h>
#include <carla/client/Sensor.h>
#include <carla/client/Vehicle.h>
#include <carla/rpc/EpisodeSettings.h>
#include <carla/geom/Location.h>
#include <carla/geom/Transform.h>
#include <carla/sensor/data/LidarMeasurement.h>
#include <carla/sensor/data/RadarMeasurement.h>
#include <carla/sensor/data/IMUMeasurement.h>

#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <Eigen/SVD>
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/visualization/point_cloud_color_handlers.h>
#include "helper.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <utility>
#include <exception>
#include <chrono>
#include <cmath>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <limits>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace cc = carla::client;
namespace cg = carla::geom;
namespace csd = carla::sensor::data;
using namespace std::chrono_literals;

namespace {

// Localization parameters. The map is an approximately level road corridor.
constexpr float kVoxelSize = 0.30f;
constexpr float kGroundClearance = 0.45f;
constexpr float kScoreRadius = 1.2f;
using Matrix = Eigen::Matrix4f;

PointCloudT::Ptr voxelFilter(const PointCloudT::ConstPtr& input) {
    PointCloudT::Ptr output(new PointCloudT);
    pcl::VoxelGrid<PointT> filter;
    filter.setInputCloud(input);
    filter.setLeafSize(kVoxelSize, kVoxelSize, kVoxelSize);
    filter.filter(*output);
    return output;
}

// Ground returns from a spinning sensor are not fixed landmarks: their
// concentric sampling pattern can stay nearly unchanged as the car moves.
// Use above-ground points for registration, but keep all points for display.
PointCloudT::Ptr landmarks(const PointCloudT::ConstPtr& cloud) {
    PointCloudT::Ptr result(new PointCloudT);
    if (cloud->empty()) return result;
    std::vector<float> heights;
    heights.reserve(cloud->size());
    for (const auto& p : cloud->points) {
        if (std::isfinite(p.z)) heights.push_back(p.z);
    }
    if (heights.empty()) return result;
    const std::size_t q = heights.size() / 10;
    std::nth_element(heights.begin(), heights.begin() + q, heights.end());
    const float floor = heights[q];
    for (const auto& p : cloud->points) {
        if (std::isfinite(p.x) && std::isfinite(p.y) &&
            std::isfinite(p.z) && p.z > floor + kGroundClearance) {
            result->push_back(p);
        }
    }
    // In the rare case of too few features, use the complete measurement.
    if (result->size() < 100) *result = *cloud;
    return result;
}

float yawOf(const Matrix& t) {
    return std::atan2(t(1, 0), t(0, 0));
}

float xyDistance(const Matrix& t) {
    return std::hypot(t(0, 3), t(1, 3));
}

float rotationAngle(const Matrix& t) {
    const float cosine = std::max(-1.0f, std::min(
        1.0f, (t.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f));
    return std::acos(cosine);
}

Matrix yawTransform(float angle, float z = 0.0f) {
    Matrix t = Matrix::Identity();
    t(0, 0) = std::cos(angle);
    t(0, 1) = -std::sin(angle);
    t(1, 0) = std::sin(angle);
    t(1, 1) = std::cos(angle);
    t(2, 3) = z;
    return t;
}

Eigen::Vector3f pointVector(const PointT& p) {
    return Eigen::Vector3f(p.x, p.y, p.z);
}

struct Quality {
    float overlap = 0.0f;
    float rmse = std::numeric_limits<float>::infinity();
    float cost = std::numeric_limits<float>::infinity();
    unsigned matches = 0;
    bool usable(float minOverlap = 0.30f, float maxRmse = 0.70f) const {
        return matches >= 40 && overlap >= minOverlap && rmse <= maxRmse;
    }
};

using Tree = pcl::KdTreeFLANN<PointT>;

// Clipped all-point objective: a low RMSE on only a few correspondences
// is not sufficient. Unmatched samples are penalized too.
Quality measure(const PointCloudT::ConstPtr& source, Tree& tree,
                const Matrix& t, float radius = kScoreRadius) {
    Quality result;
    if (source->empty() || !t.allFinite()) return result;
    const float radius2 = radius * radius;
    const std::size_t stride =
        std::max<std::size_t>(1, (source->size() + 1199) / 1200);
    std::vector<int> index(1);
    std::vector<float> d2(1);
    unsigned count = 0;
    double clipped = 0.0, squared = 0.0;
    for (std::size_t i = 0; i < source->size(); i += stride) {
        const Eigen::Vector3f v = t.block<3, 3>(0, 0) *
            pointVector(source->points[i]) + t.block<3, 1>(0, 3);
        ++count;
        if (tree.nearestKSearch(PointT(v.x(), v.y(), v.z()), 1, index, d2) &&
            d2[0] <= radius2) {
            ++result.matches;
            squared += d2[0];
            clipped += d2[0];
        } else {
            clipped += radius2;
        }
    }
    result.overlap = float(result.matches) / count;
    result.cost = float(clipped / count);
    if (result.matches)
        result.rmse = float(std::sqrt(squared / result.matches));
    return result;
}

struct Match {
    Matrix transform = Matrix::Identity();
    Quality quality;
    bool valid = false;
};

// Robust 3D point-to-point ICP. The transformation maps SOURCE into
// TARGET. Correspondences are searched in 3D; weighted SVD computes the
// rigid 6-DOF increment. Huber weights suppress unreliable distant pairs.
// Left multiplication is essential: Delta is expressed in TARGET axes.
Match registerCloud(const PointCloudT::ConstPtr& source,
                    const PointCloudT::ConstPtr& target, Tree& tree,
                    const Matrix& guess, float coarseRadius = 2.0f,
                    int coarseIterations = 18, int fineIterations = 18,
                    std::size_t sampleLimit = 2400) {
    Match result;
    result.transform = guess;
    if (source->size() < 40 || target->size() < 40 ||
        !guess.allFinite()) return result;

    Matrix t = guess;
    const std::size_t stride =
        std::max<std::size_t>(1, (source->size() + sampleLimit - 1) /
                                  sampleLimit);
    std::vector<int> index(1);
    std::vector<float> distance2(1);

    for (int stage = 0; stage < 2; ++stage) {
        const float radius = stage == 0 ? coarseRadius : 0.90f;
        const int limit = stage == 0 ? coarseIterations : fineIterations;
        const float huber = 0.35f * radius;
        for (int iter = 0; iter < limit; ++iter) {
            // Accumulate weighted cross-covariance without storing pairs.
            double sumW = 0.0;
            Eigen::Vector3d sumA = Eigen::Vector3d::Zero();
            Eigen::Vector3d sumB = Eigen::Vector3d::Zero();
            Eigen::Matrix3d sumAB = Eigen::Matrix3d::Zero();
            unsigned pairs = 0;
            const Eigen::Matrix3f rotation = t.block<3, 3>(0, 0);
            const Eigen::Vector3f translation = t.block<3, 1>(0, 3);
            for (std::size_t i = 0; i < source->size(); i += stride) {
                const Eigen::Vector3f a = rotation *
                    pointVector(source->points[i]) + translation;
                if (!tree.nearestKSearch(PointT(a.x(), a.y(), a.z()),
                                         1, index, distance2) ||
                    distance2[0] > radius * radius) continue;
                const Eigen::Vector3f b = pointVector(target->points[index[0]]);
                const double distance = std::sqrt(distance2[0]);
                const double w = std::min(1.0, double(huber) /
                    std::max(distance, 1e-6));
                const Eigen::Vector3d ad = a.cast<double>();
                const Eigen::Vector3d bd = b.cast<double>();
                sumW += w;
                sumA += w * ad;
                sumB += w * bd;
                sumAB += w * ad * bd.transpose();
                ++pairs;
            }
            if (pairs < 40 || sumW < 1.0) break;

            const Eigen::Vector3d centerA = sumA / sumW;
            const Eigen::Vector3d centerB = sumB / sumW;
            const Eigen::Matrix3d h =
                sumAB - sumW * centerA * centerB.transpose();
            Eigen::JacobiSVD<Eigen::Matrix3d> svd(
                h, Eigen::ComputeFullU | Eigen::ComputeFullV);
            if (svd.singularValues()(1) < 1e-6) break;
            Eigen::Matrix3d v = svd.matrixV();
            const Eigen::Matrix3d u = svd.matrixU();
            if ((v * u.transpose()).determinant() < 0.0)
                v.col(2) *= -1.0;
            const Eigen::Matrix3d r = v * u.transpose();
            const Eigen::Vector3d d = centerB - r * centerA;
            Matrix delta = Matrix::Identity();
            delta.block<3, 3>(0, 0) = r.cast<float>();
            delta.block<3, 1>(0, 3) = d.cast<float>();
            t = delta * t;
            if (!t.allFinite()) return result;
            if (d.norm() < 0.001 &&
                (r - Eigen::Matrix3d::Identity()).norm() < 0.0005)
                break;
        }
    }
    result.transform = t;
    result.quality = measure(source, tree, t);
    result.valid = t.allFinite() && result.quality.usable();
    return result;
}

// Optional motion observation. No simulator actor velocity or transform
// is used: velocity is fitted to measured Doppler returns from static
// scenery; heading is measured by the simulated compass.
struct RadarRay {
    float nx, ny, rate;
};

struct VelocityEstimate {
    Eigen::Vector2f velocity = Eigen::Vector2f::Zero();
    unsigned inliers = 0;
    float rmse = std::numeric_limits<float>::infinity();
    bool valid = false;
};

VelocityEstimate fitRadarVelocity(const std::vector<RadarRay>& rays) {
    VelocityEstimate result;
    std::vector<float> samples;
    for (const auto& ray : rays) {
        if (std::abs(ray.nx) > 0.65f &&
            std::abs(ray.ny) < 0.55f) {
            samples.push_back(ray.rate / ray.nx);
        }
    }
    if (rays.size() < 12 || samples.size() < 5) return result;

    // Static targets obey -radial_velocity = direction dot ego_velocity.
    // Start with a median so a moving target cannot dominate the fit.
    auto mid = samples.begin() + samples.size() / 2;
    std::nth_element(samples.begin(), mid, samples.end());
    Eigen::Vector2f v(*mid, 0.0f);
    for (int i = 0; i < 8; ++i) {
        double hxx = 0, hxy = 0, hyy = 0, bx = 0, by = 0;
        for (const auto& ray : rays) {
            const float residual = ray.rate -
                ray.nx * v.x() - ray.ny * v.y();
            const double w = std::min(1.0, 0.35 /
                std::max(1e-5, double(std::abs(residual))));
            hxx += w * ray.nx * ray.nx;
            hxy += w * ray.nx * ray.ny;
            hyy += w * ray.ny * ray.ny;
            bx += w * ray.nx * ray.rate;
            by += w * ray.ny * ray.rate;
        }
        const double det = hxx * hyy - hxy * hxy;
        if (det <= 1e-6 || hxx < 5.0) return result;
        const Eigen::Vector2f next(
            float((hyy * bx - hxy * by) / det),
            float((hxx * by - hxy * bx) / det));
        if (!next.allFinite()) return result;
        const float change = (next - v).norm();
        v = next;
        if (change < 0.001f) break;
    }
    // Refit against the inlier set to remove even the remaining Huber bias.
    double hxx = 0, hxy = 0, hyy = 0, bx = 0, by = 0;
    for (const auto& ray : rays) {
        const float r = ray.rate - ray.nx * v.x() - ray.ny * v.y();
        if (std::abs(r) > 0.45f) continue;
        ++result.inliers;
        hxx += ray.nx * ray.nx;
        hxy += ray.nx * ray.ny;
        hyy += ray.ny * ray.ny;
        bx += ray.nx * ray.rate;
        by += ray.ny * ray.rate;
    }
    const double det = hxx * hyy - hxy * hxy;
    if (result.inliers < 12 || result.inliers < 0.65f * rays.size() ||
        hxx < 5.0 || det < 1e-6) return result;
    v = Eigen::Vector2f(float((hyy * bx - hxy * by) / det),
                        float((hxx * by - hxy * bx) / det));
    if (!v.allFinite() || v.norm() > 35.0f) return result;
    double squared = 0;
    unsigned count = 0;
    for (const auto& ray : rays) {
        const float r = ray.rate - ray.nx * v.x() - ray.ny * v.y();
        if (std::abs(r) <= 0.45f) {
            squared += r * r;
            ++count;
        }
    }
    if (count < 12) return result;
    result.velocity = v;
    result.inliers = count;
    result.rmse = std::sqrt(squared / count);
    result.valid = result.rmse < 0.30f;
    return result;
}

float wrapAngle(float a) {
    return std::atan2(std::sin(a), std::cos(a));
}

struct MotionObservation {
    Eigen::Vector2f delta = Eigen::Vector2f::Zero();
    float yaw = 0.0f;
    float speed = 0.0f;
    float rmse = 0.0f;
    unsigned inliers = 0;
    bool valid = false;
};

// Convert a measured radar velocity into one map-frame translation.
// The fixed initial heading is allowed by the project rubric.
MotionObservation makeMotionObservation(const VelocityEstimate& velocity,
    float compass, float initialCompass, float initialYaw, float dt) {
    MotionObservation result;
    if (!velocity.valid || !std::isfinite(compass) ||
        !std::isfinite(initialCompass) || dt <= 0.0f || dt > 0.2f)
        return result;
    result.yaw = wrapAngle(compass - initialCompass);
    const float heading = initialYaw + result.yaw;
    const float c = std::cos(heading), s = std::sin(heading);
    // Radar velocity is the average velocity during the current tick
    // projected into its CURRENT local coordinate axes. Do not apply a
    // second integration or use wall-clock computation time.
    result.delta = dt * Eigen::Vector2f(
        c * velocity.velocity.x() - s * velocity.velocity.y(),
        s * velocity.velocity.x() + c * velocity.velocity.y());
    result.speed = velocity.velocity.norm();
    result.rmse = velocity.rmse;
    result.inliers = velocity.inliers;
    result.valid = true;
    return result;
}

// The reference map was built with the LiDAR origin at the vehicle's
// starting position. A fixed initial yaw/height correction is determined
// ONLY from the first LiDAR scan; no runtime ground truth is used.
class ScanMatcher {
public:
    explicit ScanMatcher(const PointCloudT::ConstPtr& map, int updateHz = 40)
        : map_(landmarks(map)), updateHz_(updateHz) {
        mapTree_.setInputCloud(map_);
        std::cout << "Registration map landmarks: " << map_->size()
                  << std::endl;
    }

    Matrix update(const PointCloudT::ConstPtr& scan,
                  const MotionObservation& motionObservation = MotionObservation()) {
        clearDiagnostics();
        if (scan->size() < 100) {
            status_ = "LOST: insufficient LiDAR returns";
            return pose_;
        }
        if (!initialized_) {
            pcl::io::savePCDFileASCII("initial_scan.pcd", *scan);
            initialize(scan);
            return pose_;
        }

        const PointCloudT::Ptr current = correctedLandmarks(scan);
        if (current->size() < 40) {
            status_ = "LOST: insufficient landmarks";
            return pose_;
        }

        // Keep scan-to-scan odometry in its own coordinate frame. Map ICP
        // must never reset this keyframe or feed its positional bias into
        // the velocity estimate.
        const Matrix odomPrediction = odomPose_ * odomDelta_;
        const Matrix keyGuess = keyPose_.inverse() * odomPrediction;
        const bool highRate = updateHz_ >= 40;
        // Shorter frame intervals need fewer ICP refinements. Retry the
        // more detailed registration whenever the fast result is weak.
        Match odom = registerCloud(current, keyframe_, keyTree_,
                                   keyGuess, 1.8f,
                                   highRate ? 10 : 14,
                                   highRate ? 10 : 12,
                                   highRate ? 1800 : 2400);
        if (highRate && (!odom.valid ||
                         !odom.quality.usable(0.48f, 0.55f))) {
            const Match refined = registerCloud(
                current, keyframe_, keyTree_, keyGuess, 1.8f, 14, 12);
            if (refined.valid && (!odom.valid ||
                                 refined.quality.cost < odom.quality.cost))
                odom = refined;
        }
        const Matrix odomCandidate = keyPose_ * odom.transform;
        const Matrix measuredMotion = odomPose_.inverse() * odomCandidate;
        const bool lidarOdomOK = odom.valid &&
            odom.quality.usable(0.42f, 0.60f) &&
            plausibleStep(odomPose_, odomCandidate);
        const bool radarOK = motionObservation.valid &&
            motionObservation.delta.allFinite() &&
            motionObservation.delta.norm() <= maxStep() &&
            std::abs(wrapAngle(motionObservation.yaw - yawOf(odomPose_)))
                <= maxRotation();
        const bool odomOK = radarOK || lidarOdomOK;
        const bool odomStrong = radarOK || (lidarOdomOK &&
            odom.quality.usable(0.55f, 0.45f));
        const Matrix previousPose = pose_;
        const Matrix previousOdom = odomPose_;

        // Motion extrapolation is a local seed, not an observation.
        Matrix motion = odomDelta_;
        if (!plausibleStep(Matrix::Identity(), motion))
            motion = Matrix::Identity();
        Matrix predicted = previousPose * motion;
        if (radarOK) {
            // Optional sensor fusion mode. A measured physical velocity
            // keeps the estimate moving even if parallel walls supply
            // almost no longitudinal LiDAR information.
            odomPose_.block<2, 1>(0, 3) += motionObservation.delta;
            odomPose_.block<3, 3>(0, 0) =
                yawTransform(motionObservation.yaw).block<3, 3>(0, 0);
            motion = previousOdom.inverse() * odomPose_;
            odomDelta_ = motion;
            odomDistance_ += motionObservation.delta.norm();
            predicted = previousPose;
            predicted.block<2, 1>(0, 3) += motionObservation.delta;
            predicted.block<3, 3>(0, 0) =
                yawTransform(motionObservation.yaw).block<3, 3>(0, 0);
        } else if (lidarOdomOK) {
            motion = measuredMotion;
            odomPose_ = odomCandidate;
            odomDelta_ = measuredMotion;
            odomDistance_ += xyDistance(measuredMotion);
            predicted = previousPose * motion;
        }
        // When neither motion source is valid the prediction is only
        // a registration seed, never an accepted measurement.
        const Quality priorQuality = measure(current, mapTree_, predicted);
        Matrix seed = predicted;

        Eigen::Vector2f forward = predicted.block<2, 1>(0, 0);
        const Eigen::Vector2f travel = predicted.block<2, 1>(0, 3) -
                                      previousPose.block<2, 1>(0, 3);
        if (travel.norm() > 0.08f) forward = travel.normalized();
        else if (forward.norm() > 1e-5f) forward.normalize();
        else forward = Eigen::Vector2f(1, 0);

        // Search nearby forward/backward hypotheses before ICP. This
        // helps avoid the repeated-surface local minimum on long roads.
        // Prefer a hypothesis near the independent motion prediction.
        const float priorWeight = odomStrong ? 0.025f : 0.006f;
        float seedScore = priorQuality.cost;
        // Keep map alignment on EVERY LiDAR frame. Only the costly
        // extended seed search is reduced when the prior already agrees.
        const int searchSteps = 2;
        const float searchSpacing = 0.5f * maxMapInnovation();
        for (int j = -searchSteps; j <= searchSteps; ++j) {
            if (j == 0) continue;
            const float offset = searchSpacing * j;
            Matrix hypothesis = predicted;
            hypothesis.block<2, 1>(0, 3) += offset * forward;
            const Quality q = measure(current, mapTree_, hypothesis);
            const float score = q.cost + priorWeight * offset * offset;
            if (score < seedScore && q.overlap >= 0.25f) {
                seedScore = score;
                seed = hypothesis;
            }
        }

        // In continuous tracking, do not search other sections of a
        // repetitive road. A global relocalization needs separate
        // verification; accepting it as a normal tick can teleport the pose.

        Match best = registerCloud(current, map_, mapTree_, seed,
                                   1.8f, highRate ? 10 : 13,
                                   highRate ? 10 : 13,
                                   highRate ? 1800 : 2400);
        const auto mapCandidateOK = [&](const Match& candidate) {
            if (!acceptableMap(candidate, predicted) ||
                !plausibleStep(previousPose, candidate.transform))
                return false;
            // With no independently reliable odometry, require a
            // stronger map observation instead of trusting any low-overlap
            // nearest-neighbour fit.
            if (!odomStrong &&
                !candidate.quality.usable(0.50f, 0.48f))
                return false;
            return true;
        };
        if (!mapCandidateOK(best) || (highRate &&
            !best.quality.usable(0.48f, 0.55f))) {
            const Match alternative = registerCloud(
                current, map_, mapTree_, predicted, 2.7f, 20, 16);
            if (mapCandidateOK(alternative) &&
                (!mapCandidateOK(best) ||
                 alternative.quality.cost < best.quality.cost)) {
                best = alternative;
            }
        }

        const bool mapOK = mapCandidateOK(best) &&
            (mapCompatible_ || best.quality.usable(0.55f, 0.50f));
        float mapLongitudinal = 0;
        float axialSharpness = 0;
        const float proposedOdomStep = xyDistance(measuredMotion);
        const float proposedMapInnovation = xyDistance(
            predicted.inverse() * best.transform);
        if (mapOK) {
            mapCompatible_ = true;
            if (radarOK) {
                pose_ = predicted;
                const Eigen::Vector2f correction =
                    best.transform.block<2, 1>(0, 3) -
                    predicted.block<2, 1>(0, 3);
                const float along = correction.dot(forward);
                const Eigen::Vector2f across = correction - along * forward;
                // Doppler motion is a velocity prior; LiDAR still supplies
                // the absolute map observation and cross-track correction.
                mapLongitudinal = std::max(-0.035f,
                    std::min(0.035f, 0.12f * along));
                pose_.block<2, 1>(0, 3) +=
                    0.40f * across + mapLongitudinal * forward;
                const Eigen::Vector2f offset =
                    pose_.block<2, 1>(0, 3) - odomPose_.block<2, 1>(0, 3);
                const float budget = 0.35f + 0.0015f * odomDistance_;
                if (offset.norm() > budget)
                    pose_.block<2, 1>(0, 3) =
                        odomPose_.block<2, 1>(0, 3) +
                        offset.normalized() * budget;
                pose_(2, 3) += 0.25f *
                    (best.transform(2, 3) - predicted(2, 3));
                status_ = "LiDAR map ICP + Doppler motion";
            } else if (odomStrong) {
                // A valid ICP match does not imply that all three axes
                // are observed equally well. Check the cost on either
                // side along the direction of motion.
                Matrix plus = best.transform, minus = best.transform;
                plus.block<2, 1>(0, 3) += 0.65f * forward;
                minus.block<2, 1>(0, 3) -= 0.65f * forward;
                const Quality qp = measure(current, mapTree_, plus);
                const Quality qm = measure(current, mapTree_, minus);
                axialSharpness = std::min(qp.cost, qm.cost) - best.quality.cost;
                const float improvement = priorQuality.cost - best.quality.cost;
                const bool axialConfident =
                    best.quality.usable(0.55f, 0.50f) &&
                    axialSharpness > 0.035f && improvement > 0.012f;

                // The odometry prediction gets full weight in the weak
                // longitudinal direction. Map still corrects lateral
                // drift and orientation, where roadside landmarks help.
                const Eigen::Vector2f correction =
                    best.transform.block<2, 1>(0, 3) -
                    predicted.block<2, 1>(0, 3);
                const float along = correction.dot(forward);
                const Eigen::Vector2f across = correction - along * forward;
                {
                    // Corrections must never reset the independent
                    // odometry or become the next frame's velocity.
                    mapLongitudinal = axialConfident ?
                        std::max(-maxMapInnovation() * 0.4f,
                            std::min(maxMapInnovation() * 0.4f, 0.30f * along)) : 0.0f;

                    pose_ = predicted;
                    pose_.block<2, 1>(0, 3) += 0.55f * across +
                                               mapLongitudinal * forward;
                    pose_(2, 3) += 0.30f * (best.transform(2, 3) - predicted(2, 3));

                    // Bound accumulated weak-axis map correction relative to
                    // the INDEPENDENT LiDAR odometry, not to the previous map
                    // result. The budget allows gradual odometry drift.
                    // On a straight road, point-to-point ICP may lag because
                    // correspondences are replenished behind the moving car.
                    // Keep a conservative backward correction envelope but
                    // allow confident forward map updates to correct odometry
                    // underestimation over long distances.
                    const float backwardBudget = 0.35f + 0.004f * odomDistance_;
                    const float forwardBudget = 0.45f + 0.035f * odomDistance_;
                    const Eigen::Vector2f offset =
                        pose_.block<2, 1>(0, 3) - odomPose_.block<2, 1>(0, 3);
                    const float longitudinalOffset = offset.dot(forward);
                    // Only constrain a NEW map correction; never snap a
                    // previously accepted position backwards to the envelope.
                    const float baseOffset = longitudinalOffset - mapLongitudinal;
                    const float lower = std::min(-backwardBudget, baseOffset);
                    const float upper = std::max(forwardBudget, baseOffset);
                    const float bounded = std::max(lower,
                        std::min(upper, longitudinalOffset));
                    pose_.block<2, 1>(0, 3) +=
                        (bounded - longitudinalOffset) * forward;
                    mapLongitudinal += bounded - longitudinalOffset;

                    const Eigen::Quaternionf qPrediction(
                        predicted.block<3, 3>(0, 0));
                    const Eigen::Quaternionf qMap(
                        best.transform.block<3, 3>(0, 0));
                    pose_.block<3, 3>(0, 0) =
                        qPrediction.slerp(0.25f, qMap).normalized().toRotationMatrix();
                    status_ = axialConfident ? "Map ICP + LiDAR motion" :
                        "Map ICP + LiDAR motion (axial prior)";
                }
            } else {
                // A locally plausible map observation may fill a short
                // gap; never let it select a distant road segment.
                pose_ = best.transform;
                status_ = "Scan-to-map ICP (local gate)";
            }
            lostFrames_ = 0;
        } else if (odomOK) {
            pose_ = predicted;
            status_ = radarOK ? "Doppler motion (LiDAR map rejected)" :
                (mapCompatible_ ? "LiDAR motion (map rejected)" :
                                  "MAP MISMATCH: LiDAR motion only");
            ++lostFrames_;
        } else {
            status_ = "LOST: registration rejected";
            ++lostFrames_;
            odomDelta_ = Matrix::Identity();
        }

        // Final gate on EVERY branch, including map-only and sensor fusion.
        // A plausible step is necessary but not sufficient for accuracy.
        if (!plausibleStep(previousPose, pose_)) {
            pose_ = odomOK && plausibleStep(previousPose, predicted)
                ? predicted : previousPose;
            status_ = "JUMP REJECTED";
            ++lostFrames_;
        }
        // Never turn a map correction into a scan-to-scan velocity.
        // If odometry is unavailable, refresh its keyframe in its own
        // coordinate frame and restart its local motion measurement.
        if (!odomOK) {
            odomDelta_ = Matrix::Identity();
            keyframe_ = current;
            keyTree_.setInputCloud(keyframe_);
            keyPose_ = odomPose_;
        } else {
            const Matrix keyMotion = keyPose_.inverse() * odomPose_;
            if (xyDistance(keyMotion) > 0.85f ||
                rotationAngle(keyMotion) > 0.055f) {
                keyframe_ = current;
                keyTree_.setInputCloud(keyframe_);
                keyPose_ = odomPose_;
            }
        }

        debugOdomStep_ = proposedOdomStep;
        debugMapInnovation_ = proposedMapInnovation;
        debugAcceptedStep_ = xyDistance(previousPose.inverse() * pose_);
        debugOdomOverlap_ = odom.quality.overlap;
        debugMapOverlap_ = best.quality.overlap;
        debugMapRmse_ = best.quality.rmse;
        debugOdomAccepted_ = odomOK;
        debugMapAccepted_ = mapOK;

        lastQuality_ = measure(current, mapTree_, pose_);
        if (++updates_ % std::max(1, updateHz_ / 2) == 0) {
            std::cout << status_ << " | pose: "
                      << pose_(0, 3) << ", " << pose_(1, 3)
                      << " | odom: " << odomPose_(0, 3) << ", "
                      << odomPose_(1, 3)
                      << " | delta: " << xyDistance(motion)
                      << " m | odom overlap: " << odom.quality.overlap * 100.0f
                      << "% | map overlap: " << lastQuality_.overlap * 100.0f
                      << "% | map RMSE: " << lastQuality_.rmse
                      << " m | axial sharpness: " << axialSharpness
                      << " | axial correction: " << mapLongitudinal
                      << " m | radar speed: "
                      << (radarOK ? motionObservation.speed : -1.0f)
                      << " m/s | rejected frames: " << lostFrames_
                      << std::endl;
        }
        return pose_;
    }

    // Transform used for displaying raw sensor points. The estimated
    // vehicle pose remains relative to the known starting position.
    Matrix scanTransform() const { return pose_ * sensorCorrection_; }
    const std::string& status() const { return status_; }
    Matrix odometryTransform() const { return odomPose_; }
    void writeDiagnostics(std::ostream& out) const {
        out << debugOdomStep_ << ',' << debugMapInnovation_ << ','
            << debugAcceptedStep_ << ',' << debugOdomOverlap_ << ','
            << debugMapOverlap_ << ',' << debugMapRmse_ << ','
            << debugOdomAccepted_ << ',' << debugMapAccepted_;
    }
    void missingFrame() {
        clearDiagnostics();
        status_ = "LOST: LiDAR frame unavailable";
        odomDelta_ = Matrix::Identity();
        ++lostFrames_;
    }

private:
    void clearDiagnostics() {
        debugOdomStep_ = debugMapInnovation_ = debugAcceptedStep_ = 0;
        debugOdomOverlap_ = debugMapOverlap_ = debugMapRmse_ = 0;
        debugOdomAccepted_ = debugMapAccepted_ = false;
    }
    PointCloudT::Ptr correctedLandmarks(const PointCloudT::ConstPtr& scan) {
        PointCloudT::Ptr corrected(new PointCloudT);
        pcl::transformPointCloud(*scan, *corrected, sensorCorrection_);
        return landmarks(corrected);
    }

    // Conservative bounds for the exercise's medium-speed vehicle.
    // Units are metres per simulation tick and radians per tick.
    // Not ground truth and not a measurement of vehicle speed.
    float maxStep() const { return 30.0f / updateHz_ + 0.06f; }
    float maxRotation() const { return 1.5f / updateHz_ + 0.04f; }
    float maxMapInnovation() const {
        return 0.10f + 8.0f / updateHz_;
    }
    bool plausibleStep(const Matrix& from, const Matrix& to) const {
        if (!from.allFinite() || !to.allFinite()) return false;
        const Matrix change = from.inverse() * to;
        return change.allFinite() && xyDistance(change) <= maxStep() &&
            std::abs(change(2, 3)) <= 0.08f + 2.0f / updateHz_ &&
            rotationAngle(change) <= maxRotation();
    }

    bool acceptableMap(const Match& match, const Matrix& prior) const {
        if (!match.valid || !match.quality.usable(0.40f, 0.60f))
            return false;
        const Matrix change = prior.inverse() * match.transform;
        return change.allFinite() &&
            xyDistance(change) <= maxMapInnovation() &&
            std::abs(change(2, 3)) <= 0.15f &&
            rotationAngle(change) <= maxRotation() &&
            std::abs(match.transform(2, 0)) < 0.30f &&
            std::abs(match.transform(2, 1)) < 0.30f;
    }

    void initialize(const PointCloudT::ConstPtr& scan) {
        const PointCloudT::Ptr raw = landmarks(scan);
        Quality identity = measure(raw, mapTree_, Matrix::Identity());
        std::cout << "Initial identity overlap: " << identity.overlap * 100.0f
                  << "%, RMSE: " << identity.rmse << " m" << std::endl;

        // Normally the identity is correct. Only investigate a different
        // initial sensor yaw/height if the starting scan disagrees.
        sensorCorrection_ = Matrix::Identity();
        Quality best = identity;
        if (!identity.usable(0.40f, 0.65f)) {
            const float degrees = static_cast<float>(pi / 180.0);
            // Check both handedness conventions only when the normal
            // convention fails. The map and vehicle pose remain unchanged.
            for (int flip = 0; flip <= 1; ++flip) {
                for (int angle = -180; angle < 180; angle += 10) {
                    for (int zi = -2; zi <= 2; ++zi) {
                        Matrix candidate = yawTransform(
                            angle * degrees, zi * 0.25f);
                        if (flip) candidate.block<3, 1>(0, 1) *= -1.0f;
                        const Quality quality = measure(raw, mapTree_, candidate);
                        if (quality.cost < best.cost) {
                            best = quality;
                            sensorCorrection_ = candidate;
                        }
                    }
                }
            }
            // Refine around the best coarse yaw without moving the known
            // initial vehicle position away from the map origin.
            const Matrix coarse = sensorCorrection_;
            for (int da = -6; da <= 6; da += 2) {
                for (int dz = -2; dz <= 2; ++dz) {
                    Matrix candidate = yawTransform(
                        yawOf(coarse) + da * degrees,
                        coarse(2, 3) + dz * 0.10f);
                    if (coarse.block<3, 3>(0, 0).determinant() < 0.0f)
                        candidate.block<3, 1>(0, 1) *= -1.0f;
                    const Quality quality = measure(raw, mapTree_, candidate);
                    if (quality.cost < best.cost) {
                        best = quality;
                        sensorCorrection_ = candidate;
                    }
                }
            }
            // Do not adopt a spurious rotation if none aligns the map.
            if (!best.usable(0.30f, 0.70f) ||
                best.cost > identity.cost * 0.90f) {
                sensorCorrection_ = Matrix::Identity();
                best = identity;
            }
        }

        keyframe_ = correctedLandmarks(scan);
        keyTree_.setInputCloud(keyframe_);
        keyPose_ = Matrix::Identity();
        pose_ = Matrix::Identity();
        odomPose_ = Matrix::Identity();
        odomDistance_ = 0.0f;
        odomDelta_ = Matrix::Identity();
        lastQuality_ = measure(keyframe_, mapTree_, pose_);
        mapCompatible_ = lastQuality_.usable(0.30f, 0.70f);
        initialized_ = true;
        std::cout << "Initial map overlap: " << lastQuality_.overlap * 100.0f
                  << "% | RMSE: " << lastQuality_.rmse
                  << " m | yaw correction: "
                  << yawOf(sensorCorrection_) * 180.0 / pi
                  << " deg | z correction: " << sensorCorrection_(2, 3)
                  << " m | mirrored Y: "
                  << (sensorCorrection_.block<3, 3>(0, 0).determinant() < 0.0f)
                  << std::endl;
        if (!mapCompatible_) {
            std::cerr << "ERROR: initial scan does not match map.pcd. "
                      << "Check CARLA build, town, spawn and initial_scan.pcd."
                      << std::endl;
            status_ = "MAP MISMATCH: initial scan rejected";
        } else {
            status_ = "Map initialized";
        }
    }

    PointCloudT::ConstPtr map_, keyframe_;
    const int updateHz_;
    Tree mapTree_, keyTree_;
    Matrix pose_ = Matrix::Identity();
    Matrix keyPose_ = Matrix::Identity();
    Matrix odomPose_ = Matrix::Identity();
    float odomDistance_ = 0.0f;
    Matrix sensorCorrection_ = Matrix::Identity();
    Matrix odomDelta_ = Matrix::Identity();
    Quality lastQuality_;
    float debugOdomStep_ = 0, debugMapInnovation_ = 0, debugAcceptedStep_ = 0;
    float debugOdomOverlap_ = 0, debugMapOverlap_ = 0, debugMapRmse_ = 0;
    bool debugOdomAccepted_ = false, debugMapAccepted_ = false;
    bool initialized_ = false;
    bool mapCompatible_ = false;
    unsigned updates_ = 0, lostFrames_ = 0;
    std::string status_ = "Waiting for LiDAR";
};

cc::Vehicle::Control control;
std::vector<ControlState> commands;
bool refresh_view = true;

void keyboardEventOccurred(const pcl::visualization::KeyboardEvent& event,
                           void*) {
    if (!event.keyDown()) {
        return;
    }
    const std::string key = event.getKeySym();
    if (key == "Right") {
        commands.emplace_back(0, -0.02f, 0);
    } else if (key == "Left") {
        commands.emplace_back(0, 0.02f, 0);
    } else if (key == "Up") {
        commands.emplace_back(0.1f, 0, 0);
    } else if (key == "Down") {
        commands.emplace_back(-0.1f, 0, 0);
    } else if (key == "a") {
        refresh_view = true;
    }
}

void accuate(ControlState response, cc::Vehicle::Control& state) {
    if (response.t > 0) {
        if (!state.reverse) {
            state.throttle = std::min(state.throttle + response.t, 1.0f);
        } else {
            state.reverse = false;
            state.throttle = std::min(response.t, 1.0f);
        }
    } else if (response.t < 0) {
        response.t = -response.t;
        if (state.reverse) {
            state.throttle = std::min(state.throttle + response.t, 1.0f);
        } else {
            state.reverse = true;
            state.throttle = std::min(response.t, 1.0f);
        }
    }
    state.steer = std::min(std::max(state.steer + response.s, -1.0f), 1.0f);
    state.brake = response.b;
}

void drawCar(Pose pose, int num, Color color, double alpha,
             pcl::visualization::PCLVisualizer::Ptr& viewer) {
    BoxQ box;
    box.bboxTransform = Eigen::Vector3f(pose.position.x, pose.position.y, 0);
    box.bboxQuaternion = getQuaternion(pose.rotation.yaw);
    box.cube_length = 4;
    box.cube_width = 2;
    box.cube_height = 2;
    renderBox(viewer, box, num, color, alpha);
}

Pose asPose(const cg::Transform& t) {
    return Pose(Point(t.location.x, t.location.y, t.location.z),
                Rotate(t.rotation.yaw * pi / 180,
                       t.rotation.pitch * pi / 180,
                       t.rotation.roll * pi / 180));
}

// Never mix points from different frames or evaluate a stale scan.
struct ScanBuffer {
    std::mutex mutex;
    std::condition_variable ready;
    std::uint64_t frameId = 0;
    PointCloudT::Ptr completed;

    void push(const csd::LidarMeasurement& scan) {
        PointCloudT::Ptr frame(new PointCloudT);
        for (const auto& d : scan) {
            const float r2 = d.x * d.x + d.y * d.y + d.z * d.z;
            if (std::isfinite(r2) && r2 > 8.0f) {
                frame->push_back(PointT(d.x, d.y, d.z));
            }
        }
        if (frame->size() < 100) return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (scan.GetFrame() < frameId) return;
            frameId = scan.GetFrame();
            completed = frame;
        }
        ready.notify_one();
    }

    PointCloudT::Ptr waitFor(std::uint64_t expected,
                             std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        ready.wait_for(lock, timeout, [&] {
            return completed && frameId >= expected;
        });
        if (completed && frameId < expected) completed.reset();
        if (!completed || frameId != expected) return PointCloudT::Ptr();
        PointCloudT::Ptr result = completed;
        completed.reset();
        return result;
    }
};

// Frame-synchronous optional radar/compass buffer. Sensor transforms
// and actor velocity are deliberately never read.
class MotionBuffer {
public:
    struct Packet {
        std::vector<RadarRay> rays;
        unsigned radarMask = 0;
        float compass = std::numeric_limits<float>::quiet_NaN();
        bool imuReceived = false;
    };

    void pushRadar(const csd::RadarMeasurement& scan, float mountYaw,
                   unsigned bit) {
        std::vector<RadarRay> rays;
        for (const auto& hit : scan) {
            if (!std::isfinite(hit.velocity) || !std::isfinite(hit.azimuth) ||
                !std::isfinite(hit.altitude) || !std::isfinite(hit.depth) ||
                hit.depth < 5.0f || std::abs(hit.velocity) > 60.0f)
                continue;
            const float angle = hit.azimuth + mountYaw;
            const float c = std::cos(hit.altitude);
            rays.push_back({c * std::cos(angle), c * std::sin(angle),
                            -hit.velocity});
        }
        std::lock_guard<std::mutex> lock(mutex_);
        Packet& p = packets_[scan.GetFrame()];
        if (p.radarMask & bit) return;
        p.radarMask |= bit;
        p.rays.insert(p.rays.end(), rays.begin(), rays.end());
        discardOld();
    }

    void pushImu(const csd::IMUMeasurement& imu) {
        std::lock_guard<std::mutex> lock(mutex_);
        Packet& p = packets_[imu.GetFrame()];
        p.compass = imu.GetCompass();
        p.imuReceived = true;
        discardOld();
    }

    bool take(std::uint64_t frame, Packet& result, bool partial = false) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = packets_.find(frame);
        if (it == packets_.end()) return false;
        Packet& p = it->second;
        if (!p.imuReceived || !p.radarMask ||
            (!partial && p.radarMask != 3)) return false;
        result = std::move(p);
        packets_.erase(it);
        return true;
    }

private:
    void discardOld() {
        while (packets_.size() > 12) packets_.erase(packets_.begin());
    }
    std::mutex mutex_;
    std::map<std::uint64_t, Packet> packets_;
};

// Restore simulator state and remove actors even if an exception occurs.
class ScopeExit {
public:
    explicit ScopeExit(std::function<void()> fn) : action_(std::move(fn)) {}
    ~ScopeExit() noexcept {
        try { action_(); }
        catch (const std::exception& e) {
            std::cerr << "Cleanup warning: " << e.what() << std::endl;
        }
        catch (...) { std::cerr << "Cleanup warning" << std::endl; }
    }
    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;
private:
    std::function<void()> action_;
};

} // namespace

int main(int argc, char** argv) try {
    bool withMotionPrior = false;
    bool recordScans = false;
    int updateHz = 40;
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--motion-prior") withMotionPrior = true;
        else if (option == "--record-scans") recordScans = true;
        else if (option == "--hz=20") updateHz = 20;
        else if (option == "--hz=30") updateHz = 30;
        else if (option == "--hz=40") updateHz = 40;
        else {
            std::cerr << "Usage: ./cloud_loc [--hz=20|30|40] [--motion-prior] [--record-scans]"
                      << std::endl;
            return 1;
        }
    }
    const double simulationDt = 1.0 / updateHz;
    std::cout << (withMotionPrior ?
        "Mode: LiDAR map ICP + optional radar/compass prediction" :
        "Mode: LiDAR-only localization") << std::endl;
    PointCloudT::Ptr mapCloud(new PointCloudT);
    if (pcl::io::loadPCDFile("map.pcd", *mapCloud) < 0 ||
        mapCloud->empty()) {
        std::cerr << "Cannot load map.pcd. Run from its directory." << std::endl;
        return 1;
    }
    std::cout << "Loaded " << mapCloud->size()
              << " data points from map.pcd" << std::endl;

    const PointCloudT::Ptr registrationMap = voxelFilter(mapCloud);
    if (registrationMap->size() < 100) {
        std::cerr << "Map has too few points." << std::endl;
        return 1;
    }
    ScanMatcher matcher(registrationMap, updateHz);

    auto client = cc::Client("localhost", 2000);
    client.SetTimeout(10s);
    auto world = client.GetWorld();
    auto blueprint_library = world.GetBlueprintLibrary();
    auto vehicles = blueprint_library->Filter("vehicle");
    auto map = world.GetMap();
    std::cout << "CARLA map: " << map->GetName() << std::endl;
    auto transform = map->GetRecommendedSpawnPoints()[1];
    std::cout << "Spawn point: x=" << transform.location.x
              << ", y=" << transform.location.y
              << ", z=" << transform.location.z
              << ", yaw=" << transform.rotation.yaw << std::endl;
    auto ego_actor = world.SpawnActor((*vehicles)[12], transform);
    ScopeExit removeVehicle([&] { ego_actor->Destroy(); });
    auto vehicle = boost::static_pointer_cast<cc::Vehicle>(ego_actor);

    // The simulation step and LiDAR rotation frequency use the same
    // rate, so each frame contains a complete 360-degree scan.
    const auto originalSettings = world.GetSettings();
    ScopeExit restoreSettings([&] { world.ApplySettings(originalSettings); });
    auto settings = originalSettings;
    settings.synchronous_mode = true;
    settings.fixed_delta_seconds = simulationDt;
    world.ApplySettings(settings);
    std::cout << "Synchronous simulation: " << updateHz
              << " Hz, " << simulationDt * 1000.0
              << " ms/tick, full LiDAR revolutions" << std::endl;

    auto lidar_bp = *(blueprint_library->Find("sensor.lidar.ray_cast"));
    lidar_bp.SetAttribute("upper_fov", "15");
    lidar_bp.SetAttribute("lower_fov", "-25");
    lidar_bp.SetAttribute("channels", "32");
    lidar_bp.SetAttribute("range", "30");
    lidar_bp.SetAttribute("rotation_frequency", std::to_string(updateHz));
    // Approximately 18,000 rays/frame at 40 Hz. Preserve the original
    // density in the 20 Hz compatibility mode.
    const int raysPerFrame = updateHz == 20 ? 25000 : 18000;
    lidar_bp.SetAttribute("points_per_second",
                          std::to_string(updateHz * raysPerFrame));
    const auto lidar_transform = cg::Transform(cg::Location(-0.5, 0, 1.8));
    auto lidar_actor = world.SpawnActor(lidar_bp, lidar_transform, ego_actor.get());
    auto lidar = boost::static_pointer_cast<cc::Sensor>(lidar_actor);
    const auto buffer = std::make_shared<ScanBuffer>();
    ScopeExit removeLidar([&] {
        try { lidar->Stop(); } catch (...) {}
        lidar_actor->Destroy();
    });

    // Ground truth is used ONLY to establish the exercise origin and
    // to evaluate/render results below, never in ScanMatcher::update().
    const Pose poseRef = asPose(vehicle->GetTransform());
    Pose pose(Point(0, 0, 0), Rotate(0, 0, 0));

    auto motionBuffer = std::make_shared<MotionBuffer>();
    std::vector<decltype(lidar)> motionSensors;
    ScopeExit removeMotionSensors([&] {
        for (const auto& sensor : motionSensors) {
            try { sensor->Stop(); } catch (...) {}
            try { sensor->Destroy(); } catch (...) {}
        }
    });
    if (withMotionPrior) {
        auto radarBp = *(blueprint_library->Find("sensor.other.radar"));
        radarBp.SetAttribute("horizontal_fov", "120");
        radarBp.SetAttribute("vertical_fov", "20");
        radarBp.SetAttribute("range", "80");
        radarBp.SetAttribute("points_per_second",
                             std::to_string(updateHz * 125));
        for (unsigned i = 0; i < 2; ++i) {
            const float mountYaw = i ? static_cast<float>(pi) : 0.0f;
            auto actor = world.SpawnActor(radarBp,
                cg::Transform(cg::Location(0, 0, 2.6),
                              cg::Rotation(0, i ? 180.0f : 0.0f, 0)),
                ego_actor.get());
            auto sensor = boost::static_pointer_cast<cc::Sensor>(actor);
            motionSensors.push_back(sensor);
            const unsigned bit = 1u << i;
            sensor->Listen([motionBuffer, mountYaw, bit](auto data) {
                auto radar = boost::static_pointer_cast<csd::RadarMeasurement>(data);
                motionBuffer->pushRadar(*radar, mountYaw, bit);
            });
        }
        auto imuBp = *(blueprint_library->Find("sensor.other.imu"));
        auto imuActor = world.SpawnActor(imuBp,
            cg::Transform(cg::Location(0, 0, 0)), ego_actor.get());
        auto imu = boost::static_pointer_cast<cc::Sensor>(imuActor);
        motionSensors.push_back(imu);
        imu->Listen([motionBuffer](auto data) {
            auto measurement = boost::static_pointer_cast<csd::IMUMeasurement>(data);
            motionBuffer->pushImu(*measurement);
        });
    }
    float initialCompass = std::numeric_limits<float>::quiet_NaN();
    unsigned motionReceived = 0;
    unsigned motionMissed = 0;

    pcl::visualization::PCLVisualizer::Ptr viewer(
        new pcl::visualization::PCLVisualizer("3D Viewer"));
    viewer->setBackgroundColor(0, 0, 0);
    viewer->registerKeyboardCallback(keyboardEventOccurred, (void*)&viewer);
    renderPointCloud(viewer, mapCloud, "map", Color(0, 0, 1));

    lidar->Listen([buffer](auto data) {
        auto scan = boost::static_pointer_cast<csd::LidarMeasurement>(data);
        buffer->push(*scan);
    });

    double maxError = 0.0;
    bool receivedFirstScan = false;
    // Evaluation-only trace. Ground truth never enters ScanMatcher.
    std::ofstream diagnostics("localization_debug.csv");
    std::ofstream replay;
    if (recordScans) {
        replay.open("localization_replay.bin", std::ios::binary);
        replay.write("LIDAR01", 7);
    }
    diagnostics << "frame,scan_received,processing_ms,distance_m,"
        "true_x,true_y,estimate_x,estimate_y,odom_x,odom_y,"
        "pose_error_m,max_error_m,radar_speed_mps,radar_inliers,radar_valid,"
        "odom_candidate_step_m,map_innovation_m,accepted_step_m,odom_overlap,"
        "map_overlap,map_rmse_m,odom_candidate_ok,map_candidate_ok,status\n";
    diagnostics << std::fixed << std::setprecision(6);
    unsigned wallUpdateCount = 0;
    double wallUpdatesHz = 0.0;
    auto wallRateStart = std::chrono::steady_clock::now();
    while (!viewer->wasStopped()) {
        viewer->spinOnce(1);
        while (receivedFirstScan && (!withMotionPrior || motionReceived >= 2)
               && !commands.empty()) {
            const auto response = commands.front();
            commands.erase(commands.begin());
            accuate(response, control);
            vehicle->ApplyControl(control);
        }
        if (refresh_view) {
            viewer->setCameraPosition(pose.position.x, pose.position.y, 60,
                                      pose.position.x + 1, pose.position.y + 1,
                                      0, 0, 0, 1);
            refresh_view = false;
        }
        // Exactly one synchronous tick for each localization cycle.
        const std::uint64_t expectedFrame = world.Tick(10s);
        // Wake immediately when the matching sensor frame arrives,
        // instead of repeatedly sleeping/polling for it.
        PointCloudT::Ptr scanCloud = buffer->waitFor(expectedFrame, 1500ms);

        MotionObservation motionObservation;
        if (withMotionPrior) {
            MotionBuffer::Packet packet;
            bool received = false;
            const auto motionDeadline =
                std::chrono::steady_clock::now() + 250ms;
            do {
                received = motionBuffer->take(expectedFrame, packet);
                if (!received) std::this_thread::sleep_for(1ms);
            } while (!received &&
                     std::chrono::steady_clock::now() < motionDeadline);
            if (!received) received = motionBuffer->take(expectedFrame, packet, true);
            if (received && std::isfinite(packet.compass)) {
                if (!std::isfinite(initialCompass)) initialCompass = packet.compass;
                const VelocityEstimate velocity = fitRadarVelocity(packet.rays);
                motionObservation = makeMotionObservation(velocity,
                    packet.compass, initialCompass,
                    static_cast<float>(poseRef.rotation.yaw),
                    static_cast<float>(simulationDt));
            }
            if (motionObservation.valid) ++motionReceived;
            else if (++motionMissed % updateHz == 0)
                std::cerr << "Optional motion sensor unavailable on frame "
                          << expectedFrame << std::endl;
            // If radar has not provided usable data at startup, report the
            // issue and permit the standard LiDAR-only fallback.
            if (motionReceived < 2 && motionMissed > 2u * updateHz) {
                std::cerr << "Motion prior not available; restart without "
                          << "--motion-prior to use LiDAR only." << std::endl;
                return 1;
            }
        }
        double localizationMs = -1.0;
        if (scanCloud) {
            receivedFirstScan = true;
            ++wallUpdateCount;
            // Step 1: Voxel-grid downsampling.
            const PointCloudT::Ptr cloudFiltered = voxelFilter(scanCloud);

            // Step 2: LiDAR-only localization (map ICP with keyframe prior).
            const auto localizationStart = std::chrono::steady_clock::now();
            if (recordScans && replay) {
                // Sequence: uint64 frame, uint32 point count, float32 XYZ.
                const std::uint32_t count =
                    static_cast<std::uint32_t>(cloudFiltered->size());
                replay.write(reinterpret_cast<const char*>(&expectedFrame),
                             sizeof(expectedFrame));
                replay.write(reinterpret_cast<const char*>(&count), sizeof(count));
                for (const auto& p : cloudFiltered->points) {
                    replay.write(reinterpret_cast<const char*>(&p.x), sizeof(float));
                    replay.write(reinterpret_cast<const char*>(&p.y), sizeof(float));
                    replay.write(reinterpret_cast<const char*>(&p.z), sizeof(float));
                }
                replay.flush();
            }
            const Matrix poseTransform = matcher.update(cloudFiltered, motionObservation);
            localizationMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - localizationStart).count();
            if (expectedFrame % updateHz == 0) {
                std::cout << "Frame " << expectedFrame << " | localization: "
                          << localizationMs << " ms" << std::endl;
            }
            pose = getPose(poseTransform.cast<double>());

            // Step 3: Transform the raw scan into the reference map frame.
            PointCloudT::Ptr transformedCloud(new PointCloudT);
            pcl::transformPointCloud(*cloudFiltered, *transformedCloud,
                                     matcher.scanTransform());
            // Reuse the existing VTK actor rather than recreating it
            // on every frame. This only affects rendering, not matching.
            pcl::visualization::PointCloudColorHandlerCustom<PointT>
                scanColor(transformedCloud, 255, 0, 0);
            if (!viewer->updatePointCloud<PointT>(transformedCloud,
                                                 scanColor, "scan")) {
                renderPointCloud(viewer, transformedCloud, "scan",
                                 Color(1, 0, 0), 2);
            }
        } else {
            // A missing sensor frame is visible as a localization failure.
            // Continue evaluating the last estimate rather than hiding error.
            matcher.missingFrame();
            std::cerr << "No LiDAR scan for frame " << expectedFrame << std::endl;
        }

        // Evaluation only. Preserve the original distance/error criteria.
        Pose truePose = asPose(vehicle->GetTransform()) - poseRef;
        viewer->removeAllShapes();
        drawCar(truePose, 0, Color(1, 0, 0), 0.7, viewer);
        drawCar(pose, 1, Color(0, 1, 0), 0.35, viewer);
        const double theta = truePose.rotation.yaw;
        const double stheta = control.steer * pi / 4 + theta;
        renderRay(viewer,
                  Point(truePose.position.x + 2 * std::cos(theta),
                        truePose.position.y + 2 * std::sin(theta),
                        truePose.position.z),
                  Point(truePose.position.x + 4 * std::cos(stheta),
                        truePose.position.y + 4 * std::sin(stheta),
                        truePose.position.z),
                  "steer", Color(0, 1, 0));

        const double poseError = std::hypot(truePose.position.x - pose.position.x,
                                          truePose.position.y - pose.position.y);
        maxError = std::max(maxError, poseError);
        const double distDriven =
            std::hypot(truePose.position.x, truePose.position.y);
        const Matrix odomDebug = matcher.odometryTransform();
        diagnostics << expectedFrame << ',' << (scanCloud ? 1 : 0) << ','
                    << localizationMs << ',' << distDriven << ','
                    << truePose.position.x << ',' << truePose.position.y << ','
                    << pose.position.x << ',' << pose.position.y << ','
                    << odomDebug(0, 3) << ',' << odomDebug(1, 3) << ','
                    << poseError << ',' << maxError << ','
                    << motionObservation.speed << ',' << motionObservation.inliers << ','
                    << (motionObservation.valid ? 1 : 0) << ',';
        matcher.writeDiagnostics(diagnostics);
        diagnostics << ',' << matcher.status() << '\n';
        if (expectedFrame % updateHz == 0) diagnostics.flush();

        const auto wallNow = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(
            wallNow - wallRateStart).count();
        if (elapsed >= 1.0) {
            wallUpdatesHz = wallUpdateCount / elapsed;
            wallUpdateCount = 0;
            wallRateStart = wallNow;
        }
        std::ostringstream rateText;
        rateText << "Update: " << updateHz << " Hz sim / "
                 << std::fixed << std::setprecision(1) << wallUpdatesHz
                 << " Hz wall";
        viewer->addText(rateText.str(), 15, 160, 15,
                        1.0, 1.0, 1.0, "updateRate", 0);

        viewer->addText("Distance: " + std::to_string(distDriven) + " m",
                        15, 105, 20, 1.0, 1.0, 1.0, "dist", 0);
        viewer->addText("Pose error: " + std::to_string(poseError) + " m",
                        15, 75, 20, 1.0, 1.0, 1.0, "derror", 0);
        viewer->addText("Max Error: " + std::to_string(maxError) + " m",
                        15, 45, 20, 1.0, 1.0, 1.0, "maxE", 0);
        viewer->addText(matcher.status(), 15, 135, 16,
                        1.0, 1.0, 0.0, "matcher", 0);
        if (maxError > 1.2) {
            viewer->addText("Try Again", 15, 15, 20,
                            1.0, 0.0, 0.0, "eval", 0);
        } else if (distDriven >= 170.0) {
            viewer->addText("Passed!", 15, 15, 20,
                            0.0, 1.0, 0.0, "eval", 0);
        }

    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "cloud_loc failed: " << e.what() << std::endl;
    return 1;
}
