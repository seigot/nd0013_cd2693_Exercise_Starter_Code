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

#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/icp.h>
#include <pcl/visualization/pcl_visualizer.h>
#include "helper.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace cc = carla::client;
namespace cg = carla::geom;
namespace csd = carla::sensor::data;
using namespace std::chrono_literals;

namespace {

constexpr float kVoxelSize = 0.30f;
constexpr float kStationaryDistance = 0.06f;
constexpr float kStationaryYaw = 0.006f;
constexpr float kMapCorrectionLimit = 0.65f;
constexpr float kMapYawCorrectionLimit = 0.10f;

using Matrix = Eigen::Matrix4f;

PointCloudT::Ptr voxelFilter(const PointCloudT::ConstPtr& input) {
    PointCloudT::Ptr output(new PointCloudT);
    pcl::VoxelGrid<PointT> voxel;
    voxel.setInputCloud(input);
    voxel.setLeafSize(kVoxelSize, kVoxelSize, kVoxelSize);
    voxel.filter(*output);
    return output;
}

float yawOf(const Matrix& t) {
    return std::atan2(t(1, 0), t(0, 0));
}

float xyDistance(const Matrix& t) {
    return std::hypot(t(0, 3), t(1, 3));
}

// The provided road is approximately planar. Match XYZ points, but
// constrain the vehicle state to x, y and yaw to prevent tilt/height drift.
Matrix planar(const Matrix& t) {
    Matrix result = Matrix::Identity();
    const float yaw = yawOf(t);
    result(0, 0) = std::cos(yaw);
    result(0, 1) = -std::sin(yaw);
    result(1, 0) = std::sin(yaw);
    result(1, 1) = std::cos(yaw);
    result(0, 3) = t(0, 3);
    result(1, 3) = t(1, 3);
    return result;
}

struct Quality {
    float overlap = 0.0f;
    float rmse = std::numeric_limits<float>::infinity();
    float cost = std::numeric_limits<float>::infinity();

    bool usable(float minOverlap, float maxRmse) const {
        return overlap >= minOverlap && rmse <= maxRmse;
    }
};

// Evaluate alignment independently of the ICP convergence flag.
// Include unmatched samples in the cost, rather than rewarding solutions
// that only match a very small subset of points.
Quality measure(const PointCloudT::ConstPtr& source,
                pcl::KdTreeFLANN<PointT>& targetTree,
                const Matrix& t, float radius) {
    Quality q;
    if (source->empty() || !t.allFinite()) {
        return q;
    }
    const float limit2 = radius * radius;
    const std::size_t stride =
        std::max<std::size_t>(1, source->size() / 1800);
    std::vector<int> index(1);
    std::vector<float> distance2(1);
    std::size_t count = 0;
    std::size_t inliers = 0;
    double squaredError = 0.0;
    double clippedError = 0.0;
    for (std::size_t i = 0; i < source->size(); i += stride) {
        const PointT& p = source->points[i];
        const Eigen::Vector4f v =
            t * Eigen::Vector4f(p.x, p.y, p.z, 1.0f);
        const PointT query(v.x(), v.y(), v.z());
        ++count;
        if (targetTree.nearestKSearch(query, 1, index, distance2) > 0 &&
            distance2[0] <= limit2) {
            ++inliers;
            squaredError += distance2[0];
            clippedError += distance2[0];
        } else {
            clippedError += limit2;
        }
    }
    q.overlap = static_cast<float>(inliers) / count;
    q.cost = static_cast<float>(clippedError / count);
    if (inliers != 0) {
        q.rmse = static_cast<float>(std::sqrt(squaredError / inliers));
    }
    return q;
}

void configureICP(pcl::IterativeClosestPoint<PointT, PointT>& icp,
                  float correspondence, int iterations) {
    icp.setMaximumIterations(iterations);
    icp.setMaxCorrespondenceDistance(correspondence);
    icp.setTransformationEpsilon(1e-6);
    icp.setEuclideanFitnessEpsilon(1e-5);
}

class ScanMatcher {
public:
    explicit ScanMatcher(const PointCloudT::ConstPtr& map)
        : map_(map) {
        mapTree_.setInputCloud(map_);
        mapICP_.setInputTarget(map_);
        configureICP(mapICP_, 1.25f, 28);
        configureICP(odomICP_, 1.8f, 35);
    }

    Matrix update(const PointCloudT::ConstPtr& scan) {
        if (scan->size() < 100) {
            status_ = "Too few LiDAR points";
            return pose_;
        }

        if (!previousScan_) {
            // The map's origin is the known initial pose in this exercise.
            // Do not allow a first-scan global ICP jump to overwrite it.
            previousScan_ = scan;
            pcl::io::savePCDFileASCII("initial_scan.pcd", *scan);
            std::cout << "Saved initial_scan.pcd (" << scan->size()
                      << " points)" << std::endl;
            const Quality initial = measure(scan, mapTree_, pose_, 0.9f);
            std::cout << "Initial map overlap: " << initial.overlap * 100.0f
                      << "%, RMSE: " << initial.rmse << " m" << std::endl;
            if (!initial.usable(0.35f, 0.65f)) {
                std::cerr << "WARNING: Low initial scan/map agreement. "
                             "Check CARLA town, spawn point and map.pcd."
                          << std::endl;
            }
            status_ = "Initialized";
            return pose_;
        }

        // Estimate motion from two LiDAR scans (current -> previous).
        // This is an independent prior for map matching, not ground truth.
        pcl::KdTreeFLANN<PointT> previousTree;
        previousTree.setInputCloud(previousScan_);
        odomICP_.setInputSource(scan);
        odomICP_.setInputTarget(previousScan_);
        PointCloudT aligned;
        odomICP_.align(aligned, lastDelta_);

        if (!odomICP_.hasConverged() ||
            !odomICP_.getFinalTransformation().allFinite()) {
            status_ = "Odometry not converged";
            lastDelta_ = Matrix::Identity();
            return pose_;
        }

        const Matrix delta = planar(odomICP_.getFinalTransformation());
        const Quality odomQuality = measure(scan, previousTree, delta, 0.85f);
        if (!odomQuality.usable(0.40f, 0.60f) ||
            xyDistance(delta) > 3.0f || std::abs(yawOf(delta)) > 0.35f) {
            status_ = "Odometry rejected";
            lastDelta_ = Matrix::Identity();
            return pose_;
        }

        // If the scans indicate no motion, retain the initialized/last pose.
        // Retain the reference scan too so real small motion can accumulate.
        const Quality noMotion =
            measure(scan, previousTree, Matrix::Identity(), 0.85f);
        const bool weakMotion =
            xyDistance(delta) < 0.15f && std::abs(yawOf(delta)) < 0.015f &&
            noMotion.cost - odomQuality.cost < 0.003f;
        if ((xyDistance(delta) < kStationaryDistance &&
             std::abs(yawOf(delta)) < kStationaryYaw) || weakMotion) {
            status_ = "Stationary (LiDAR)";
            lastDelta_ = Matrix::Identity();
            return pose_;
        }

        const Matrix predicted = planar(pose_ * delta);
        const Quality before = measure(scan, mapTree_, predicted, 0.9f);
        Matrix accepted = predicted;
        status_ = "LiDAR odometry (map rejected)";

        // Scan-to-map correction starts from the LiDAR motion prior.
        mapICP_.setInputSource(scan);
        mapICP_.align(aligned, predicted);
        if (mapICP_.hasConverged() &&
            mapICP_.getFinalTransformation().allFinite()) {
            const Matrix candidate = planar(mapICP_.getFinalTransformation());
            const Matrix correction = planar(predicted.inverse() * candidate);
            const Quality after = measure(scan, mapTree_, candidate, 0.9f);

            // Accept only small corrections with adequate overlap and
            // improvement in the clipped point-to-map error.
            if (after.usable(0.35f, 0.65f) &&
                after.cost <= before.cost &&
                xyDistance(correction) <= kMapCorrectionLimit &&
                std::abs(yawOf(correction)) <= kMapYawCorrectionLimit) {
                // Blend translation and yaw to limit residual map mismatch.
                // All corrections come from LiDAR registration.
                Matrix step = Matrix::Identity();
                const float angle = 0.65f * yawOf(correction);
                step(0, 0) = std::cos(angle);
                step(0, 1) = -std::sin(angle);
                step(1, 0) = std::sin(angle);
                step(1, 1) = std::cos(angle);
                step(0, 3) = 0.65f * correction(0, 3);
                step(1, 3) = 0.65f * correction(1, 3);
                accepted = planar(predicted * step);
                status_ = "Scan-to-map ICP";
            }
        }

        pose_ = accepted;
        previousScan_ = scan;
        lastDelta_ = delta;
        const Quality finalQuality = measure(scan, mapTree_, pose_, 0.9f);
        if (++movingUpdates_ % 10 == 0) {
            std::cout << status_ << " | map overlap: "
                      << finalQuality.overlap * 100.0f
                      << "% | map RMSE: " << finalQuality.rmse
                      << " m" << std::endl;
        }
        return pose_;
    }

    const std::string& status() const { return status_; }

private:
    PointCloudT::ConstPtr map_;
    PointCloudT::ConstPtr previousScan_;
    pcl::KdTreeFLANN<PointT> mapTree_;
    pcl::IterativeClosestPoint<PointT, PointT> mapICP_, odomICP_;
    Matrix pose_ = Matrix::Identity();
    Matrix lastDelta_ = Matrix::Identity();
    std::string status_ = "Waiting for LiDAR";
    unsigned movingUpdates_ = 0;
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

// Serialize access to the scan published by CARLA's sensor callback.
struct ScanBuffer {
    std::mutex mutex;
    std::atomic<bool> ready{false};
    PointCloudT::Ptr completed;

    void push(const csd::LidarMeasurement& scan) {
        std::lock_guard<std::mutex> guard(mutex);
        if (ready.load()) {
            return;
        }
        // One full revolution per measurement in synchronous mode.
        // Do not concatenate scans taken at different vehicle poses.
        PointCloudT::Ptr frame(new PointCloudT);
        for (const auto& d : scan) {
            const float r2 = d.x * d.x + d.y * d.y + d.z * d.z;
            if (std::isfinite(r2) && r2 > 8.0f) {
                frame->push_back(PointT(d.x, d.y, d.z));
            }
        }
        if (frame->size() >= 100) {
            completed = frame;
            ready.store(true);
        }
    }

    PointCloudT::Ptr get() {
        std::lock_guard<std::mutex> guard(mutex);
        return completed;
    }

    void resume() {
        std::lock_guard<std::mutex> guard(mutex);
        ready.store(false);
    }
};

} // namespace

int main() {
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
    ScanMatcher matcher(registrationMap);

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
    auto vehicle = boost::static_pointer_cast<cc::Vehicle>(ego_actor);

    // Use a fixed 0.05 s simulation step so a 20 Hz LiDAR completes
    // a full 360-degree rotation at every simulation step.
    const auto originalSettings = world.GetSettings();
    auto settings = originalSettings;
    settings.synchronous_mode = true;
    settings.fixed_delta_seconds = 0.05;
    world.ApplySettings(settings);
    std::cout << "Synchronous simulation: 20 Hz, full LiDAR revolutions"
              << std::endl;

    auto lidar_bp = *(blueprint_library->Find("sensor.lidar.ray_cast"));
    lidar_bp.SetAttribute("upper_fov", "15");
    lidar_bp.SetAttribute("lower_fov", "-25");
    lidar_bp.SetAttribute("channels", "32");
    lidar_bp.SetAttribute("range", "30");
    lidar_bp.SetAttribute("rotation_frequency", "20");
    lidar_bp.SetAttribute("points_per_second", "500000");
    const auto lidar_transform = cg::Transform(cg::Location(-0.5, 0, 1.8));
    auto lidar_actor = world.SpawnActor(lidar_bp, lidar_transform, ego_actor.get());
    auto lidar = boost::static_pointer_cast<cc::Sensor>(lidar_actor);

    // Ground truth is used ONLY to establish the exercise origin and
    // to evaluate/render results below, never in ScanMatcher::update().
    const Pose poseRef = asPose(vehicle->GetTransform());
    Pose pose(Point(0, 0, 0), Rotate(0, 0, 0));

    pcl::visualization::PCLVisualizer::Ptr viewer(
        new pcl::visualization::PCLVisualizer("3D Viewer"));
    viewer->setBackgroundColor(0, 0, 0);
    viewer->registerKeyboardCallback(keyboardEventOccurred, (void*)&viewer);
    renderPointCloud(viewer, mapCloud, "map", Color(0, 0, 1));

    ScanBuffer buffer;
    lidar->Listen([&buffer](auto data) {
        auto scan = boost::static_pointer_cast<csd::LidarMeasurement>(data);
        buffer.push(*scan);
    });

    double maxError = 0.0;
    while (!viewer->wasStopped()) {
        viewer->spinOnce(1);
        while (!commands.empty()) {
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
        if (!buffer.ready.load()) {
            world.Tick(5s);
            // Allow the sensor callback to deliver this frame before the
            // next simulation tick. The server is paused during matching.
            const auto deadline = std::chrono::steady_clock::now() + 500ms;
            while (!buffer.ready.load() &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(2ms);
            }
            continue;
        }

        const PointCloudT::Ptr scanCloud = buffer.get();

        // TODO 1: Voxel-grid downsampling.
        const PointCloudT::Ptr cloudFiltered = voxelFilter(scanCloud);

        // TODO 2: LiDAR-only pose estimation (scan-to-scan + scan-to-map ICP).
        const Matrix poseTransform = matcher.update(cloudFiltered);
        pose = getPose(poseTransform.cast<double>());

        // TODO 3: Transform the scan into the map frame and render it.
        PointCloudT::Ptr transformedCloud(new PointCloudT);
        pcl::transformPointCloud(*cloudFiltered, *transformedCloud, poseTransform);
        viewer->removePointCloud("scan");
        renderPointCloud(viewer, transformedCloud, "scan", Color(1, 0, 0), 2);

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

        buffer.resume();
    }

    lidar->Stop();
    lidar_actor->Destroy();
    ego_actor->Destroy();
    world.ApplySettings(originalSettings);
    return 0;
}
