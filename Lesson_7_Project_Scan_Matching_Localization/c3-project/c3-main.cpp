
#include <carla/client/Client.h>
#include <carla/client/ActorBlueprint.h>
#include <carla/client/BlueprintLibrary.h>
#include <carla/client/Map.h>
#include <carla/geom/Location.h>
#include <carla/geom/Transform.h>
#include <carla/client/Sensor.h>
#include <carla/sensor/data/LidarMeasurement.h>
#include <carla/client/Vehicle.h>

#include <thread>
#include <string>
#include <sstream>
#include <chrono>
#include <ctime>
#include <atomic>
#include <algorithm>
#include <cmath>

#include <pcl/io/pcd_io.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/registration/icp.h>
#include <pcl/registration/ndt.h>
#include <pcl/common/transforms.h>
#include <pcl/console/time.h>

#include "helper.h"

namespace cc = carla::client;
namespace cg = carla::geom;
namespace csd = carla::sensor::data;

using namespace std::chrono_literals;
using namespace std::string_literals;
using namespace std;

PointCloudT pclCloud;
cc::Vehicle::Control control;
std::chrono::time_point<std::chrono::system_clock> currentTime;
vector<ControlState> cs;

bool refresh_view = false;

void keyboardEventOccurred(
    const pcl::visualization::KeyboardEvent& event,
    void* viewer)
{
    if (event.getKeySym() == "Right" && event.keyDown()) {
        cs.push_back(ControlState(0, -0.02, 0));
    }
    else if (event.getKeySym() == "Left" && event.keyDown()) {
        cs.push_back(ControlState(0, 0.02, 0));
    }

    if (event.getKeySym() == "Up" && event.keyDown()) {
        cs.push_back(ControlState(0.1, 0, 0));
    }
    else if (event.getKeySym() == "Down" && event.keyDown()) {
        cs.push_back(ControlState(-0.1, 0, 0));
    }

    if (event.getKeySym() == "a" && event.keyDown()) {
        refresh_view = true;
    }
}

void Accuate(
    ControlState response,
    cc::Vehicle::Control& state)
{
    if (response.t > 0) {
        if (!state.reverse) {
            state.throttle =
                min(state.throttle + response.t, 1.0f);
        }
        else {
            state.reverse = false;
            state.throttle = min(response.t, 1.0f);
        }
    }
    else if (response.t < 0) {
        response.t = -response.t;

        if (state.reverse) {
            state.throttle =
                min(state.throttle + response.t, 1.0f);
        }
        else {
            state.reverse = true;
            state.throttle = min(response.t, 1.0f);
        }
    }

    state.steer =
        min(max(state.steer + response.s, -1.0f), 1.0f);

    state.brake = response.b;
}

void drawCar(
    Pose pose,
    int num,
    Color color,
    double alpha,
    pcl::visualization::PCLVisualizer::Ptr& viewer)
{
    BoxQ box;

    box.bboxTransform = Eigen::Vector3f(
        pose.position.x,
        pose.position.y,
        0
    );

    box.bboxQuaternion =
        getQuaternion(pose.rotation.yaw);

    box.cube_length = 4;
    box.cube_width = 2;
    box.cube_height = 2;

    renderBox(viewer, box, num, color, alpha);
}

// ==================================================
// ADDED: ICP scan matching function
// ==================================================

Eigen::Matrix4f runICP(
    pcl::IterativeClosestPoint<PointT, PointT>& icp,
    const PointCloudT::Ptr& scan,
    const Eigen::Matrix4f& initialGuess)
{
    if (scan->empty()) {
        return initialGuess;
    }

    icp.setInputSource(scan);

    PointCloudT alignedCloud;

    icp.align(alignedCloud, initialGuess);

    if (icp.hasConverged()) {
        Eigen::Matrix4f result =
            icp.getFinalTransformation();

        if (result.allFinite()) {
            return result;
        }
    }

    return initialGuess;
}

int main()
{
    // Connect to CARLA
    auto client = cc::Client("localhost", 2000);
    client.SetTimeout(2s);

    auto world = client.GetWorld();

    auto blueprint_library =
        world.GetBlueprintLibrary();

    auto vehicles =
        blueprint_library->Filter("vehicle");

    auto map = world.GetMap();

    auto transform =
        map->GetRecommendedSpawnPoints()[1];

    auto ego_actor =
        world.SpawnActor((*vehicles)[12], transform);

    // Create LiDAR
    auto lidar_bp =
        *(blueprint_library->Find("sensor.lidar.ray_cast"));

    lidar_bp.SetAttribute("upper_fov", "15");
    lidar_bp.SetAttribute("lower_fov", "-25");
    lidar_bp.SetAttribute("channels", "32");
    lidar_bp.SetAttribute("range", "30");
    lidar_bp.SetAttribute("rotation_frequency", "60");
    lidar_bp.SetAttribute("points_per_second", "500000");

    auto user_offset = cg::Location(0, 0, 0);

    auto lidar_transform = cg::Transform(
        cg::Location(-0.5, 0, 1.8) + user_offset
    );

    auto lidar_actor = world.SpawnActor(
        lidar_bp,
        lidar_transform,
        ego_actor.get()
    );

    auto lidar =
        boost::static_pointer_cast<cc::Sensor>(lidar_actor);

    // MODIFIED: Thread-safe scan flag
    std::atomic<bool> new_scan{true};

    std::chrono::time_point<std::chrono::system_clock>
        lastScanTime, startTime;

    // Create viewer
    pcl::visualization::PCLVisualizer::Ptr viewer(
        new pcl::visualization::PCLVisualizer("3D Viewer")
    );

    viewer->setBackgroundColor(0, 0, 0);

    viewer->registerKeyboardCallback(
        keyboardEventOccurred,
        (void*)&viewer
    );

    auto vehicle =
        boost::static_pointer_cast<cc::Vehicle>(ego_actor);

    Pose pose(Point(0, 0, 0), Rotate(0, 0, 0));

    // Load point cloud map
    PointCloudT::Ptr mapCloud(new PointCloudT);

    if (pcl::io::loadPCDFile("map.pcd", *mapCloud) < 0) {
        cerr << "Failed to load map.pcd" << endl;
        return 1;
    }

    cout << "Loaded "
         << mapCloud->points.size()
         << " data points from map.pcd"
         << endl;

    renderPointCloud(
        viewer,
        mapCloud,
        "map",
        Color(0, 0, 1)
    );

    // ==================================================
    // ADDED: Initialize ICP
    // ==================================================

    pcl::IterativeClosestPoint<PointT, PointT> icp;

    icp.setInputTarget(mapCloud);
    icp.setMaximumIterations(30);
    icp.setMaxCorrespondenceDistance(3.0);
    icp.setTransformationEpsilon(1e-6);
    icp.setEuclideanFitnessEpsilon(1e-4);

    // Initial pose transformation
    Eigen::Matrix4f poseTransform =
        Eigen::Matrix4f::Identity();

    // Point clouds
    PointCloudT::Ptr cloudFiltered(new PointCloudT);
    PointCloudT::Ptr scanCloud(new PointCloudT);
    PointCloudT::Ptr transformedCloud(new PointCloudT);

    // ADDED: Initialize voxel filter
    pcl::VoxelGrid<PointT> voxelFilter;

    voxelFilter.setLeafSize(0.5f, 0.5f, 0.5f);

    // LiDAR callback
    lidar->Listen(
        [&new_scan, &lastScanTime, &scanCloud](auto data)
    {
        if (new_scan) {
            auto scan =
                boost::static_pointer_cast<
                    csd::LidarMeasurement>(data);

            for (auto detection : *scan) {
                if (
                    detection.x * detection.x +
                    detection.y * detection.y +
                    detection.z * detection.z > 8.0
                ) {
                    pclCloud.points.push_back(
                        PointT(
                            detection.x,
                            detection.y,
                            detection.z
                        )
                    );
                }
            }

            if (pclCloud.points.size() > 5000) {

                lastScanTime =
                    std::chrono::system_clock::now();

                *scanCloud = pclCloud;

                // Set point cloud metadata
                scanCloud->width = scanCloud->points.size();
                scanCloud->height = 1;

                new_scan = false;
            }
        }
    });

    // Ground truth reference for evaluation
    auto initialTransform = vehicle->GetTransform();

    Pose poseRef(
        Point(
            initialTransform.location.x,
            initialTransform.location.y,
            initialTransform.location.z
        ),
        Rotate(
            initialTransform.rotation.yaw * pi / 180,
            initialTransform.rotation.pitch * pi / 180,
            initialTransform.rotation.roll * pi / 180
        )
    );

    double maxError = 0;

    // Main loop
    while (!viewer->wasStopped()) {

        while (new_scan) {
            std::this_thread::sleep_for(0.1s);
            world.Tick(1s);
        }

        // Reset camera
        if (refresh_view) {

            viewer->setCameraPosition(
                pose.position.x,
                pose.position.y,
                60,
                pose.position.x + 1,
                pose.position.y + 1,
                0,
                0,
                0,
                1
            );

            refresh_view = false;
        }

        viewer->removeShape("box0");
        viewer->removeShape("boxFill0");

        // Actual vehicle pose for evaluation only
        auto vehicleTransform = vehicle->GetTransform();

        Pose truePose = Pose(
            Point(
                vehicleTransform.location.x,
                vehicleTransform.location.y,
                vehicleTransform.location.z
            ),
            Rotate(
                vehicleTransform.rotation.yaw * pi / 180,
                vehicleTransform.rotation.pitch * pi / 180,
                vehicleTransform.rotation.roll * pi / 180
            )
        ) - poseRef;

        drawCar(
            truePose,
            0,
            Color(1, 0, 0),
            0.7,
            viewer
        );

        // Draw steering direction
        double theta = truePose.rotation.yaw;
        double stheta =
            control.steer * pi / 4 + theta;

        viewer->removeShape("steer");

        renderRay(
            viewer,
            Point(
                truePose.position.x + 2 * cos(theta),
                truePose.position.y + 2 * sin(theta),
                truePose.position.z
            ),
            Point(
                truePose.position.x + 4 * cos(stheta),
                truePose.position.y + 4 * sin(stheta),
                truePose.position.z
            ),
            "steer",
            Color(0, 1, 0)
        );

        // Manual vehicle control
        ControlState accuate(0, 0, 1);

        if (!cs.empty()) {
            accuate = cs.back();
            cs.clear();

            Accuate(accuate, control);
            vehicle->ApplyControl(control);
        }

        viewer->spinOnce();

        if (!new_scan) {

            // ==========================================
            // TODO 1: Filter scan using voxel filter
            // ==========================================

            voxelFilter.setInputCloud(scanCloud);

            voxelFilter.filter(*cloudFiltered);

            // ==========================================
            // TODO 2: Estimate pose using ICP
            // ==========================================

            poseTransform = runICP(
                icp,
                cloudFiltered,
                poseTransform
            );

            // Convert transformation matrix to Pose
            pose = getPose(poseTransform.cast<double>());

            // ==========================================
            // TODO 3: Transform the scan
            // ==========================================

            pcl::transformPointCloud(
                *cloudFiltered,
                *transformedCloud,
                poseTransform
            );

            // Render the transformed scan
            viewer->removePointCloud("scan");

            renderPointCloud(
                viewer,
                transformedCloud,
                "scan",
                Color(1, 0, 0)
            );

            viewer->removeAllShapes();

            // Draw estimated vehicle pose
            drawCar(
                pose,
                1,
                Color(0, 1, 0),
                0.35,
                viewer
            );

            // ==========================================
            // Evaluate localization accuracy
            // Ground truth is used only for evaluation
            // ==========================================

            double dx =
                truePose.position.x - pose.position.x;

            double dy =
                truePose.position.y - pose.position.y;

            double poseError =
                sqrt(dx * dx + dy * dy);

            if (poseError > maxError) {
                maxError = poseError;
            }

            double distDriven = sqrt(
                truePose.position.x *
                truePose.position.x +
                truePose.position.y *
                truePose.position.y
            );

            viewer->removeShape("maxE");

            viewer->addText(
                "Max Error: " + to_string(maxError) + " m",
                200, 100, 32,
                1.0, 1.0, 1.0,
                "maxE", 0
            );

            viewer->removeShape("derror");

            viewer->addText(
                "Pose error: " + to_string(poseError) + " m",
                200, 150, 32,
                1.0, 1.0, 1.0,
                "derror", 0
            );

            viewer->removeShape("dist");

            viewer->addText(
                "Distance: " + to_string(distDriven) + " m",
                200, 200, 32,
                1.0, 1.0, 1.0,
                "dist", 0
            );

            // Project evaluation
            if (maxError > 1.2 || distDriven >= 170.0) {

                viewer->removeShape("eval");

                if (maxError > 1.2) {

                    viewer->addText(
                        "Try Again",
                        200, 50, 32,
                        1.0, 0.0, 0.0,
                        "eval", 0
                    );
                }
                else {

                    viewer->addText(
                        "Passed!",
                        200, 50, 32,
                        0.0, 1.0, 0.0,
                        "eval", 0
                    );
                }
            }

            // Clear previous scan before acquiring a new one
            pclCloud.points.clear();

            // MODIFIED: Request the next scan
            new_scan = true;
        }
    }

    return 0;
}
