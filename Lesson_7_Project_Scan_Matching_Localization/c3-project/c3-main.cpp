    auto client = cc::Client("localhost", 2000);
    client.SetTimeout(2s);
    auto world = client.GetWorld();
    auto blueprint_library = world.GetBlueprintLibrary();
    auto vehicles = blueprint_library->Filter("vehicle");
    auto map = world.GetMap();
    std::cout << "CARLA map: " << map->GetName() << std::endl;
    auto transform = map->GetRecommendedSpawnPoints()[1];
    auto ego_actor = world.SpawnActor((*vehicles)[12], transform);
    auto vehicle = boost::static_pointer_cast<cc::Vehicle>(ego_actor);

    auto lidar_bp = *(blueprint_library->Find("sensor.lidar.ray_cast"));
    lidar_bp.SetAttribute("upper_fov", "15");
    lidar_bp.SetAttribute("lower_fov", "-25");
    lidar_bp.SetAttribute("channels", "32");
    lidar_bp.SetAttribute("range", "30");
    lidar_bp.SetAttribute("rotation_frequency", "60");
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
            world.Tick(1s);
            std::this_thread::sleep_for(10ms);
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
    return 0;
}
