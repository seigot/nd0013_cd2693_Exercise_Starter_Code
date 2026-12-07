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
#include <pcl/visualization/point_cloud_color_handlers.h>
#include <Eigen/Geometry>
#include <Eigen/StdVector>
#include "helper.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cc = carla::client;
namespace cg = carla::geom;
namespace csd = carla::sensor::data;
using namespace std::chrono_literals;

namespace {

using Matrix = Eigen::Matrix4f;
using Tree = pcl::KdTreeFLANN<PointT>;
constexpr int kHz = 20;
constexpr float kLeaf = 0.25f;
constexpr float kCorrespondence = 1.5f;

Matrix yawTransform(float yaw, float z = 0.f) {
    Matrix t = Matrix::Identity();
    t.block<3,3>(0,0) =
        Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ()).toRotationMatrix();
    t(2,3) = z;
    return t;
}

float rotationAngle(const Matrix& t) {
    return Eigen::AngleAxisf(t.block<3,3>(0,0)).angle();
}

// STEP 1: Downsample. Remove ground from matching, not from rendering.
// The supplied straight-road map is approximately level.
PointCloudT::Ptr voxelFilter(const PointCloudT::ConstPtr& cloud) {
    PointCloudT::Ptr out(new PointCloudT);
    pcl::VoxelGrid<PointT> voxel;
    voxel.setInputCloud(cloud);
    voxel.setLeafSize(kLeaf, kLeaf, kLeaf);
    voxel.filter(*out);
    return out;
}

float groundHeight(const PointCloudT::ConstPtr& cloud) {
    // Dominant height below the sensor: the road surface.
    std::array<int, 50> bins{};
    for (const auto& p : cloud->points) {
        if (!std::isfinite(p.z)) continue;
        const int i = int(std::floor((p.z + 4.f) / .1f));
        if (i >= 0 && i < 40) ++bins[i];
    }
    int best = 1;
    for (int i = 2; i < 39; ++i)
        if (bins[i-1]+bins[i]+bins[i+1] >
            bins[best-1]+bins[best]+bins[best+1]) best = i;
    if (bins[best-1]+bins[best]+bins[best+1] < 20) return -1.8f;
    return -4.f + .1f * (best + .5f);
}

PointCloudT::Ptr features(const PointCloudT::ConstPtr& cloud, float ground) {
    PointCloudT::Ptr out(new PointCloudT);
    for (const auto& p : cloud->points)
        if (std::isfinite(p.x) && std::isfinite(p.y) &&
            std::isfinite(p.z) && p.z > ground + .35f)
            out->push_back(p);
    return voxelFilter(out);
}

struct Quality {
    float overlap = 0.f;
    float rmse = std::numeric_limits<float>::infinity();
    float cost = std::numeric_limits<float>::infinity();
};

// An unmatched point counts against the score. ICP fitness alone can
// appear good even when only a small part of the scan matches the map.
Quality score(Tree& tree, const PointCloudT::ConstPtr& scan,
              const Matrix& t, float radius, unsigned limit = 1200) {
    Quality q;
    if (scan->empty() || !t.allFinite()) return q;
    const size_t stride = std::max<size_t>(1, (scan->size()+limit-1)/limit);
    std::vector<int> index(1);
    std::vector<float> distance(1);
    double sum = 0, clipped = 0;
    unsigned count = 0, matched = 0;
    const float r2 = radius * radius;
    for (size_t i = 0; i < scan->size(); i += stride) {
        const auto& p = scan->points[i];
        const Eigen::Vector4f v = t * Eigen::Vector4f(p.x,p.y,p.z,1);
        float d2 = r2;
        if (tree.nearestKSearch(PointT(v.x(),v.y(),v.z()),1,index,distance) &&
            distance[0] < r2) {
            d2 = distance[0];
            sum += d2;
            ++matched;
        }
        clipped += d2;
        ++count;
    }
    q.overlap = float(matched) / count;
    q.cost = float(clipped / count);
    if (matched) q.rmse = std::sqrt(sum / matched);
    return q;
}

// STEP 2: PCL's standard 3-D ICP. Source is the current LiDAR scan;
// target is always the fixed PCD map. align() returns the ENTIRE
// source-to-map transform, including the initial guess.
class Localizer {
public:
    Localizer(const PointCloudT::Ptr& map, float initialYaw)
        : mapGround_(groundHeight(map)), worldRotation_(yawTransform(initialYaw)) {
        mapFeatures_ = features(map,mapGround_);
        if (mapFeatures_->size() < 100)
            throw std::runtime_error("Not enough map features");
        tree_.setInputCloud(mapFeatures_);
        icp_.setInputTarget(mapFeatures_);
        icp_.setTransformationEpsilon(1e-6);
        icp_.setEuclideanFitnessEpsilon(1e-5);
        sensorOffset_(0,3) = -.5f;
        sensorOffset_(2,3) = 1.8f;
    }

    bool initialize(const PointCloudT::Ptr& raw) {
        pcl::io::savePCDFileBinary("initial_scan.pcd",*raw);
        scanGround_ = groundHeight(raw);
        const auto scan = features(raw,scanGround_);
        if (scan->size() < 100) {
            std::ofstream report("initialization_report.txt");
            report << "accepted=0\nreason=too few LiDAR features\n";
            return false;
        }

        // Find the fixed PCD-to-start-frame transform once. The map may
        // have a different yaw, sensor height or origin from CARLA.
        const float z = mapGround_ - scanGround_;
        Matrix best = yawTransform(0,z);
        Quality bestQ;
        struct Candidate {
            EIGEN_MAKE_ALIGNED_OPERATOR_NEW
            Matrix pose;
            float cost;
        };
        std::vector<Candidate,Eigen::aligned_allocator<Candidate>> candidates;
        for (int a=-180; a<180; a+=15)
            for (int x=-8; x<=8; x+=2)
                for (int y=-8; y<=8; y+=2) {
                    Matrix seed = yawTransform(float(a*pi/180),z);
                    seed(0,3)=x; seed(1,3)=y;
                    candidates.push_back({seed,score(tree_,scan,seed,2.6f,350).cost});
                }
        std::sort(candidates.begin(),candidates.end(),
                  [](const Candidate& a,const Candidate& b){return a.cost<b.cost;});

        std::vector<Candidate,Eigen::aligned_allocator<Candidate>> seeds;
        seeds.push_back({yawTransform(0,z),0.f});
        for (const auto& c : candidates) {
            bool distinct = true;
            for (const auto& s : seeds) {
                const Matrix delta = s.pose.inverse()*c.pose;
                if (delta.block<3,1>(0,3).norm()<2.1f &&
                    rotationAngle(delta)<.25f) distinct=false;
            }
            if (distinct) seeds.push_back(c);
            if (seeds.size() >= 6) break;
        }

        bool found = false;
        for (const auto& s : seeds) {
            Matrix t;
            if (!match(scan,s.pose,2.5f,50,t)) continue;
            const Quality q = score(tree_,scan,t,1.3f);
            if (q.overlap >= .30f && q.rmse <= .70f && q.cost < bestQ.cost) {
                best=t; bestQ=q; found=true;
            }
        }
        std::ofstream report("initialization_report.txt");
        report << "accepted=" << found << "\noverlap=" << bestQ.overlap
               << "\nrmse_m=" << bestQ.rmse
               << "\nmap_from_initial_sensor:\n" << best << '\n';
        std::cout << "Initial map match: overlap " << 100*bestQ.overlap
                  << "%, RMSE " << bestQ.rmse << " m" << std::endl;
        if (!found) return false;

        initial_ = current_ = best;
        firstScan_ = scan;
        firstTree_.setInputCloud(firstScan_);
        quality = bestQ;
        status = "Initialized";
        return true;
    }

    void update(const PointCloudT::Ptr& raw) {
        const auto scan = features(raw,scanGround_);
        if (scan->size()<60) { reject("Too few LiDAR features"); return; }

        // Don't let repeated registration of an unchanged scene move
        // the estimate away from its known starting position.
        if (atStart_) {
            const Quality stationary = score(firstTree_,scan,Matrix::Identity(),.12f);
            if (stationary.overlap>.85f && stationary.rmse<.075f) {
                status="Stationary (LiDAR)";
                return;
            }
            atStart_=false;
        }

        // Constant-velocity initial guess, derived from the last two
        // successful LiDAR registrations, never CARLA ground truth.
        const Matrix guess = current_ * motion_;
        Matrix next;
        if (!match(scan,guess,kCorrespondence,35,next)) {
            reject("ICP did not converge"); return;
        }
        quality = score(tree_,scan,next,kCorrespondence);
        const Matrix step = current_.inverse()*next;
        if (quality.overlap<.25f || quality.rmse>.85f ||
            step.block<3,1>(0,3).norm()>2.5f || rotationAngle(step)>.25f) {
            reject("ICP rejected"); return;
        }

        motion_ = step;
        current_ = next; // Do NOT multiply next by current_ again.
        status = "Scan-to-map ICP";
    }

    void reject(const std::string& reason) {
        motion_.setIdentity();
        status = reason;
    }

    // Display frame: world axes, origin at the initial vehicle position.
    // T_AB maps coordinates from B to A. C = T_vehicle_sensor.
    // T_display_map = R0 * C * inverse(T_map_sensor_initial).
    Matrix mapTransform() const {
        return worldRotation_ * sensorOffset_ * initial_.inverse();
    }
    Matrix scanTransform() const { return mapTransform()*current_; }
    Matrix vehicleTransform() const {
        return scanTransform()*sensorOffset_.inverse()*worldRotation_.inverse();
    }

    Quality quality;
    std::string status = "Initializing";

private:
    bool match(const PointCloudT::Ptr& scan, const Matrix& guess,
               float radius, int iterations, Matrix& result) {
        icp_.setInputSource(scan);
        icp_.setMaxCorrespondenceDistance(radius);
        icp_.setMaximumIterations(iterations);
        PointCloudT aligned;
        icp_.align(aligned,guess);
        result=icp_.getFinalTransformation();
        return icp_.hasConverged() && result.allFinite();
    }

    float mapGround_, scanGround_ = -1.8f;
    Matrix worldRotation_;
    Matrix sensorOffset_=Matrix::Identity();
    Matrix initial_=Matrix::Identity(), current_=Matrix::Identity();
    Matrix motion_=Matrix::Identity();
    PointCloudT::Ptr mapFeatures_, firstScan_;
    Tree tree_, firstTree_;
    pcl::IterativeClosestPoint<PointT,PointT> icp_;
    bool atStart_=true;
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
    bool initOnly = false;
    for (int i=1; i<argc; ++i) {
        const std::string option = argv[i];
        if (option == "--init-only") initOnly = true;
        else if (option != "--hz=20") {
            std::cerr << "Usage: ./cloud_loc [--init-only] [--hz=20]\n";
            return 1;
        }
    }

    PointCloudT::Ptr mapCloud(new PointCloudT);
    if (pcl::io::loadPCDFile("map.pcd",*mapCloud)<0 || mapCloud->empty())
        throw std::runtime_error("Cannot load map.pcd. Run in c3-project.");
    std::cout << "Loaded " << mapCloud->size() << " map points\n";

    auto client = cc::Client("localhost",2000);
    client.SetTimeout(10s);
    auto world = client.GetWorld();
    const auto originalSettings = world.GetSettings();
    ScopeExit restoreSettings([&]{world.ApplySettings(originalSettings);});
    auto settings = originalSettings;
    settings.synchronous_mode = true;
    settings.fixed_delta_seconds = 1.0/kHz;
    world.ApplySettings(settings);

    auto blueprints = world.GetBlueprintLibrary();
    auto vehicles = blueprints->Filter("vehicle");
    auto map = world.GetMap();
    std::cout << "CARLA map: " << map->GetName() << std::endl;
    // The supplied PCD corresponds to this spawn point.
    auto ego = world.SpawnActor((*vehicles)[12],
                               map->GetRecommendedSpawnPoints()[1]);
    ScopeExit removeVehicle([&]{ego->Destroy();});
    auto vehicle = boost::static_pointer_cast<cc::Vehicle>(ego);

    control.brake=1.f;
    control.throttle=0.f;
    vehicle->ApplyControl(control);
    for(int i=0;i<10;++i) world.Tick(10s);

    auto bp = *(blueprints->Find("sensor.lidar.ray_cast"));
    bp.SetAttribute("upper_fov","15");
    bp.SetAttribute("lower_fov","-25");
    bp.SetAttribute("channels","32");
    bp.SetAttribute("range","30");
    // One turn per synchronous simulation tick.
    bp.SetAttribute("rotation_frequency",std::to_string(kHz));
    bp.SetAttribute("points_per_second","500000");
    auto lidarActor=world.SpawnActor(
        bp,cg::Transform(cg::Location(-.5f,0.f,1.8f)),ego.get());
    auto lidar=boost::static_pointer_cast<cc::Sensor>(lidarActor);
    const auto buffer=std::make_shared<ScanBuffer>();
    ScopeExit removeLidar([&]{
        try { lidar->Stop(); } catch (...) {}
        lidarActor->Destroy();
    });
    lidar->Listen([buffer](auto data){
        buffer->push(*boost::static_pointer_cast<csd::LidarMeasurement>(data));
    });

    // Only initialization and evaluation may read vehicle ground truth.
    const Pose reference=asPose(vehicle->GetTransform());
    Localizer localizer(mapCloud,float(reference.rotation.yaw));

    pcl::visualization::PCLVisualizer::Ptr viewer(
        new pcl::visualization::PCLVisualizer("3D Viewer"));
    viewer->setBackgroundColor(0,0,0);
    viewer->registerKeyboardCallback(keyboardEventOccurred,(void*)&viewer);

    bool initialized=false;
    double maxError=0;
    Pose pose;
    std::ofstream log("localization_debug.csv");
    log << "frame,distance_m,pose_error_m,max_error_m,estimate_x,estimate_y,"
           "overlap,rmse_m,processing_ms,status\n";

    while(!viewer->wasStopped()) {
        viewer->spinOnce(1);
        if (initialized && !initOnly) {
            for (const auto& command : commands) {
                accuate(command,control);
                vehicle->ApplyControl(control);
            }
        }
        commands.clear();

        // The next simulation tick cannot happen during ICP. The scan
        // and evaluation therefore belong to exactly the same frame.
        const auto frame=world.Tick(10s);
        const auto scan=buffer->waitFor(frame,1500ms);
        const auto start=std::chrono::steady_clock::now();

        if(scan) {
            if(!initialized) {
                std::cout << "Aligning initial scan to map..." << std::endl;
                if(!localizer.initialize(scan))
                    throw std::runtime_error(
                        "Initial match failed. See initial_scan.pcd and initialization_report.txt.");
                initialized=true;
                PointCloudT::Ptr displayMap(new PointCloudT);
                pcl::transformPointCloud(*mapCloud,*displayMap,localizer.mapTransform());
                renderPointCloud(viewer,displayMap,"map",Color(0,0,1),2);
                std::cout << "Initialized. "
                          << (initOnly?"Inspection only.":"Click viewer, tap Up three times.")
                          << std::endl;
            } else {
                localizer.update(scan);
            }
            pose=getPose(localizer.vehicleTransform().cast<double>());

            // STEP 3: Render the scan using its estimated transform.
            const auto filtered=voxelFilter(scan);
            PointCloudT::Ptr aligned(new PointCloudT);
            pcl::transformPointCloud(*filtered,*aligned,localizer.scanTransform());
            pcl::visualization::PointCloudColorHandlerCustom<PointT>
                scanColor(aligned,255,0,0);
            if (!viewer->updatePointCloud<PointT>(aligned,scanColor,"scan"))
                renderPointCloud(viewer,aligned,"scan",Color(1,0,0),2);
        } else {
            localizer.reject("LiDAR frame missing");
            std::cerr << "Missing LiDAR frame " << frame << '\n';
        }

        if(refresh_view) {
            viewer->setCameraPosition(pose.position.x,pose.position.y,60,
                                      pose.position.x+1,pose.position.y+1,0,
                                      0,0,1);
            refresh_view=false;
        }

        // Evaluation ONLY. None of these values is fed into ICP.
        Pose truth=asPose(vehicle->GetTransform())-reference;
        const double error=std::hypot(truth.position.x-pose.position.x,
                                      truth.position.y-pose.position.y);
        const double distance=std::hypot(truth.position.x,truth.position.y);
        maxError=std::max(maxError,error);
        const double ms=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();

        viewer->removeAllShapes();
        if(initialized) {
            Pose truthDisplay=truth,estimateDisplay=pose;
            truthDisplay.rotation.yaw+=reference.rotation.yaw;
            estimateDisplay.rotation.yaw+=reference.rotation.yaw;
            drawCar(truthDisplay,0,Color(1,0,0),.7,viewer);
            drawCar(estimateDisplay,1,Color(0,1,0),.35,viewer);
            const double theta=truthDisplay.rotation.yaw;
            const double steer=theta+control.steer*pi/4;
            renderRay(viewer,
                      Point(truth.position.x+2*cos(theta),truth.position.y+2*sin(theta),0),
                      Point(truth.position.x+4*cos(steer),truth.position.y+4*sin(steer),0),
                      "steer",Color(0,1,0));
        }
        viewer->addText(localizer.status,15,135,17,1,1,0,"status",0);
        viewer->addText("Distance: "+std::to_string(distance)+" m",
                        15,105,20,1,1,1,"dist",0);
        viewer->addText("Pose error: "+std::to_string(error)+" m",
                        15,75,20,1,1,1,"error",0);
        viewer->addText("Max Error: "+std::to_string(maxError)+" m",
                        15,45,20,1,1,1,"max",0);
        if (maxError>1.2)
            viewer->addText("Try Again",15,15,20,1,0,0,"eval",0);
        else if(initialized && distance>=170.)
            viewer->addText("Passed!",15,15,20,0,1,0,"eval",0);

        if(initialized) {
            log << frame << ',' << distance << ',' << error << ',' << maxError
                << ',' << pose.position.x << ',' << pose.position.y << ','
                << localizer.quality.overlap << ',' << localizer.quality.rmse
                << ',' << ms << ',' << localizer.status << '\n';
            if(frame%kHz==0) {
                log.flush();
                std::cout << localizer.status << " | overlap "
                          << 100*localizer.quality.overlap << "% | RMSE "
                          << localizer.quality.rmse << " m | "
                          << ms << " ms" << std::endl;
            }
        }
    }
    return 0;
} catch(const std::exception& e) {
    std::cerr << "cloud_loc: " << e.what() << std::endl;
    return 1;
}
