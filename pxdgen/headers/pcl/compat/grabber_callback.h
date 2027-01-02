// Mirror header: self-contained stand-in for the C++ shim that lives at
// src/pcl/compat/grabber_callback.h (which is on the include path as
// "pcl/compat/grabber_callback.h" because CMake adds src/ to the includes).
//
// Unlike the other mirrors, the real header here is OURS rather than
// PCL's. The mirror still exists for the same reason: the real one pulls
// in <boost/signals2/connection.hpp> and PCL's grabber headers, and pxd
// generation has to work on a machine with neither installed.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <pcl/io/hdl_grabber.h>
#include <pcl/io/pcd_grabber.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace pclcompat {

// Holds the borrowed pointer to the Python handler; read it and change it
// with the GIL held.
class CloudTarget {
public:
    void* handler() const;
};

// The C callback Cython supplies: a `cdef ... noexcept nogil` function.
typedef void (*CloudCallbackFn)(
    std::shared_ptr<pcl::PointCloud<pcl::PointXYZ>> cloud,
    CloudTarget* target);

// A grabber plus its callback. start, stop and destroy need the GIL
// RELEASED, setHandler needs it HELD.
class CloudStream {
public:
    void setHandler(void* handler);
    void start();
    void stop();
    bool isRunning() const;
    std::string getName() const;
    float getFramesPerSecond() const;
    pcl::PCDGrabber<pcl::PointXYZ>* pcd() const;
    pcl::HDLGrabber* lidar() const;
    static void destroy(CloudStream* stream);
};

CloudStream* newPcdStream(const std::vector<std::string>& files,
                          float frames_per_second, bool repeat,
                          CloudCallbackFn fn);
CloudStream* newHdlStream(const std::string& corrections,
                          const std::string& pcap, CloudCallbackFn fn);
CloudStream* newVlpStream(const std::string& pcap, CloudCallbackFn fn);

// false where pcl_io was built without libpcap (see the shim).
const bool PCAP_REPLAY = true;

}  // namespace pclcompat
