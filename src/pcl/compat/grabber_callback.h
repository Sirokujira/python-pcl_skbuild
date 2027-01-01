// Bridge between PCL's grabber callbacks and a plain C function pointer.
//
// This is the C++ shim rung of the version policy (see
// .claude/rules/pipeline.md): it exposes ONE version-independent name to
// the pxd layer and keeps everything Cython cannot express on this side of
// the boundary.
//
// Two things need hiding:
//
//  * `pcl::Grabber::registerCallback` takes a `std::function<T>` (it took
//    `boost::function` before PCL 1.11). Cython cannot build a
//    std::function from a Python callable, so the shim builds one from a
//    C function pointer plus an opaque pointer to the handler -- both of
//    which Cython CAN provide, the first as a `cdef ... noexcept nogil`
//    function and the second as the Python callable itself.
//  * A grabber has a thread of its own, which takes the GIL to deliver a
//    frame. CloudStream owns the grabber and keeps that thread and the
//    caller's from waiting for each other.
//
// OWNERSHIP: PCL hands the slot a `ConstPtr` to a cloud it allocated for
// that frame and drops its own reference once the signal returns, so the
// const_pointer_cast below hands the caller what becomes the sole owner.
// The cast is safe for that reason, and because CloudStream registers
// the only callback a grabber has.
//
// THREADING: PCL invokes callbacks on the grabber's own thread. The
// function pointer therefore runs without the GIL held, and the Cython
// side is responsible for acquiring it (see src/pcl/_grabber.pyx).
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <pcl/io/grabber.h>
#include <pcl/io/hdl_grabber.h>
#include <pcl/io/pcd_grabber.h>
#include <pcl/io/vlp_grabber.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace pclcompat {

using Cloud = pcl::PointCloud<pcl::PointXYZ>;
using CloudPtr = std::shared_ptr<Cloud>;

/// Where a stream's frames go: an opaque pointer to the Python handler.
///
/// The pointer is BORROWED, and a frame may already be waiting for the GIL
/// when the handler is replaced. So the callback is not given the handler
/// but this object, which the slot keeps alive, and reads the handler from
/// it once it holds the GIL -- which whoever changes it holds too.
class CloudTarget {
public:
    void* handler() const { return handler_.load(); }
    void set(void* handler) { handler_.store(handler); }

private:
    std::atomic<void*> handler_{nullptr};
};

/// Signature of the C callback Cython supplies.
typedef void (*CloudCallbackFn)(CloudPtr cloud, CloudTarget* target);

/// A PCL grabber together with the thread rules PCL leaves to the caller.
///
/// PCL holds a lock of its own (PCDGrabber) or joins its own thread
/// (HDLGrabber) in stop(), start() and the destructor, so
///
/// - none of them may run while the caller holds the GIL: a frame in
///   flight waits for the GIL, and PCL waits for the frame;
/// - none of them may run inside a callback: PCL would wait for itself.
///   Stopping after the frame one wanted is the obvious thing to write in
///   a handler, so stop() works there: the handler gets no more frames and
///   a helper thread stops PCL once the callback has returned.
///
/// stop() is not reentrant in HDLGrabber (two callers join and delete the
/// same thread), so `control_` admits one caller at a time.
class CloudStream {
public:
    using GrabberPtr = std::shared_ptr<pcl::Grabber>;

    CloudStream(std::function<GrabberPtr()> make, bool restartable,
                CloudCallbackFn fn)
        : make_(std::move(make)), restartable_(restartable), fn_(fn),
          state_(std::make_shared<State>()) {
        build();
    }

    ~CloudStream() {
        try {
            stop();
        } catch (const std::exception&) {
            // Nobody left to tell, and a destructor must not throw.
        }
    }

    CloudStream(const CloudStream&) = delete;
    CloudStream& operator=(const CloudStream&) = delete;

    /// The caller holds the GIL (see CloudTarget).
    void setHandler(void* handler) { state_->target.set(handler); }

    void start() {
        if (inCallback()) {
            if (state_->stopped) {
                throw std::runtime_error(
                    "start() after stop() inside the same callback: the "
                    "grabber only stops once the handler returns");
            }
            return;     // delivering, so running
        }
        std::lock_guard<std::mutex> one(control_);
        settle();
        if (spent_) {
            build();
        }
        state_->stopped = false;
        release();
        grabber_->start();
        if (!restartable_ && !grabber_->isRunning()) {
            // HDLGrabber prints why and returns, leaving one of its two
            // threads behind for a second start() to overwrite.
            state_->stopped = true;
            stopGrabber();
            throw std::runtime_error(
                "the grabber did not start: it could not listen on its "
                "UDP port");
        }
    }

    void stop() {
        if (inCallback()) {
            state_->stopped = true;
            std::lock_guard<std::mutex> lock(helper_mutex_);
            if (!busy_ && !helper_.joinable()) {
                GrabberPtr grabber = current();
                helper_ = std::thread([grabber] { grabber->stop(); });
            }
            return;
        }
        std::lock_guard<std::mutex> one(control_);
        state_->stopped = true;
        settle();
        stopGrabber();
        release();
    }

    bool isRunning() const {
        return !state_->stopped && current()->isRunning();
    }

    std::string getName() const { return current()->getName(); }
    float getFramesPerSecond() const {
        return current()->getFramesPerSecond();
    }

    /// The grabber as what it was made as; null if it is the other kind.
    pcl::PCDGrabber<pcl::PointXYZ>* pcd() const {
        return dynamic_cast<pcl::PCDGrabber<pcl::PointXYZ>*>(current().get());
    }
    pcl::HDLGrabber* lidar() const {
        return dynamic_cast<pcl::HDLGrabber*>(current().get());
    }

    /// Delete `stream`, from any thread: a handler may drop the last
    /// reference to its own grabber, whose thread cannot join itself.
    static void destroy(CloudStream* stream) {
        if (stream->inCallback()) {
            std::thread([stream] { delete stream; }).detach();
        } else {
            delete stream;
        }
    }

private:
    /// What the slot needs, shared with it so that it outlives the stream.
    struct State {
        CloudTarget target;
        std::atomic<bool> stopped{true};
    };

    /// The stream whose callback this thread is running, if any.
    static const State*& delivering() {
        static thread_local const State* current = nullptr;
        return current;
    }

    bool inCallback() const { return delivering() == state_.get(); }

    void build() {
        GrabberPtr fresh = make_();
        if (auto* to = dynamic_cast<pcl::HDLGrabber*>(fresh.get())) {
            if (pcl::HDLGrabber* from = lidar()) {
                float nearest = from->getMinimumDistanceThreshold();
                float farthest = from->getMaximumDistanceThreshold();
                to->setMinimumDistanceThreshold(nearest);
                to->setMaximumDistanceThreshold(farthest);
            }
        }
        std::shared_ptr<State> state = state_;
        CloudCallbackFn fn = fn_;
        std::function<void(const Cloud::ConstPtr&)> slot =
            [state, fn](const Cloud::ConstPtr& cloud) {
                std::shared_ptr<State> alive = state;
                if (alive->stopped || !alive->target.handler()) {
                    return;
                }
                delivering() = alive.get();
                fn(std::const_pointer_cast<Cloud>(cloud), &alive->target);
                delivering() = nullptr;
            };
        fresh->registerCallback(slot);
        std::lock_guard<std::mutex> lock(grabber_mutex_);
        // Another thread may be using what pcd() or lidar() returned.
        retired_ = grabber_;
        grabber_ = fresh;
        spent_ = false;
    }

    GrabberPtr current() const {
        std::lock_guard<std::mutex> lock(grabber_mutex_);
        return grabber_;
    }

    void stopGrabber() {
        grabber_->stop();
        spent_ = !restartable_;
    }

    /// Wait for a stop() a callback asked for, and keep the next callback
    /// from asking for another one until release().
    void settle() {
        std::thread helper;
        {
            std::lock_guard<std::mutex> lock(helper_mutex_);
            busy_ = true;
            helper.swap(helper_);
        }
        if (helper.joinable()) {
            helper.join();
            spent_ = !restartable_;
        }
    }

    void release() {
        std::lock_guard<std::mutex> lock(helper_mutex_);
        busy_ = false;
    }

    std::function<GrabberPtr()> make_;
    /// HDLGrabber's packet queue never accepts a packet again once it was
    /// stopped (1.11 through 1.15), so a second start() runs and delivers
    /// nothing; such a grabber is built anew instead.
    bool restartable_;
    CloudCallbackFn fn_;
    std::shared_ptr<State> state_;
    GrabberPtr grabber_;
    GrabberPtr retired_;
    mutable std::mutex grabber_mutex_;   // the two pointers above

    std::mutex control_;        // start(), stop() and what they change
    bool spent_ = false;        // stopped, and cannot be started again
    std::mutex helper_mutex_;   // busy_ and helper_
    bool busy_ = false;
    std::thread helper_;
};

inline CloudStream* newPcdStream(const std::vector<std::string>& files,
                                 float frames_per_second, bool repeat,
                                 CloudCallbackFn fn) {
    return new CloudStream(
        [=] {
            return std::make_shared<pcl::PCDGrabber<pcl::PointXYZ>>(
                files, frames_per_second, repeat);
        },
        true, fn);
}

inline CloudStream* newHdlStream(const std::string& corrections,
                                 const std::string& pcap,
                                 CloudCallbackFn fn) {
    return new CloudStream(
        [=] { return std::make_shared<pcl::HDLGrabber>(corrections, pcap); },
        false, fn);
}

/// VLP-16 packets differ from HDL ones only in how toPointClouds reads
/// them; everything the wrapper calls is on the HDLGrabber base.
inline CloudStream* newVlpStream(const std::string& pcap,
                                 CloudCallbackFn fn) {
    return new CloudStream(
        [=] { return std::make_shared<pcl::VLPGrabber>(pcap); }, false, fn);
}

/// Whether pcl_io can replay .pcap files. It reads them only when built
/// with libpcap, and otherwise starts, delivers nothing and reports no
/// error (conda-forge's PCL has no libpcap). CMakeLists.txt reads the
/// io library's optional dependencies from PCLConfig.cmake and defines
/// PCLCOMPAT_NO_PCAP when libpcap is not among them.
#ifdef PCLCOMPAT_NO_PCAP
const bool PCAP_REPLAY = false;
#else
const bool PCAP_REPLAY = true;
#endif

}  // namespace pclcompat
