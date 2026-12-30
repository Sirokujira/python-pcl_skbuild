# distutils: language = c++
# cython: language_level=3
"""Sensor input: pcl::Grabber wrappers and the Python callback bridge.

A grabber is PCL's streaming-sensor interface — a device (or a recording
of one) that publishes point clouds as they arrive. Consumers register a
callback and PCL invokes it, on the grabber's own thread, once per frame.

Two things make this different from every other wrapper in this package,
and both are handled here rather than pushed onto callers:

**Callbacks.** `pcl::Grabber::registerCallback` takes a `std::function`,
which Cython cannot build from a Python callable. The C++ shim at
src/pcl/compat/grabber_callback.h turns that into a plain C function
pointer plus an opaque user-data pointer — both of which Cython can
supply. `_cloud_trampoline` below is that function pointer.

**The GIL.** PCL calls back from its own thread, without the GIL. The
trampoline acquires it before touching anything Python, and a raised
exception is printed rather than allowed to unwind into C++, where it
would cross a `noexcept` boundary and terminate the process.

python-pcl's method names (`RegisterCallback` / `Start` / `Stop`) are kept
as aliases; its own grabber callback never actually delivered the cloud,
so there is no behaviour to stay compatible with.
"""

import os
import traceback

from libcpp.memory cimport shared_ptr
from libcpp.string cimport string
from libcpp.vector cimport vector

from pcl.pxd.point_types cimport PointXYZ
from pcl.pxd.point_cloud cimport PointCloud as cPointCloud
from pcl.pxd.io.pcd_grabber cimport PCDGrabber as cPCDGrabber
from pcl.pxd.io.hdl_grabber cimport HDLGrabber as cHDLGrabber
from pcl.pxd.compat.grabber_callback cimport (
    PCAP_REPLAY, CloudCallback, CloudCallbackFn, newVLPGrabber)

from pcl._pointcloud cimport PointCloud, wrap_cloud


cdef string _tobytes(value):
    if isinstance(value, str):
        return <string> value.encode()
    return <string> value


def _is_tar(path):
    import tarfile
    return (isinstance(path, (str, bytes)) and os.path.isfile(path)
            and tarfile.is_tarfile(path))


def _untar(path, directory):
    """The .pcd files in a tar archive, in archive order, copied into
    *directory* under numbered names (a member's own name never becomes
    a path)."""
    import shutil
    import tarfile
    entries = []
    with tarfile.open(path) as archive:
        for member in archive:
            if not (member.isfile() and member.name.lower().endswith(".pcd")):
                continue
            target = os.path.join(directory, "%06d.pcd" % len(entries))
            with archive.extractfile(member) as source, \
                    open(target, "wb") as out:
                shutil.copyfileobj(source, out)
            entries.append(target)
    if not entries:
        raise ValueError("no .pcd files in %r" % path)
    return entries


def _expand(path, unpack_to):
    """A directory becomes its sorted .pcd files, a tar archive the .pcd
    files in it (unpacked by `unpack_to()`, which returns a directory);
    anything else passes through as the sequence it already is."""
    if isinstance(path, (str, bytes)) and os.path.isdir(path):
        entries = sorted(
            os.path.join(path, name)
            for name in os.listdir(path)
            if name.lower().endswith(".pcd")
        )
        if not entries:
            raise ValueError("no .pcd files in %r" % path)
        return entries
    if isinstance(path, (str, bytes)):
        path = [path]
    entries = []
    for item in path:
        if _is_tar(item):
            entries.extend(_untar(item, unpack_to()))
        else:
            entries.append(item)
    return entries


cdef void _deliver(shared_ptr[cPointCloud[PointXYZ]] cloud,
                   object handler) noexcept:
    """Hand one frame to the Python handler, swallowing anything it raises.

    An exception escaping here would propagate out of a `noexcept` C
    function called from a boost::signals2 slot: std::terminate, i.e. the
    interpreter dies with no traceback. Printing keeps the stream alive
    and still shows the user what broke.
    """
    try:
        handler(wrap_cloud(cloud))
    except BaseException:
        traceback.print_exc()


cdef void _cloud_trampoline(shared_ptr[cPointCloud[PointXYZ]] cloud,
                            void* user_data) noexcept nogil:
    """The C function pointer PCL ends up calling, on the grabber thread."""
    with gil:
        _deliver(cloud, <object> user_data)


cdef class PCDGrabber:
    """Replay .pcd files as a point-cloud stream (pcl::PCDGrabber).

    The grabber you can run without hardware: same interface and same
    per-frame callback as a real sensor, fed from files. *path* is a
    single .pcd file, a sequence of .pcd files, or a directory — a
    directory is expanded here, sorted, because PCL's own string
    constructor treats every path as one file and hands back a grabber
    with zero frames after printing a read error, which is a silent
    no-op to anyone who passed a folder.

    A tar archive of .pcd files (alone or in the sequence) is unpacked
    here too, into a temporary directory the grabber deletes with
    itself. PCL reads tar archives natively, but since 1.14 accepts a
    PCD header with zero points, and its probe reads the archive itself
    as one: three clouds in a tar came back as a single empty frame
    (plain C++, 1.14 and master).

    ``frames_per_second`` must be positive. PCL's other mode --
    ``frames_per_second=0``, where :meth:`trigger` publishes one cloud on
    demand -- **aborts the process** on PCL 1.14.0: its manual-trigger
    path destroys a joinable ``std::thread``, so ``std::terminate`` runs
    and there is nothing a binding can catch. That reproduces in plain
    C++ with no Python involved, so this wrapper refuses to enter it (see
    :meth:`trigger`). To step through clouds by hand, call
    :func:`pcl.load` on the files instead.
    """

    cdef cPCDGrabber[PointXYZ]* me
    cdef CloudCallback* registration
    # Holds the Python callable alive for as long as PCL may call it; the
    # shim only has a borrowed void*.
    cdef object handler
    cdef float fps
    # tempfile.TemporaryDirectory holding unpacked tar members; removed
    # when the grabber goes (after __dealloc__ has freed the C++ side).
    cdef object unpacked

    def __cinit__(self, path, float frames_per_second=0.0, bint repeat=False):
        cdef vector[string] files
        self.me = NULL
        self.registration = NULL
        self.handler = None
        self.fps = frames_per_second
        self.unpacked = None

        if (isinstance(path, (str, bytes)) and not os.path.isdir(path)
                and not _is_tar(path)):
            self.me = new cPCDGrabber[PointXYZ](
                _tobytes(path), frames_per_second, repeat)
        else:
            for item in _expand(path, self._unpack_directory):
                files.push_back(_tobytes(item))
            if files.empty():
                raise ValueError("no .pcd files given")
            self.me = new cPCDGrabber[PointXYZ](
                files, frames_per_second, repeat)
        self.registration = new CloudCallback()

    def _unpack_directory(self):
        import tempfile
        if self.unpacked is None:
            self.unpacked = tempfile.TemporaryDirectory(prefix="pcl-pcd-")
        return self.unpacked.name

    cdef _reject_trigger_mode(self, str method):
        raise RuntimeError(
            "PCDGrabber.%s() needs frames_per_second > 0: PCL's "
            "manual-trigger path calls std::terminate (verified against "
            "PCL 1.14.0 in plain C++, so it is not a binding bug and "
            "cannot be caught). Construct with a positive rate, or use "
            "pcl.load() to step through the files yourself." % method
        )

    def __dealloc__(self):
        # Disconnect before anything else: a frame arriving after `handler`
        # is gone would dereference a dangling pointer.
        if self.registration is not NULL:
            self.registration.disconnect()
            del self.registration
            self.registration = NULL
        if self.me is not NULL:
            self.me.stop()
            del self.me
            self.me = NULL

    def register_callback(self, handler):
        """Call *handler* with a :class:`PointCloud` for every frame.

        Replaces any previous registration. Returns self, so it chains.
        """
        if not callable(handler):
            raise TypeError("handler must be callable")
        self.handler = handler
        self.registration.connect(
            self.me, <CloudCallbackFn> _cloud_trampoline,
            <void*> self.handler)
        return self

    def unregister_callback(self):
        """Stop delivering frames to the registered handler."""
        self.registration.disconnect()
        self.handler = None

    @property
    def has_callback(self):
        return self.registration.connected()

    def start(self):
        """Begin streaming; callbacks arrive on PCL's timer thread."""
        cdef cPCDGrabber[PointXYZ]* g = self.me
        if not self.fps > 0:
            self._reject_trigger_mode("start")
        with nogil:
            g.start()

    def stop(self):
        cdef cPCDGrabber[PointXYZ]* g = self.me
        with nogil:
            g.stop()

    def trigger(self):
        """Publish the next cloud once (PCL's manual-trigger mode).

        Always raises: see the class docstring. Kept as a method so the
        reason is where someone reaching for it will read it, rather than
        looking like an API this package forgot to wrap.
        """
        self._reject_trigger_mode("trigger")

    def rewind(self):
        """Go back to the first file."""
        self.me.rewind()

    def is_running(self):
        return self.me.isRunning()

    def get_name(self):
        return self.me.getName().decode()

    def get_frames_per_second(self):
        return self.me.getFramesPerSecond()

    def num_frames(self):
        return self.me.numFrames()

    def __len__(self):
        return self.me.numFrames()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False

    # python-pcl spelling
    RegisterCallback = register_callback
    Start = start
    Stop = stop


# Whether this PCL's io library can replay .pcap files (it needs libpcap;
# conda-forge's PCL has none, and its grabbers then start and stay silent).
PCAP_SUPPORTED = bool(PCAP_REPLAY)


cdef _check_pcap(pcap_file):
    if pcap_file and not PCAP_REPLAY:
        raise RuntimeError(
            "this PCL's io library was built without libpcap, so its HDL / "
            "VLP grabbers deliver no frames from a .pcap file (they start "
            "and stay silent); pcl.PCAP_SUPPORTED is False")


cdef class HDLGrabber:
    """Velodyne HDL LiDAR (pcl::HDLGrabber), replaying a .pcap.

    Only the file-backed constructor is wrapped. The live-network one
    takes a ``boost::asio::ip::address``, which neither a mirror header
    nor Cython can name — that needs a shim of its own, the same way the
    callback does.
    """

    cdef cHDLGrabber* me
    cdef CloudCallback* registration
    cdef object handler

    def __cinit__(self, *args, **kwargs):
        # Built in __init__, so VLPGrabber can construct its own kind.
        self.me = NULL
        self.registration = new CloudCallback()
        self.handler = None

    def __init__(self, corrections_file="", pcap_file=""):
        _check_pcap(pcap_file)
        self.me = new cHDLGrabber(
            _tobytes(corrections_file), _tobytes(pcap_file))

    def __dealloc__(self):
        if self.registration is not NULL:
            self.registration.disconnect()
            del self.registration
            self.registration = NULL
        if self.me is not NULL:
            self.me.stop()
            del self.me
            self.me = NULL

    def register_callback(self, handler):
        """Call *handler* with a :class:`PointCloud` for every sweep."""
        if not callable(handler):
            raise TypeError("handler must be callable")
        self.handler = handler
        self.registration.connect(
            self.me, <CloudCallbackFn> _cloud_trampoline,
            <void*> self.handler)
        return self

    def unregister_callback(self):
        self.registration.disconnect()
        self.handler = None

    @property
    def has_callback(self):
        return self.registration.connected()

    def start(self):
        cdef cHDLGrabber* g = self.me
        with nogil:
            g.start()

    def stop(self):
        cdef cHDLGrabber* g = self.me
        with nogil:
            g.stop()

    def is_running(self):
        return self.me.isRunning()

    def get_name(self):
        return self.me.getName().decode()

    def get_frames_per_second(self):
        return self.me.getFramesPerSecond()

    def set_minimum_distance_threshold(self, float threshold):
        self.me.setMinimumDistanceThreshold(threshold)

    def get_minimum_distance_threshold(self):
        return self.me.getMinimumDistanceThreshold()

    def set_maximum_distance_threshold(self, float threshold):
        self.me.setMaximumDistanceThreshold(threshold)

    def get_maximum_distance_threshold(self):
        return self.me.getMaximumDistanceThreshold()

    def get_maximum_number_of_lasers(self):
        return self.me.getMaximumNumberOfLasers()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False

    # python-pcl spelling
    RegisterCallback = register_callback
    Start = start
    Stop = stop


cdef class VLPGrabber(HDLGrabber):
    """Velodyne VLP-16 (Puck) LiDAR (pcl::VLPGrabber), replaying a .pcap;
    the same callback, start / stop and thresholds as
    :class:`HDLGrabber`, with the VLP-16's built-in laser corrections and
    dual-return packets understood."""

    def __init__(self, pcap_file=""):
        _check_pcap(pcap_file)
        self.me = newVLPGrabber(_tobytes(pcap_file))

