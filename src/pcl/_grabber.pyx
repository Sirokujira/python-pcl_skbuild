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
pointer plus a pointer to the handler — both of which Cython can supply.
`_cloud_trampoline` below is that function pointer.

**The GIL.** PCL calls back from its own thread, without the GIL. The
trampoline acquires it before touching anything Python, and a raised
exception is printed rather than allowed to unwind into C++, where it
would cross a `noexcept` boundary and terminate the process. The other
direction matters as much: `start`, `stop` and the deletion of a grabber
wait for the frame in flight, so they run with the GIL released.

python-pcl's method names (`RegisterCallback` / `Start` / `Stop`) are kept
as aliases; its own grabber callback never actually delivered the cloud,
so there is no behaviour to stay compatible with.
"""

import atexit
import os
import traceback
import weakref

cimport cython

from libcpp.memory cimport shared_ptr
from libcpp.string cimport string
from libcpp.vector cimport vector

from pcl.pxd.point_types cimport PointXYZ
from pcl.pxd.point_cloud cimport PointCloud as cPointCloud
from pcl.pxd.io.pcd_grabber cimport PCDGrabber as cPCDGrabber
from pcl.pxd.io.hdl_grabber cimport HDLGrabber as cHDLGrabber
from pcl.pxd.compat.grabber_callback cimport (
    PCAP_REPLAY, CloudCallbackFn, CloudStream, CloudTarget, newHdlStream,
    newPcdStream, newVlpStream)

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
                   CloudTarget* target) noexcept:
    """Hand one frame to the Python handler, swallowing anything it raises.

    An exception escaping here would propagate out of a `noexcept` C
    function called from a boost::signals2 slot: std::terminate, i.e. the
    interpreter dies with no traceback. Printing keeps the stream alive
    and still shows the user what broke.
    """
    # Read only now that the GIL is held: the handler may have been replaced
    # or dropped while this thread was waiting for it. `handler` is a
    # reference of our own, for a handler that replaces itself.
    cdef void* current = target.handler()
    if current is NULL:
        return
    cdef object handler = <object> current
    try:
        handler(wrap_cloud(cloud))
    except BaseException:
        traceback.print_exc()


cdef void _cloud_trampoline(shared_ptr[cPointCloud[PointXYZ]] cloud,
                            CloudTarget* target) noexcept nogil:
    """The C function pointer PCL ends up calling, on the grabber thread."""
    with gil:
        _deliver(cloud, target)


# Grabbers that were started and may still be running.
_started = weakref.WeakSet()


def _stop_all():
    """Stop every stream before the interpreter goes away: a grabber thread
    that asks for the GIL during finalization never gets it, and whoever
    waits for that thread then waits for ever."""
    for grabber in list(_started):
        grabber.unregister_callback()
        grabber.stop()


atexit.register(_stop_all)


# no_gc_clear: the collector would drop `handler` before __dealloc__ has
# stopped the thread that calls it. A handler that refers to its grabber is
# still collected; the cycle is broken on the handler's side.
@cython.no_gc_clear
cdef class _CloudGrabber:
    """What the grabbers share: the handler, and starting and stopping."""

    cdef CloudStream* me
    # Holds the Python callable alive for as long as PCL may call it; the
    # shim only has a borrowed void*.
    cdef object handler
    cdef object __weakref__

    def __cinit__(self, *args, **kwargs):
        self.me = NULL
        self.handler = None

    cdef CloudStream* stream(self) except NULL:
        if self.me is NULL:
            raise RuntimeError(
                "%s.__init__() was not called" % type(self).__name__)
        return self.me

    cdef void release(self) noexcept:
        cdef CloudStream* me = self.me
        self.me = NULL
        if me is not NULL:
            # Before anything else: no frame may reach the handler now.
            me.setHandler(NULL)
            with nogil:
                CloudStream.destroy(me)

    def __dealloc__(self):
        self.release()

    def register_callback(self, handler):
        """Call *handler* with a :class:`PointCloud` for every frame.

        Replaces any previous registration, also while streaming. Returns
        self, so it chains. The handler runs on PCL's thread and may call
        any method of its grabber, :meth:`stop` included.
        """
        if not callable(handler):
            raise TypeError("handler must be callable")
        # In this order: the old handler must not go while it is the one
        # the stream would call.
        self.stream().setHandler(<void*> handler)
        self.handler = handler
        return self

    def unregister_callback(self):
        """Stop delivering frames to the registered handler."""
        self.stream().setHandler(NULL)
        self.handler = None

    @property
    def has_callback(self):
        return self.handler is not None

    def start(self):
        """Begin streaming; callbacks arrive on PCL's own thread."""
        cdef CloudStream* me = self.stream()
        _started.add(self)
        with nogil:
            me.start()

    def stop(self):
        """Stop streaming. No frame arrives once this has returned; called
        from the handler, that frame is the last one."""
        cdef CloudStream* me = self.stream()
        with nogil:
            me.stop()

    def is_running(self):
        return self.stream().isRunning()

    def get_name(self):
        return self.stream().getName().decode()

    def get_frames_per_second(self):
        return self.stream().getFramesPerSecond()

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


cdef class PCDGrabber(_CloudGrabber):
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

    cdef float fps
    # tempfile.TemporaryDirectory holding unpacked tar members; removed
    # when the grabber goes (after __dealloc__ has freed the C++ side).
    cdef object unpacked

    def __cinit__(self, path, float frames_per_second=0.0, bint repeat=False):
        cdef vector[string] files
        self.fps = frames_per_second
        self.unpacked = None

        if (isinstance(path, (str, bytes)) and not os.path.isdir(path)
                and not _is_tar(path)):
            files.push_back(_tobytes(path))
        else:
            for item in _expand(path, self._unpack_directory):
                files.push_back(_tobytes(item))
            if files.empty():
                raise ValueError("no .pcd files given")
        self.me = newPcdStream(files, frames_per_second, repeat,
                               <CloudCallbackFn> _cloud_trampoline)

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

    def start(self):
        """Begin streaming; callbacks arrive on PCL's timer thread."""
        if not self.fps > 0:
            self._reject_trigger_mode("start")
        _CloudGrabber.start(self)

    def trigger(self):
        """Publish the next cloud once (PCL's manual-trigger mode).

        Always raises: see the class docstring. Kept as a method so the
        reason is where someone reaching for it will read it, rather than
        looking like an API this package forgot to wrap.
        """
        self._reject_trigger_mode("trigger")

    def rewind(self):
        """Go back to the first file."""
        self.stream().pcd().rewind()

    def num_frames(self):
        # The first call reads every file.
        cdef cPCDGrabber[PointXYZ]* g = self.stream().pcd()
        cdef size_t n
        with nogil:
            n = g.numFrames()
        return n

    def __len__(self):
        return self.num_frames()

    # python-pcl spelling (the base's alias is the base's start)
    Start = start


# Whether this PCL's io library can replay .pcap files (it needs libpcap;
# conda-forge's PCL has none, and its grabbers then start and stay silent).
PCAP_SUPPORTED = bool(PCAP_REPLAY)


cdef _check_pcap(pcap_file):
    if pcap_file and not PCAP_REPLAY:
        raise RuntimeError(
            "this PCL's io library was built without libpcap, so its HDL / "
            "VLP grabbers deliver no frames from a .pcap file (they start "
            "and stay silent); pcl.PCAP_SUPPORTED is False")


cdef _check_capture(path):
    """PCL hands libpcap's "could not open" on as a null pointer, and the
    next call segfaults on its reading thread."""
    import struct
    with open(path, "rb") as source:       # raises for a missing file
        header = source.read(24)
    if len(header) == 24:
        if header[:4] == b"\x0a\x0d\x0d\x0a":               # pcapng
            return
        for order in "<>":
            magic, major = struct.unpack(order + "IH", header[:6])
            if (magic in (0xa1b2c3d4, 0xa1b23c4d, 0xa1b2cd34)
                    and major == 2):
                return
    raise ValueError("%r is not a packet capture (.pcap)" % (path,))


cdef _check_corrections(path):
    """PCL logs a file it cannot read and goes on without any corrections,
    and uses each laser's id as an array index unchecked."""
    from xml.etree import ElementTree
    with open(path, "rb") as source:       # raises for a missing file
        try:
            tree = ElementTree.parse(source)
        except ElementTree.ParseError as e:
            raise ValueError("%r is not an XML corrections file: %s"
                             % (path, e)) from e
    ids = [int(node.text) for node in tree.iterfind("DB/points_/item/px/id_")]
    if not ids:
        raise ValueError("%r holds no laser corrections" % (path,))
    if min(ids) < 0 or max(ids) > 63:
        raise ValueError("%r: laser ids must be 0 to 63" % (path,))


cdef class HDLGrabber(_CloudGrabber):
    """Velodyne HDL LiDAR (pcl::HDLGrabber), replaying a .pcap.

    Only the file-backed constructor is wrapped. The live-network one
    takes a ``boost::asio::ip::address``, which neither a mirror header
    nor Cython can name; without a capture the grabber listens on the
    default port, 2368, on every interface.

    `stop` followed by `start` replays the capture from its beginning.
    (PCL's own grabber delivers nothing after a restart, so the wrapper
    makes a new one.)
    """

    cdef object capture

    # Built in __init__, so VLPGrabber can construct its own kind.
    def __init__(self, corrections_file="", pcap_file=""):
        self._check(pcap_file)
        if corrections_file:
            _check_corrections(corrections_file)
        cdef string corrections = _tobytes(corrections_file)
        cdef string capture = _tobytes(pcap_file)
        self.release()
        self.me = newHdlStream(corrections, capture,
                               <CloudCallbackFn> _cloud_trampoline)
        self._keep_handler()

    cdef _check(self, pcap_file):
        _check_pcap(pcap_file)
        if pcap_file:
            _check_capture(pcap_file)
        self.capture = pcap_file

    cdef _keep_handler(self):
        """After a second __init__()."""
        if self.handler is not None:
            self.me.setHandler(<void*> self.handler)

    cdef cHDLGrabber* lidar(self) except NULL:
        return self.stream().lidar()

    def start(self):
        """Begin streaming; callbacks arrive on PCL's own thread."""
        self.stream()
        if self.capture:
            _check_capture(self.capture)     # it may be gone by now
        _CloudGrabber.start(self)

    def set_minimum_distance_threshold(self, float threshold):
        self.lidar().setMinimumDistanceThreshold(threshold)

    def get_minimum_distance_threshold(self):
        return self.lidar().getMinimumDistanceThreshold()

    def set_maximum_distance_threshold(self, float threshold):
        self.lidar().setMaximumDistanceThreshold(threshold)

    def get_maximum_distance_threshold(self):
        return self.lidar().getMaximumDistanceThreshold()

    def get_maximum_number_of_lasers(self):
        return self.lidar().getMaximumNumberOfLasers()

    # python-pcl spelling (the base's alias is the base's start)
    Start = start


cdef class VLPGrabber(HDLGrabber):
    """Velodyne VLP-16 (Puck) LiDAR (pcl::VLPGrabber), replaying a .pcap;
    the same callback, start / stop and thresholds as
    :class:`HDLGrabber`, with the VLP-16's built-in laser corrections and
    dual-return packets understood."""

    def __init__(self, pcap_file=""):
        self._check(pcap_file)
        cdef string capture = _tobytes(pcap_file)
        self.release()
        self.me = newVlpStream(capture,
                               <CloudCallbackFn> _cloud_trampoline)
        self._keep_handler()
