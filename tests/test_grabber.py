"""Runtime tests for the sensor (grabber) wrappers and the callback bridge.

Skipped when the package is not built (requires PCL at build time):
pip install . && pytest tests/

PCDGrabber replays .pcd files through the same Grabber interface and the
same per-frame callback a real sensor uses, so it exercises the whole
bridge -- including the fact that PCL calls back from its own thread --
without hardware attached.
"""

import gc
import os
import subprocess
import sys
import threading
import weakref

import numpy as np
import pytest

pcl = pytest.importorskip(
    "pcl", reason="pcl package not built (requires PCL; pip install .)"
)

# Generous: CI machines are slow and PCL's timer thread sets the pace.
TIMEOUT = 10.0
FPS = 30.0


@pytest.fixture
def pcd_files(tmp_path):
    """Three one-value clouds, so a frame's contents identify its file."""
    paths = []
    for i in range(3):
        cloud = pcl.PointCloud(np.full((10, 3), float(i), dtype=np.float32))
        path = str(tmp_path / ("frame%d.pcd" % i))
        pcl.save(cloud, path)
        paths.append(path)
    return paths


class Collector:
    """Records frames and signals once the first one lands."""

    def __init__(self):
        self.frames = []
        self.threads = set()
        self.first = threading.Event()
        self._lock = threading.Lock()

    def __call__(self, cloud):
        with self._lock:
            self.frames.append(cloud)
            self.threads.add(threading.current_thread().name)
        self.first.set()

    def wait(self, timeout=TIMEOUT):
        assert self.first.wait(timeout), "no frame arrived within %ss" % timeout


# --- construction ----------------------------------------------------

def test_grabber_reports_frame_count(pcd_files):
    grabber = pcl.PCDGrabber(pcd_files, FPS)
    assert grabber.num_frames() == 3
    assert len(grabber) == 3


def test_grabber_name_and_rate(pcd_files):
    grabber = pcl.PCDGrabber(pcd_files, FPS)
    assert "PCDGrabber" in grabber.get_name()
    assert grabber.get_frames_per_second() == pytest.approx(FPS)


def test_grabber_accepts_a_single_path(pcd_files):
    grabber = pcl.PCDGrabber(pcd_files[0], FPS)
    assert grabber.num_frames() == 1


def test_grabber_accepts_a_directory(pcd_files):
    grabber = pcl.PCDGrabber(os.path.dirname(pcd_files[0]), FPS)
    assert grabber.num_frames() == 3


def _tar(paths, target):
    import tarfile
    with tarfile.open(target, "w", format=tarfile.USTAR_FORMAT) as archive:
        for path in paths:
            archive.add(path, arcname=os.path.basename(path))
    return target


def test_grabber_replays_a_tar_archive(pcd_files, tmp_path):
    """PCL 1.14's own tar support reads the archive as one empty cloud."""
    archive = _tar(pcd_files, str(tmp_path / "frames.tar"))
    grabber = pcl.PCDGrabber(archive, FPS)
    assert grabber.num_frames() == 3
    collector = Collector()
    grabber.register_callback(collector)
    with grabber:
        collector.wait()
        threading.Event().wait(6.0 / FPS)
    values = [float(c.to_array()[0][0]) for c in collector.frames]
    assert values and set(values) <= {0.0, 1.0, 2.0}
    assert all(c.size == 10 for c in collector.frames)
    # tar archives inside a sequence, too
    mixed = pcl.PCDGrabber([pcd_files[0], archive], FPS)
    assert mixed.num_frames() == 4
    with pytest.raises(ValueError, match="no .pcd"):
        pcl.PCDGrabber(_tar([__file__], str(tmp_path / "none.tar")), FPS)


def test_grabber_rejects_an_empty_file_list():
    with pytest.raises(ValueError):
        pcl.PCDGrabber([], FPS)


def test_grabber_rejects_a_directory_with_no_clouds(tmp_path):
    """Better than PCL's own answer to a bad folder, which is a read error
    on stderr and a grabber with zero frames."""
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no .pcd files"):
        pcl.PCDGrabber(str(empty), FPS)


# --- callbacks -------------------------------------------------------

def test_callback_receives_point_clouds(pcd_files):
    grabber = pcl.PCDGrabber(pcd_files, FPS, True)
    collector = Collector()
    grabber.register_callback(collector)
    with grabber:
        collector.wait()
    assert collector.frames
    first = collector.frames[0]
    assert isinstance(first, pcl.PointCloud)
    assert first.size == 10


def test_callback_runs_on_pcls_own_thread(pcd_files):
    """The whole reason the bridge acquires the GIL."""
    grabber = pcl.PCDGrabber(pcd_files, FPS, True)
    collector = Collector()
    grabber.register_callback(collector)
    with grabber:
        collector.wait()
    assert collector.threads
    assert threading.current_thread().name not in collector.threads


def test_callback_delivers_each_file(pcd_files):
    """Frames carry their own file's value, so nothing is duplicated or
    dropped in the handover."""
    grabber = pcl.PCDGrabber(pcd_files, FPS, True)
    collector = Collector()
    grabber.register_callback(collector)
    with grabber:
        collector.wait()
        # Long enough for a full cycle of three frames at FPS.
        threading.Event().wait(6.0 / FPS)
    values = {float(c.to_array()[0][0]) for c in collector.frames}
    assert values <= {0.0, 1.0, 2.0}
    assert values, "no frames captured"


def test_registration_state(pcd_files):
    grabber = pcl.PCDGrabber(pcd_files, FPS)
    assert grabber.has_callback is False
    grabber.register_callback(lambda cloud: None)
    assert grabber.has_callback is True
    grabber.unregister_callback()
    assert grabber.has_callback is False


def test_register_callback_returns_self_for_chaining(pcd_files):
    grabber = pcl.PCDGrabber(pcd_files, FPS)
    assert grabber.register_callback(lambda cloud: None) is grabber


def test_register_callback_rejects_non_callables(pcd_files):
    grabber = pcl.PCDGrabber(pcd_files, FPS)
    with pytest.raises(TypeError):
        grabber.register_callback("not callable")


def test_handler_exception_does_not_kill_the_process(pcd_files, capfd):
    """An exception escaping into a noexcept C callback would terminate
    the interpreter; it must be printed and swallowed instead."""
    grabber = pcl.PCDGrabber(pcd_files, FPS, True)
    raised = threading.Event()

    def explode(cloud):
        raised.set()
        raise ValueError("boom")

    grabber.register_callback(explode)
    with grabber:
        assert raised.wait(TIMEOUT)
        threading.Event().wait(3.0 / FPS)

    # Still alive, and the failure was reported rather than hidden.
    assert "ValueError" in capfd.readouterr().err


def test_unregistered_callback_stops_receiving(pcd_files):
    grabber = pcl.PCDGrabber(pcd_files, FPS, True)
    collector = Collector()
    grabber.register_callback(collector)
    grabber.start()
    try:
        collector.wait()
        grabber.unregister_callback()
        threading.Event().wait(2.0 / FPS)
        settled = len(collector.frames)
        threading.Event().wait(4.0 / FPS)
        assert len(collector.frames) == settled
    finally:
        grabber.stop()


# --- lifecycle -------------------------------------------------------

def test_context_manager_starts_and_stops(pcd_files):
    grabber = pcl.PCDGrabber(pcd_files, FPS, True)
    collector = Collector()
    grabber.register_callback(collector)
    with grabber as entered:
        assert entered is grabber
        collector.wait()
        assert grabber.is_running()
    assert not grabber.is_running()


def test_stop_is_idempotent(pcd_files):
    grabber = pcl.PCDGrabber(pcd_files, FPS)
    grabber.stop()
    grabber.stop()
    assert not grabber.is_running()


def test_grabber_survives_being_dropped_while_running(pcd_files):
    """__dealloc__ must disconnect before freeing, or a frame in flight
    calls into a dead handler."""
    grabber = pcl.PCDGrabber(pcd_files, FPS, True)
    collector = Collector()
    grabber.register_callback(collector)
    grabber.start()
    collector.wait()
    del grabber  # no crash, no hang


# Each of these ended the process or never returned, so they run in one of
# their own: a hang is then a failure here instead of a stuck test run.
_PRELUDE = """
import faulthandler, gc, sys, threading, time
import pcl
faulthandler.enable()
sys.setswitchinterval(1e-4)
files = sys.argv[1:]

def grabber():
    return pcl.PCDGrabber(files, 2000.0, True)

class Handler:
    # its attributes go with it, so a call after that shows
    def __init__(self):
        self.calls = []
    def __call__(self, cloud):
        self.calls.append(cloud.size)
        sum(range(300))

def busy(seconds):
    # holds the GIL, so that a frame is usually waiting for it
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass
"""


def _run(body, files, timeout=60):
    done = subprocess.run(
        [sys.executable, "-c", _PRELUDE + body + "\nprint('finished')"]
        + [str(f) for f in files],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
        universal_newlines=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().endswith("finished")
    assert "Traceback" not in done.stderr, done.stderr
    return done.stdout


def test_dropping_a_streaming_grabber_never_waits_for_itself(pcd_files):
    """PCL joins its thread in the destructor, and that thread may be
    waiting for the GIL."""
    _run("""
for k in range(60):
    g = grabber()
    g.register_callback(Handler())
    g.start()
    busy(0.002 * (k % 4 + 1))
    del g
""", pcd_files)


def test_interpreter_exits_while_streaming(pcd_files):
    _run("""
g = grabber()
g.register_callback(Handler())
g.start()
sys.kept = grabber()
sys.kept.register_callback(Handler())
sys.kept.start()
busy(0.05)
""", pcd_files)


def test_handlers_can_be_replaced_while_streaming(pcd_files):
    """A frame already waiting for the GIL must not reach the handler that
    was replaced: nothing keeps that one alive."""
    _run("""
g = grabber()
g.start()
for k in range(1500):
    g.register_callback(Handler())
    busy(0.0007)
    if k % 2:
        g.unregister_callback()
g.stop()
""", pcd_files)


def test_a_handler_can_drop_its_own_grabber(pcd_files):
    _run("""
box = [grabber()]
dropped = threading.Event()
def handler(cloud):
    box.clear()
    dropped.set()
box[0].register_callback(handler)
box[0].start()
assert dropped.wait(30)
time.sleep(0.1)
""", pcd_files)


def test_a_handler_can_stop_its_own_grabber(pcd_files):
    out = _run("""
g = grabber()
seen = []
done = threading.Event()
def handler(cloud):
    seen.append(cloud.size)
    g.stop()
    g.stop()
    assert not g.is_running()
    done.set()
g.register_callback(handler)
for k in range(3):
    done.clear()
    g.start()
    assert done.wait(30)
    time.sleep(0.02)
    assert not g.is_running()
print("frames", len(seen))
""", pcd_files)
    assert "frames 3" in out     # one per start: stop() means no more


def test_start_inside_a_handler(pcd_files):
    """Already running: nothing to do. After stop(): that is not done
    until the handler returns, so it says so."""
    _run("""
g = grabber()
result = []
done = threading.Event()
def handler(cloud):
    g.start()
    g.stop()
    try:
        g.start()
    except RuntimeError as e:
        result.append(str(e))
    done.set()
g.register_callback(handler)
g.start()
assert done.wait(30)
assert "handler returns" in result[0], result
""", pcd_files)


def test_a_handler_that_refers_to_its_grabber_is_collected(pcd_files):
    class Owner:
        pass

    owner = Owner()
    gone = weakref.ref(owner)
    owner.grabber = pcl.PCDGrabber(pcd_files, FPS, True)
    owner.grabber.register_callback(lambda cloud, owner=owner: None)
    del owner
    gc.collect()
    assert gone() is None


# --- the mode PCL cannot run --------------------------------------------

def test_trigger_mode_is_refused_rather_than_aborting(pcd_files):
    """PCL 1.14.0's manual-trigger path calls std::terminate (reproduced
    in plain C++). A binding must not pass that on to the caller."""
    grabber = pcl.PCDGrabber(pcd_files)
    for method in ("start", "trigger"):
        with pytest.raises(RuntimeError, match="frames_per_second"):
            getattr(grabber, method)()


# --- HDL / VLP LiDAR ----------------------------------------------------

def test_hdl_grabber_constructs_without_a_device():
    """No pcap and no network: construction and metadata must still work,
    which is as far as this can go without hardware."""
    grabber = pcl.HDLGrabber()
    assert "HDL" in grabber.get_name()
    assert grabber.get_maximum_number_of_lasers() > 0
    assert not grabber.is_running()


def test_hdl_grabber_distance_thresholds():
    grabber = pcl.HDLGrabber()
    grabber.set_minimum_distance_threshold(2.5)
    grabber.set_maximum_distance_threshold(80.0)
    assert grabber.get_minimum_distance_threshold() == pytest.approx(2.5)
    assert grabber.get_maximum_distance_threshold() == pytest.approx(80.0)


def test_hdl_grabber_accepts_a_callback():
    grabber = pcl.HDLGrabber()
    assert grabber.has_callback is False
    grabber.register_callback(lambda cloud: None)
    assert grabber.has_callback is True
    grabber.unregister_callback()
    assert grabber.has_callback is False


def test_hdl_grabber_says_when_init_was_skipped():
    """A subclass that forgets super().__init__() used to segfault."""
    class Forgetful(pcl.HDLGrabber):
        def __init__(self):
            pass

    grabber = Forgetful()
    for call in (grabber.start, grabber.stop, grabber.is_running,
                 grabber.get_name, grabber.get_maximum_number_of_lasers,
                 lambda: grabber.register_callback(print)):
        with pytest.raises(RuntimeError, match="__init__"):
            call()


def test_hdl_corrections_file_is_checked(tmp_path):
    """PCL logs a file it cannot read and uses no corrections at all."""
    with pytest.raises(FileNotFoundError):
        pcl.HDLGrabber(str(tmp_path / "missing.xml"))
    broken = tmp_path / "broken.xml"
    broken.write_text("not xml")
    with pytest.raises(ValueError, match="XML"):
        pcl.HDLGrabber(str(broken))
    layout = ("<boost_serialization><DB><points_><item><px><id_>%d</id_>"
              "<vertCorrection_>1</vertCorrection_></px></item></points_>"
              "</DB></boost_serialization>")
    broken.write_text(layout % 64)       # PCL writes past its array
    with pytest.raises(ValueError, match="0 to 63"):
        pcl.HDLGrabber(str(broken))
    broken.write_text(layout % 63)
    assert not pcl.HDLGrabber(str(broken)).is_running()
