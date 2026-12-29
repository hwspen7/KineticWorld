"""render quality-10 CPU ownership regressions (no GPU or torch installation required)."""

from concurrent.futures import ThreadPoolExecutor
import weakref

import unittest

from reality_view.rendering.gaussian.raster_scratch import clear_raster_scratch
from reality_view.rendering.gaussian.raster_scratch import get_raster_scratch
from reality_view.rendering.gaussian.raster_scratch import raster_scratch_scope


class Buffer:
    pass


def _allocate():
    return (Buffer(), Buffer())


def test_p11_scratch_same_key_reuse_and_release():
    refs = []
    for i in range(48):  # exceeds the 32-stream CUDA pool rollover in the failed soak
        with raster_scratch_scope():
            pair = get_raster_scratch((0, i, 921600), _allocate)
            assert get_raster_scratch((0, i, 921600), _allocate) is pair
            refs.extend(weakref.ref(x) for x in pair)
            del pair
        assert all(ref() is None for ref in refs)


def test_p11_scratch_key_switch_and_nested_exception():
    with raster_scratch_scope():
        old = weakref.ref(get_raster_scratch((0, 1, 10), _allocate)[0])
        current = get_raster_scratch((0, 2, 10), _allocate)
        assert old() is None
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "fault"):
            with raster_scratch_scope():
                inner = weakref.ref(get_raster_scratch((0, 2, 10), _allocate)[0])
                raise RuntimeError("fault")
        assert inner() is None
        assert get_raster_scratch((0, 2, 10), _allocate) is current
        clear_raster_scratch()
        assert get_raster_scratch((0, 2, 10), _allocate) is not current


def test_p11_scratch_thread_isolation_and_unscoped_calls():
    def worker():
        with raster_scratch_scope():
            pair = get_raster_scratch((0, 1, 10), _allocate)
            assert pair is get_raster_scratch((0, 1, 10), _allocate)
            return weakref.ref(pair[0])

    with raster_scratch_scope():
        main_pair = get_raster_scratch((0, 1, 10), _allocate)
        with ThreadPoolExecutor(max_workers=1) as pool:
            refs = [pool.submit(worker).result() for _ in range(4)]
        assert all(ref() is None for ref in refs)
        assert get_raster_scratch((0, 1, 10), _allocate) is main_pair

    first = get_raster_scratch((0, 1, 10), _allocate)
    assert first is not get_raster_scratch((0, 1, 10), _allocate)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(name + ": PASS")
