"""Small CUDA driver interface for the FlyMind kernels. All calls on the simulation thread."""
import ctypes as C
from importlib.util import find_spec
from pathlib import Path
import numpy as np


def checked(code):
    if code:
        raise RuntimeError(f"CUDA driver error {code}")


def open_device():
    # Use the packaged NVRTC compiler without importing the full training stack.
    lib = Path(find_spec("torch").origin).parent / "lib"
    nvrtc = C.CDLL(str(lib / "nvrtc64_120_0.dll"))
    nvrtc.builtins = C.CDLL(str(lib / "nvrtc-builtins64_126.dll"))
    cuda = C.CDLL("nvcuda.dll")
    checked(cuda.cuInit(0))
    dev = C.c_int()
    checked(cuda.cuDeviceGet(C.byref(dev), 0))
    ctx = C.c_void_p()
    checked(cuda.cuDevicePrimaryCtxRetain(C.byref(ctx), dev))
    checked(cuda.cuCtxSetCurrent(ctx))
    return cuda, nvrtc


class Buffer:
    def __init__(self, driver, values):
        self.driver = driver
        self.ptr = C.c_uint64()
        a = np.ascontiguousarray(values)
        self.nbytes = a.nbytes
        self.shape = a.shape
        self.dtype = a.dtype
        checked(driver.cuMemAlloc_v2(C.byref(self.ptr), C.c_size_t(self.nbytes)))
        self.upload(a)

    def upload(self, values):
        a = np.ascontiguousarray(values)
        if a.nbytes != self.nbytes or a.dtype != self.dtype:
            raise ValueError("Invalid host buffer")
        checked(self.driver.cuMemcpyHtoD_v2(self.ptr, C.c_void_p(a.ctypes.data), C.c_size_t(a.nbytes)))

    def read(self):
        a = np.empty(self.shape, dtype=self.dtype)
        checked(self.driver.cuMemcpyDtoH_v2(C.c_void_p(a.ctypes.data), self.ptr, C.c_size_t(a.nbytes)))
        return a

    def clear(self):
        checked(self.driver.cuMemsetD8_v2(self.ptr, 0, C.c_size_t(self.nbytes)))

    def data_ptr(self):
        return self.ptr.value

    def __del__(self):
        if self.ptr.value:
            self.driver.cuMemFree_v2(self.ptr)


