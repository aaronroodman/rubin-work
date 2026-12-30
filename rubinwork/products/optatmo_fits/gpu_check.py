"""Check that the job's GPU can be initialized, without JAX or any fit code.

Calls the CUDA driver library directly (``cuInit``, ``cuDeviceGet``,
``cuCtxCreate``), so a failure here is the GPU or its driver and not the Python
environment. Exit status 0 if a context was created on device 0, 1 if the driver refused, 2 if the
driver library could not be loaded (no verdict).

    python -m rubinwork.products.optatmo_fits.gpu_check
"""
import ctypes
import sys


def main():
    try:
        cuda = ctypes.CDLL('libcuda.so.1')
    except OSError as err:
        print(f'gpu_check: cannot load libcuda.so.1: {err}')
        return 2
    dev, ctx = ctypes.c_int(), ctypes.c_void_p()
    for name, call in (('cuInit', lambda: cuda.cuInit(0)),
                       ('cuDeviceGet', lambda: cuda.cuDeviceGet(ctypes.byref(dev), 0)),
                       ('cuCtxCreate', lambda: cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev))):
        code = call()
        if code != 0:
            print(f'gpu_check: {name} failed with CUDA error code {code}')
            return 1
    cuda.cuCtxDestroy_v2(ctx)
    print('gpu_check: CUDA context created on device 0')
    return 0


if __name__ == '__main__':
    sys.exit(main())
