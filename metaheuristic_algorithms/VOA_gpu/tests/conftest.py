import pytest
import torch

# Every (device, dtype) this machine can run. CUDA entries appear on a GPU machine, MPS on Apple.
DEVICE_DTYPES = [pytest.param("cpu", "float64", id="cpu-f64"), pytest.param("cpu", "float32", id="cpu-f32")]
if torch.cuda.is_available():
    DEVICE_DTYPES += [pytest.param("cuda", "float64", id="cuda-f64", marks=pytest.mark.cuda),
                      pytest.param("cuda", "float32", id="cuda-f32", marks=pytest.mark.cuda)]
if torch.backends.mps.is_available():
    DEVICE_DTYPES += [pytest.param("mps", "float32", id="mps-f32", marks=pytest.mark.mps)]

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
