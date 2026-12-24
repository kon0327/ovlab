"""Runtime evidence shared by policy workers and indexed PyTorch training."""
import os
from typing import Any


def _loaded_cublaslt_version(cuda_version):
    """Report the active cuBLASLt build without loading another copy or creating a handle."""
    if not cuda_version or not hasattr(os, "RTLD_NOLOAD"):
        return None
    import ctypes

    # The CUDA runtime version and Python package metadata cannot identify a
    # library supplied by the container loader or a site-specific override.
    major = cuda_version.split(".", 1)[0]
    try:
        library = ctypes.CDLL(f"libcublasLt.so.{major}", mode=os.RTLD_NOLOAD)
        version = library.cublasLtGetVersion
    except (OSError, AttributeError):
        return None
    version.argtypes = []
    version.restype = ctypes.c_size_t
    return version()


def torch_numerics() -> dict[str, Any]:
    """Record the active kernel settings for policy inference and trainer recovery."""
    import torch

    settings = {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    if torch.cuda.is_available():
        cuda = torch.backends.cuda
        settings.update(
            cublaslt_version=_loaded_cublaslt_version(torch.version.cuda),
            cudnn_version=torch.backends.cudnn.version(),
            matmul_allow_bf16_reduced_precision_reduction=cuda.matmul.allow_bf16_reduced_precision_reduction,
            cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            matmul_allow_tf32=cuda.matmul.allow_tf32,
            flash_sdp=cuda.flash_sdp_enabled(),
            math_sdp=cuda.math_sdp_enabled(),
            efficient_sdp=cuda.mem_efficient_sdp_enabled(),
            cudnn_sdp=getattr(cuda, "cudnn_sdp_enabled", lambda: False)(),
        )
    return settings
