"""RoboDojo 兼容 re-export：通用 worker 进程基类与原语已上移至 ``auriga.robot.backends.process``。"""
# 保留标准库模块引用，兼容既有测试对 robodojo.robot_process.{subprocess,threading,time} 的 patch 路径。
import subprocess
import threading
import time

from ..process import (
    GPU_OOM,
    GPU_OOM_FAILURE,
    GPU_OOM_REPLY,
    NATIVE_GPU_OOM_SIGNATURES,
    NativeEpisodeEnded,
    NativeFailure,
    RobotProcess,
    WIRE_PREFIX,
    _gpu_oom_evidence,
    declared_native_failure,
    native_gpu_oom_signature,
    reply_matches,
)

__all__ = [
    "GPU_OOM",
    "GPU_OOM_FAILURE",
    "GPU_OOM_REPLY",
    "NATIVE_GPU_OOM_SIGNATURES",
    "NativeEpisodeEnded",
    "NativeFailure",
    "RobotProcess",
    "WIRE_PREFIX",
    "declared_native_failure",
    "native_gpu_oom_signature",
    "reply_matches",
]
