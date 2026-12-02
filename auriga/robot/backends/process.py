"""通用仿真器 JSONL worker 进程基类、取消通道与原生基础设施故障原语。

本模块不包含动作编译器、任务配置或任何仿真器特定导入，供 RoboDojo、RoboCasa、
RoboColiseum 与 runtime 监督层共同复用。
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import select
import subprocess
import threading
import time
from typing import Callable, Optional
import uuid

# 与 worker_protocol.WIRE_PREFIX 保持一致的 JSONL 帧前缀，避免反向依赖具体后端包
WIRE_PREFIX = "AURIGA_JSON "

GPU_OOM_FAILURE = "robot_gpu_out_of_memory: native GPU allocation failed; robot status unknown; do not replay action"
NATIVE_GPU_OOM_SIGNATURES = ("ERROR_OUT_OF_DEVICE_MEMORY", "Out of GPU memory allocating resource",
                             "CUDA error: out of memory", "CUDA out of memory", "CUDA_ERROR_OUT_OF_MEMORY",
                             "torch.OutOfMemoryError:", "torch.cuda.OutOfMemoryError:")
# Worker 回复以异常类型开头；仅异常类型可作证据，绝不引用原始错误文本。
GPU_OOM_REPLY = re.compile(r"^(?:backend_error: )?(?:torch\.)?(?:cuda\.)?OutOfMemoryError: ")


def native_gpu_oom_signature(text):
    for signature in NATIVE_GPU_OOM_SIGNATURES:
        if signature in text:
            return signature
    if "PxgCudaDeviceMemoryAllocator failed to allocate memory" in text and "Result = 2" in text:
        return "PxgCudaDeviceMemoryAllocator allocation failed; Result = 2"
    return None


def reply_matches(message, pattern):
    """匹配异常形态的 worker 错误或回执原因；绝不把引用文本当作证据。"""
    reply = message.get("result")
    reason = reply.get("reason") if isinstance(reply, dict) else None
    return any(isinstance(text, str) and pattern.match(text) for text in (message.get("error"), reason))


def _gpu_oom_evidence(text):
    # 队列重试证据：摘要字段中的固定故障文本，或原生分配失败特征串。
    return "robot_gpu_out_of_memory:" if "robot_gpu_out_of_memory:" in text else native_gpu_oom_signature(text)


@dataclass(frozen=True)
class NativeFailure:
    """后端声明的可重试原生基础设施故障：局次按未计分结束，评估队列可启动新局次。

    ``failure`` 是发布到 ``RobotProcess.failure`` 与 ``summary.infrastructure_error`` 的固定文本，
    必须以 ``prefix`` 开头且不引用仿真器日志或资产路径。``log_signature(line)`` 识别原生日志行中的证据，
    ``reply`` 匹配异常形态的 worker 回复或回执原因；``evidence(text)`` 在摘要或日志中识别该故障。
    """

    prefix: str
    failure: str
    log_signature: Callable[[str], Optional[str]]
    reply: re.Pattern
    evidence_signature: Optional[Callable[[str], Optional[str]]] = None

    @property
    def reason(self):
        """Turn 监督器的停止原因（去掉末尾冒号的前缀）。"""
        return self.prefix[:-1] if self.prefix.endswith(":") else self.prefix

    def reply_matches(self, message):
        return reply_matches(message, self.reply)

    def evidence(self, text):
        if self.evidence_signature is not None:
            return self.evidence_signature(text)
        return self.prefix if text.startswith(self.prefix) else self.log_signature(text)


GPU_OOM = NativeFailure("robot_gpu_out_of_memory:", GPU_OOM_FAILURE, native_gpu_oom_signature, GPU_OOM_REPLY,
                        _gpu_oom_evidence)


class NativeEpisodeEnded(RuntimeError):
    """Worker 因局次已达原生终止态而拒绝请求时，由后端携私密记录的终止态抛出。

    Harness 会将该终止态视同随回执到达的终止态处理；异常消息保留 worker 原始拒绝文本。
    """

    def __init__(self, episode_terminal, message):
        super().__init__(message)
        self.episode_terminal = dict(episode_terminal)


def declared_native_failure(failure, declared=(GPU_OOM,)):
    """返回与固定故障文本 ``failure`` 匹配的可重试声明，未匹配返回 None。"""
    if not isinstance(failure, str):
        return None
    if not isinstance(declared, (tuple, list)):
        declared = (GPU_OOM,)
    return next((item for item in declared if isinstance(item, NativeFailure) and failure.startswith(item.prefix)),
                None)


class RobotProcess:
    # 在 worker 日志尾部与回复中识别的可重试原生基础设施故障；各后端可扩展该元组。
    native_failures = (GPU_OOM,)
    # 是否向 actor 发布 /harness 源码快照（factory.actor_harness_source 读取）。
    actor_harness_source = True

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir).resolve()
        self.process = None
        self.pending = {}
        self.lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.operation_lock = threading.Lock()
        self.failure = None
        self.capabilities = None
        self.reader = None
        self.log_start = 0
        self._process_generation = 0
        self.last_activity_at = time.monotonic()

    def start_process(self, command, *, cwd, environment):
        if self.process is not None:
            return self.capabilities
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log = (self.run_dir / "robot-worker.log").open("a", buffering=1)
        self.log_start = self.log.tell()
        self.startup_forced_termination = None
        try:
            self.process = subprocess.Popen(command, cwd=cwd, env=environment,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        except Exception:
            self.log.close()
            raise
        self._process_generation += 1
        self.close_report = None
        # 在 Popen 仍持有活子进程时记录启动 ticks，避免清理阶段被复用的 PID 误导。
        try:
            fields = Path(f"/proc/{self.process.pid}/stat").read_text().rsplit(")", 1)[1].split()
            self.process_start_ticks = int(fields[19])
        except (OSError, ValueError, IndexError):
            self.process_start_ticks = None
        self.reader = threading.Thread(target=self._read,
            args=(self.process, self.log, self._process_generation), daemon=True)
        self.reader.start()
        self.capabilities = self._request("ready", timeout=600)
        return self.capabilities

    def _read(self, process=None, log=None, generation=None):
        process = self.process if process is None else process
        log = self.log if log is None else log
        generation = self._process_generation if generation is None else generation
        def owns_generation():
            return self.process is process and self._process_generation == generation
        progress_seen = {}
        for line in process.stdout:
            if not owns_generation():
                return
            if not line.startswith(WIRE_PREFIX):
                log.write(line)
                continue
            try:
                message = json.loads(line[len(WIRE_PREFIX):])
            except ValueError:
                log.write(line)
                continue
            with self.lock:
                entry = self.pending.get(message.get("id"))
            if entry is None:
                continue
            if "progress" in message:
                progress = message["progress"]
                if isinstance(progress, dict):
                    # 仅记录 worker 执行里程碑，不计普通日志或心跳流量。
                    milestone = {key: progress[key] for key in (
                        "phase", "waypoint_index", "executed_steps", "sim_step", "arm_context")
                        if key in progress}
                    if milestone and milestone != progress_seen.get(message.get("id")):
                        progress_seen[message.get("id")] = milestone
                        self.last_activity_at = time.monotonic()
                if entry[2]:
                    try:
                        entry[2](message["progress"])
                    except Exception as error:
                        log.write(f"progress callback failed: {error}\n")
            else:
                self.last_activity_at = time.monotonic()
                progress_seen.pop(message.get("id"), None)
                entry[1].update(message)
                entry[0].set()
        if owns_generation():
            self._check_native_failure()
            self._fail(self.disconnect_failure(process.poll()))

    def disconnect_failure(self, exit_code):
        """Worker 输出流意外结束时的故障文本；子类（如 RoboCasa 合规档）可覆写。"""
        return f"robot worker disconnected (exit={exit_code}); inspect {self.run_dir / 'robot-worker.log'}"

    def _fail(self, reason):
        with self.lock:
            self.failure = self.failure or reason
            for event, result, _ in self.pending.values():
                if not event.is_set():
                    result.setdefault("error", self.failure)
                    event.set()

    def _check_native_failure(self):
        # 保持原生 stderr 落盘：Kit 子进程可能在 worker 退出后仍继承文件描述符。
        try:
            with (self.run_dir / "robot-worker.log").open("rb") as stream:
                end = stream.seek(0, os.SEEK_END)
                stream.seek(max(self.log_start, end - 1024 * 1024))
                lines = stream.read(1024 * 1024).decode("utf-8", errors="replace").splitlines()
        except OSError:
            return  # 无法读取日志时保留原 IPC 错误/超时
        for line in lines:
            for failure in self.native_failures:
                if failure.log_signature(line):
                    # 绝不向外发布仿真器日志原文或资产路径。
                    self._fail(failure.failure)
                    return

    def _send(self, message, deadline):
        data = memoryview((json.dumps(message, allow_nan=False) + "\n").encode())
        acquired = False
        try:
            acquired = self.write_lock.acquire(timeout=max(0, deadline - time.monotonic()))
            if not acquired:
                raise TimeoutError("robot status unknown: worker request write deadline; do not replay action")
            descriptor = self.process.stdin.fileno()
            os.set_blocking(descriptor, False)
            while data:
                try:
                    data = data[os.write(descriptor, data):]
                except BlockingIOError:
                    pass
                if data:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not select.select([], [descriptor], [], remaining)[1]:
                        raise TimeoutError("robot status unknown: worker request write deadline; do not replay action")
        except (TimeoutError, OSError) as error:
            # 半截 JSON 帧后不能再安全发送新请求或取消指令。
            self._fail(str(error))
            raise
        finally:
            if acquired:
                self.write_lock.release()

    def _request(self, operation, payload=None, timeout=180, progress=None, cancel=None):
        deadline = time.monotonic() + timeout
        request_id = str(uuid.uuid4())
        done, result = threading.Event(), {}
        with self.lock:
            if self.failure:
                raise RuntimeError(self.failure)
            self.pending[request_id] = (done, result, progress)
        try:
            self._send({"id": request_id, "op": operation, "payload": payload}, deadline)
            cancellation_sent = False
            next_log_check = time.monotonic() + 1
            while not done.wait(min(0.1, max(0, deadline - time.monotonic()))):
                if time.monotonic() >= next_log_check:
                    self._check_native_failure()
                    next_log_check = time.monotonic() + 1
                if cancel is not None and cancel.is_set() and not cancellation_sent:
                    self._send({"id": str(uuid.uuid4()), "op": "cancel", "target": request_id}, deadline)
                    cancellation_sent = True
                if time.monotonic() >= deadline:
                    if not cancellation_sent:
                        try:
                            self._send({"id": str(uuid.uuid4()), "op": "cancel", "target": request_id}, deadline)
                        except (TimeoutError, OSError):
                            pass
                    raise TimeoutError("robot status unknown: worker response deadline; do not replay action")
            self._check_native_failure()
            for failure in self.native_failures:
                if failure.reply_matches(result):
                    self._fail(failure.failure)
                    break
            if "error" in result or self.native_failure() is not None:
                raise RuntimeError(self.failure or result["error"])
            return result["result"]
        finally:
            with self.lock:
                self.pending.pop(request_id, None)

    def native_failure(self):
        """返回记录在 ``failure`` 中的可重试原生故障，否则返回 None。"""
        return declared_native_failure(self.failure, self.native_failures)

    def close(self):
        if self.process is None:
            return {"native_close_acknowledged": False, "forced_termination": None,
                    "process_exit_confirmed": True, "reader_exit_confirmed": True, "not_started": True, "errors": []}
        previous = getattr(self, "close_report", None)
        if (previous and previous.get("pid") == self.process.pid and previous["process_exit_confirmed"]
                and previous.get("reader_exit_confirmed") is True):
            return previous
        report = self.close_report = {"pid": self.process.pid,
            "start_ticks": getattr(self, "process_start_ticks", None), "native_close_acknowledged": False,
            "environment_close_completed": False, "application_close_started": False,
            "application_close_completed": False, "application_fast_shutdown": None,
            "forced_termination": getattr(self, "startup_forced_termination", None),
            "process_exit_confirmed": False, "reader_exit_confirmed": False, "errors": []}

        def close_progress(value):
            if value.get("phase") == "environment_closed":
                report["environment_close_completed"] = True
            elif value.get("phase") == "environment_close_failed":
                # Worker 仍会确认并退出；原生关闭异常详情保留在其日志中。
                report["environment_close_error"] = str(value.get("error_type") or "unknown")[:120]
            elif value.get("phase") == "application_close_started":
                report["application_close_started"] = True
                report["application_fast_shutdown"] = value.get("fast_shutdown")
            elif value.get("phase") == "application_closed":
                report["application_close_completed"] = True

        try:
            if self.process.poll() is None:
                if self.failure:
                    raise RuntimeError(self.failure)
                result = self._request("close", timeout=180, progress=close_progress)
                report["native_close_acknowledged"] = result.get("closed") is True
                if not report["native_close_acknowledged"]:
                    raise RuntimeError("native_close_acknowledgement_missing")
                report.update(environment_close_completed="environment_close_error" not in report,
                              application_close_started=True, application_close_completed=True)
            self.process.wait(timeout=30)
        except (RuntimeError, TimeoutError, subprocess.TimeoutExpired, OSError) as error:
            report["errors"].append(f"{type(error).__name__}: {error}")
            # 断链后无法确认机器人状态；终止仅作用于当前 worker。
            try:
                # 正常退出时 EOF 可能先于 waitpid 可见，给予短暂宽限避免误判为强杀。
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    if self.process.poll() is None:
                        self.process.terminate()
                        report["forced_termination"] = "SIGTERM"
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        if self.process.poll() is None:
                            self.process.kill()
                            report["forced_termination"] = "SIGKILL"
                        self.process.wait(timeout=10)
                    except (subprocess.TimeoutExpired, OSError) as error:
                        report["errors"].append(f"{type(error).__name__}: {error}")
                except OSError as error:
                    report["errors"].append(f"{type(error).__name__}: {error}")
            except OSError as error:
                report["errors"].append(f"{type(error).__name__}: {error}")
        finally:
            report["process_exit_confirmed"] = self.process.poll() is not None
            report["returncode"] = self.process.returncode
            report["exit_mode"] = ("unconfirmed" if not report["process_exit_confirmed"] else
                "after_forced_signal" if report["forced_termination"] else
                "after_native_close_ack" if report["native_close_acknowledged"] else "self_exit_without_close_ack")
            # 写端未确认退出时关闭管道可能阻塞，仅在进程退出确认后关闭。
            if report["process_exit_confirmed"]:
                if self.reader is not None:
                    self.reader.join(timeout=5)
                report["reader_exit_confirmed"] = self.reader is None or not self.reader.is_alive()
                if report["reader_exit_confirmed"]:
                    for stream in (self.process.stdin, self.process.stdout):
                        try: stream.close()
                        except OSError as error: report["errors"].append(f"{type(error).__name__}: {error}")
                    try: self.log.close()
                    except OSError as error: report["errors"].append(f"{type(error).__name__}: {error}")
                else:
                    report["errors"].append("robot_reader_stop_unconfirmed")
        return report
