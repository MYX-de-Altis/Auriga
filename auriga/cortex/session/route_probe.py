"""模型路由 Responses 探测：单次流式 POST /responses 健康检查（不抛出异常）。

从 ``apps/robocoliseum_hosted/route_health.py`` 下沉到 ``cortex/session``，
供 ``ModelRequestProxy.RouteFailover`` 与托管模式 ``RouteHealth`` 共同复用，
消除 ``cortex -> apps`` 逆向依赖。
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

PROBE_PROMPT = "Route health check. Reply with the single word OK."
# 模型开始输出内容（探测至此立即关闭连接）与响应结束的 SSE 事件前缀/类型
_PRODUCING = ("response.output_item.", "response.output_text.", "response.reasoning", "response.content_part.",
              "response.reasoning_summary")
_FINISHED = ("response.completed", "response.incomplete", "response.done")
_FAILED = ("response.failed", "error")
# 明确表示该路由无法服务当前模型的 4xx 状态码（429 属于限流，判为 inconclusive）
_ROUTE_FAILURE_STATUS = (401, 403, 404, 408)
# 与模型代理（model_proxy.py）一致：直连上游，不走环境变量代理
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# 部分中继会以 HTTP 403 拒绝 urllib 默认 User-Agent，导致健康路由被误判为不可用
PROBE_USER_AGENT = "auriga-route-probe/1"


def responses_probe(base_url, api_key, model, effort, timeout_s=90.):
    """向指定路由发送一次流式 Responses 探测请求，返回结果字典（永不抛出异常）。"""
    started = time.monotonic()
    body = {"model": model, "instructions": "Answer briefly.", "stream": True, "store": False,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": PROBE_PROMPT}]}]}
    if effort and effort != "none":
        body["reasoning"] = {"effort": effort}
    request = urllib.request.Request(base_url.rstrip("/") + "/responses", data=json.dumps(body).encode(),
                                     method="POST", headers={"Authorization": "Bearer " + api_key,
                                                             "Content-Type": "application/json",
                                                             "Accept": "text/event-stream",
                                                             "User-Agent": PROBE_USER_AGENT})
    result = {"ok": False, "http_status": None, "error": None, "event": None}
    try:
        with _OPENER.open(request, timeout=timeout_s) as response:
            result["http_status"] = response.status
            while True:
                if time.monotonic() - started > timeout_s:
                    result["error"] = "probe_timeout"
                    break
                line = response.readline()
                if not line:
                    result["error"] = "stream_ended_without_output"
                    break
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    result["error"] = "stream_ended_without_output"
                    break
                try:
                    kind = json.loads(data).get("type")
                except (ValueError, AttributeError):
                    continue
                if not isinstance(kind, str):
                    continue
                if kind in _FAILED:
                    result.update(event=kind, error="response_failed")
                    break
                if kind.startswith(_PRODUCING) or kind in _FINISHED:
                    result.update(ok=True, event=kind)
                    break
    except urllib.error.HTTPError as error:
        result["http_status"] = error.code
        result["error"] = "http_status"
        if error.code in (400, 422):
            result["ok"] = None  # 服务端拒绝了探测请求格式：不足以判定路由故障
        elif error.code < 500 and error.code not in _ROUTE_FAILURE_STATUS:
            result["ok"] = None
    except TimeoutError:
        result["error"] = "probe_timeout"
    except (OSError, ValueError) as error:  # URLError、连接重置、非法 URL
        result["error"] = type(getattr(error, "reason", None) or error).__name__
    result["seconds"] = round(time.monotonic() - started, 3)
    return result
