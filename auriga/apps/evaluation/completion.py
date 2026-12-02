"""Notify the user's existing Codex thread once when a benchmark queue exits."""
import argparse
import base64
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import select
import socket
import ssl
import subprocess
import time
import uuid
from urllib.parse import urlsplit

from auriga.core import legacy_names as legacy
from auriga.cortex.session.pidfd import pidfd_open


TERMINAL = {"finished", "failed", "interrupted", "gpu_wait_timeout"}
# Readiness window (s) before the single CLI submission: the default and the upper bound of
# --transport-ready-timeout-s / the queue's --wake-transport-ready-timeout-s ('off' skips the wait).
TRANSPORT_READY_TIMEOUT_S = 120.0
TRANSPORT_PROBE_TIMEOUT_S = 5.0
TRANSPORT_PROBE_INTERVAL_S = 1.0
# The shared app-server control socket below the user's home: the endpoint of an omitted remote and of a bare
# 'unix://' (the only control socket name of the pinned Codex CLI).
CONTROL_SOCKET = Path(".codex/app-server-control/app-server-control.sock")
_WEBSOCKET_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'


def read_json(path):
    return json.loads(Path(path).read_text())


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def process_identity(pid):
    try:
        # /proc comm may contain spaces and parentheses; starttime is field 22.
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(stat[19])
    except FileNotFoundError:
        return None


def wait_queue(output, pid, start_ticks):
    """Adopt a verified queue process and block in the kernel until its exit."""
    output = Path(output).resolve()
    if type(pid) is not int or pid <= 0 or type(start_ticks) is not int or start_ticks <= 0:
        raise ValueError("Adopted process requires positive integer pid and start_ticks")
    identity = process_identity(pid)
    if identity is None:
        queue_snapshot(output, process_exited=False)
        return
    if identity != start_ticks:
        raise RuntimeError("Queue PID was reused; identity differs")
    try:
        fd = pidfd_open(pid)
    except ProcessLookupError:
        queue_snapshot(output, process_exited=False)
        return
    try:
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
        except FileNotFoundError:
            queue_snapshot(output, process_exited=False)
            return
        if not any(argv):
            queue_snapshot(output, process_exited=False)
            return
        command = argv[1:]
        while command and command[0] in {"-u", "-B", "-E", "-I", "-O", "-OO", "-P", "-s", "-S"}:
            command = command[1:]
        if not (command[:2] in [["-m", module] for module in ("auriga.apps.evaluation.queue", *legacy.QUEUE_MODULES)] or command
                and Path(command[0]).name in {"benchmark_queue.py", "auriga-queue", legacy.QUEUE_SCRIPT}):
            raise RuntimeError("Adopted process is not an Auriga benchmark queue")
        if "--output" not in argv or argv.index("--output") + 1 >= len(argv):
            raise RuntimeError("Adopted process has no queue output")
        if Path(argv[argv.index("--output") + 1]).resolve() != output:
            raise RuntimeError("Adopted process output differs from queue identity")
        if process_identity(pid) != identity:
            raise RuntimeError("Queue identity changed before wait")
        select.select([fd], [], [])
    finally:
        os.close(fd)


def queue_snapshot(output, process_exited, queue_stopped=False):
    try:
        state = read_json(output / "state.json")
        if not isinstance(state, dict):
            raise ValueError("state.json is not an object")
    except (OSError, ValueError) as error:
        if not process_exited:
            raise RuntimeError("Queue state missing or unreadable; completion unconfirmed") from error
        return {"status": "unknown", "state_error": str(error)}
    if not process_exited:
        if state.get("status") not in TERMINAL:
            raise RuntimeError("Queue has no terminal record; completion unconfirmed")
        cases = state.get("cases")
        if not isinstance(cases, list) or not cases:
            raise RuntimeError("Queue record has no cases; completion unconfirmed")
        if not queue_stopped and any(not isinstance(case, dict) or case.get("status") not in {"exited", "not_started"} for case in cases):
            raise RuntimeError("Queue contains a possibly active case; completion unconfirmed")
    return state


def prompt_for(output, state, process_exited, queue_stopped=False):
    cases = state.get("cases")
    incomplete = (state.get("status") not in TERMINAL or not isinstance(cases, list) or not cases
                  or any(not isinstance(case, dict) or case.get("status") not in {"exited", "not_started"} for case in cases))
    if process_exited and incomplete:
        return f"实验队列进程已退出，记录不完整、部分实验停止未确认，结果目录：{output}"
    if queue_stopped and (incomplete or state.get("cleanup_stop_unconfirmed")):
        return f"实验调度已结束，正常关闭未确认或发生强制回收，请检查清理记录，结果目录：{output}"
    return f"实验已结束，结果目录：{output}"


def default_control_socket():
    """The current user's shared app-server control socket: CONTROL_SOCKET below the home directory."""
    return Path.home() / CONTROL_SOCKET


def transport_ready_timeout(text):
    """argparse type of the readiness window before the single CLI submission: seconds in (0, 120], or 'off' (None:
    invoke the native queue CLI once without a readiness wait, for endpoints that do not answer a plain WebSocket
    upgrade; a failed submission is then delivery_unknown, never not_sent)."""
    if text == 'off':
        return None
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or not 0 < value <= TRANSPORT_READY_TIMEOUT_S:
        raise argparse.ArgumentTypeError("expected 'off' or seconds in (0, 120]")
    return value


def check_remote(remote):
    """The endpoint a readiness probe connects to: ``('unix', path)`` for ``unix://<path>`` (a bare ``unix://`` names
    default_control_socket()), or ``('websocket', urlsplit(remote))`` for ``ws://`` / ``wss://`` with a host, a valid
    port, no user info and no fragment. Anything else raises ``ValueError`` at once: a malformed endpoint is a
    deterministic error that waiting cannot repair."""
    if not isinstance(remote, str) or any(ord(char) < 32 for char in remote):
        raise ValueError('invalid_completion_remote')
    if remote.startswith('unix://'):
        return 'unix', Path(remote[len('unix://'):] or default_control_socket()).expanduser()
    endpoint = urlsplit(remote)
    if endpoint.scheme not in ('ws','wss') or not endpoint.hostname or endpoint.username or endpoint.password or endpoint.fragment:
        raise ValueError('completion_remote_requires_unix_or_websocket')
    if endpoint.port == 0:  # .port itself raises ValueError for a non-numeric or out-of-range port
        raise ValueError('completion_remote_invalid_port')
    return 'websocket', endpoint


def _websocket_handshake(remote, timeout_s):
    """Check only transport readiness; send no application RPC or user message."""
    kind, endpoint = check_remote(remote)
    deadline = time.monotonic() + timeout_s
    connection = None
    try:
        if kind == 'unix':
            connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            connection.settimeout(timeout_s)
            connection.connect(str(endpoint))
            host, target = 'localhost', '/'
        else:
            port = endpoint.port or (443 if endpoint.scheme=='wss' else 80)
            connection = socket.create_connection((endpoint.hostname,port),timeout=timeout_s)
            if endpoint.scheme=='wss':
                remaining=deadline-time.monotonic()
                if remaining<=0:
                    raise TimeoutError('completion_transport_handshake_timeout')
                connection.settimeout(remaining)
                connection = ssl.create_default_context().wrap_socket(connection,server_hostname=endpoint.hostname)
            host = endpoint.netloc
            target = (endpoint.path or '/') + ('?'+endpoint.query if endpoint.query else '')
        key = base64.b64encode(os.urandom(16)).decode('ascii')
        request = (f'GET {target} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\n'
                   f'Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n')
        connection.settimeout(max(.001,deadline-time.monotonic()))
        connection.sendall(request.encode('ascii'))
        data = bytearray()
        while b'\r\n\r\n' not in data:
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError('completion_transport_handshake_timeout')
            connection.settimeout(remaining)
            chunk=connection.recv(min(4096,16384-len(data)))
            if not chunk:
                raise ConnectionError('completion_transport_closed_before_upgrade')
            data.extend(chunk)
            if len(data)>=16384 and b'\r\n\r\n' not in data:
                raise ValueError('completion_transport_upgrade_headers_too_large')
        lines=bytes(data).split(b'\r\n\r\n',1)[0].decode('latin1').split('\r\n')
        status=lines[0].split(' ',2)
        if len(status)<2 or status[0]!='HTTP/1.1' or status[1]!='101':
            raise ConnectionError('completion_transport_upgrade_not_101')
        headers={}
        for line in lines[1:]:
            name,separator,value=line.partition(':')
            if not separator:
                raise ValueError('completion_transport_invalid_upgrade_header')
            name=name.strip().lower()
            if name in headers:
                raise ValueError('completion_transport_duplicate_upgrade_header')
            headers[name]=value.strip()
        expected=base64.b64encode(hashlib.sha1((key+_WEBSOCKET_GUID).encode('ascii')).digest()).decode('ascii')
        if (headers.get('upgrade','').lower()!='websocket'
                or 'upgrade' not in {part.strip().lower() for part in headers.get('connection','').split(',')}
                or headers.get('sec-websocket-accept')!=expected):
            raise ConnectionError('completion_transport_invalid_websocket_accept')
        return {'http_status':101,'websocket_accept_verified':True,'application_messages_sent':0}
    finally:
        if connection is not None:
            connection.close()


def wait_transport_ready(remote, evidence_path, *, timeout_s=TRANSPORT_READY_TIMEOUT_S):
    """Bounded read-only handshakes before the single native queue submission. A malformed ``remote`` raises
    ``ValueError`` (check_remote) before the first attempt; only connection and handshake failures are retried."""
    if type(timeout_s) not in (int,float) or not math.isfinite(timeout_s) or not 0 < timeout_s <= TRANSPORT_READY_TIMEOUT_S:
        raise ValueError('transport_ready_timeout_must_be_in_0_to_120_seconds')
    check_remote(remote)
    started=time.monotonic()
    evidence={'status':'waiting','remote':remote,'started_at':datetime.now(timezone.utc).isoformat(),
              'timeout_s':timeout_s,'attempts':[],'application_messages_sent':0,
              'scope':'WebSocket upgrade only; readiness does not establish notification delivery'}
    save_json(evidence_path,evidence)
    while True:
        remaining=timeout_s-(time.monotonic()-started)
        if remaining <= 0:
            evidence['status']='not_ready'
            break
        attempt={'started_at':datetime.now(timezone.utc).isoformat()}
        try:
            attempt.update(_websocket_handshake(remote,min(TRANSPORT_PROBE_TIMEOUT_S,remaining)),status='ready')
            evidence['status']='ready'
        except (OSError,ValueError,UnicodeError) as error:
            attempt.update(status='not_ready',error_type=type(error).__name__,reason=str(error))
        attempt['elapsed_s']=time.monotonic()-started
        evidence['attempts'].append(attempt)
        save_json(evidence_path,evidence)
        if evidence['status']=='ready':
            break
        remaining=timeout_s-(time.monotonic()-started)
        if remaining>0:
            time.sleep(min(TRANSPORT_PROBE_INTERVAL_S,remaining))
    evidence.update(finished_at=datetime.now(timezone.utc).isoformat(),elapsed_s=time.monotonic()-started)
    save_json(evidence_path,evidence)
    return evidence


def notify_completion(output: Path, thread_id: str, codex="codex", *, process_exited=False, remote=None,
                      queue_stopped=False, transport_ready_timeout_s=TRANSPORT_READY_TIMEOUT_S,
                      retry_not_sent=False):
    """Submit one notification; uncertain delivery is retained and never retried.

    ``remote``: the main session's app-server endpoint (default ``unix://`` + default_control_socket()).
    ``transport_ready_timeout_s``: seconds in (0, 120] (default 120) to wait for a read-only WebSocket upgrade before
    the single CLI submission; when none succeeds the receipt is ``not_sent`` and the CLI was never invoked. None
    ('off') invokes the CLI once without that wait. With the wait on, a malformed ``remote`` raises ``ValueError``
    before anything is claimed."""
    output = Path(output).resolve()
    thread_id = str(uuid.UUID(thread_id))
    remote = remote or "unix://" + str(default_control_socket())
    claim = output / ".main-session-wake.json"
    artifacts = output / "completion-hook"

    if transport_ready_timeout_s is not None:
        if (type(transport_ready_timeout_s) not in (int,float) or not math.isfinite(transport_ready_timeout_s)
                or not 0 < transport_ready_timeout_s <= TRANSPORT_READY_TIMEOUT_S):
            raise ValueError('transport_ready_timeout_must_be_in_0_to_120_seconds')
        check_remote(remote)

    # This lock distinguishes an active preflight from one interrupted before
    # the CLI. A manual recovery can only reuse a provably unsubmitted claim.
    with (output / '.main-session-wake.lock').open('a') as guard:
        try:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return {'status':'notification_in_progress','thread_id':thread_id,'already_claimed':True}
        return _notify_locked(output,thread_id,codex,process_exited=process_exited,remote=remote,
            queue_stopped=queue_stopped,transport_ready_timeout_s=transport_ready_timeout_s,
            retry_not_sent=retry_not_sent,claim=claim,artifacts=artifacts)


def _notify_locked(output,thread_id,codex,*,process_exited,remote,queue_stopped,
                   transport_ready_timeout_s,retry_not_sent,claim,artifacts):

    def existing():
        receipt = read_json(claim)
        if receipt.get("thread_id") != thread_id:
            raise ValueError("Queue notification already claimed for a different thread")
        if (artifacts / "receipt.json").exists():
            recorded = read_json(artifacts / "receipt.json")
            if recorded.get("thread_id") != thread_id:
                raise ValueError("Notification receipt belongs to a different thread")
        # The fsynced claim is the submission guard. A crash between updating
        # it and receipt.json must not let a stale not_sent receipt authorize
        # a second CLI invocation.
        return {**receipt, "already_claimed": True}

    if claim.exists():
        previous=existing()
        if not (retry_not_sent and previous.get('cli_invoked') is False
                and previous.get('status') in {'not_sent','transport_preflight'}):
            return previous
        artifacts.mkdir(exist_ok=True)
        history=artifacts/'preflight-history'
        history.mkdir(exist_ok=True)
        save_json(history/(uuid.uuid4().hex+'.json'),previous)
    state = queue_snapshot(output, process_exited, queue_stopped)
    prompt = prompt_for(output, state, process_exited, queue_stopped)
    args = [str(codex), "queue", "--thread", thread_id, "--message", prompt, "--remote", remote]
    receipt = {"status": "transport_preflight", "cli_invoked":False, "thread_id": thread_id, "queue_output": str(output),
               "claimed_at": datetime.now(timezone.utc).isoformat(), "artifacts": str(artifacts),
               "reason": "Transport readiness pending; native queue CLI has not been invoked"}
    if claim.exists():
        save_json(claim,receipt)
    else:
        try:
            stream=claim.open('x')
        except FileExistsError:
            return existing()
        with stream:
            json.dump(receipt,stream,indent=2,ensure_ascii=False)
            stream.flush();os.fsync(stream.fileno())
        sync_directory(output)
    artifacts.mkdir(exist_ok=True)
    (artifacts / "prompt.txt").write_text(prompt)
    save_json(artifacts / "queue-state.json", state)
    # The readiness window (None: 'off', no wait) is part of how this submission was made.
    save_json(artifacts / "command.json", {"argv": args, "transport_ready_timeout_s": transport_ready_timeout_s})
    receipt['transport_ready_timeout_s']=transport_ready_timeout_s
    if transport_ready_timeout_s is not None:
        readiness_path=artifacts/('transport-readiness-'+uuid.uuid4().hex+'.json')
        receipt['transport_readiness']=str(readiness_path)
        save_json(claim,receipt)
        readiness=wait_transport_ready(remote,readiness_path,timeout_s=transport_ready_timeout_s)
        if readiness['status']!='ready':
            receipt.update(status='not_sent',returncode=None,finished_at=datetime.now(timezone.utc).isoformat(),
                reason='Transport did not become ready before deadline; native queue CLI was not invoked')
            save_json(artifacts/'receipt.json',receipt)
            save_json(claim,receipt)
            return receipt
    # Persist ambiguity before starting a process: a crash after this point must
    # never cause automatic submission, even if the actual failure was connect.
    receipt.update(status='delivery_unknown',cli_invoked=True,
        reason='Native queue CLI submission starting; interrupted delivery is never retried')
    save_json(claim,receipt)
    save_json(artifacts/'receipt.json',receipt)
    try:
        with (artifacts / "stdout.log").open("w") as stdout, (artifacts / "stderr.log").open("w") as stderr:
            result = subprocess.run(args, stdout=stdout, stderr=stderr, check=False)
        receipt.update(returncode=result.returncode,
                       status="sent" if result.returncode == 0 else "delivery_unknown",
                       reason="Codex queue accepted notification" if result.returncode == 0 else "Codex queue returned nonzero; delivery uncertain, no automatic retry")
    except OSError as error:
        receipt.update(returncode=None, reason=f"{type(error).__name__}: {error}; no automatic retry")
    receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
    save_json(artifacts / "receipt.json", receipt)
    save_json(claim, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-output", required=True, type=Path)
    parser.add_argument("--thread", required=True)
    parser.add_argument("--codex", default="codex")
    parser.add_argument("--remote", help="The main session app-server endpoint")
    parser.add_argument('--transport-ready-timeout-s',type=transport_ready_timeout,default=TRANSPORT_READY_TIMEOUT_S,
        help="Seconds in (0, 120] (default 120) to wait for a read-only WebSocket upgrade before invoking the queue "
             "CLI once; 'off' invokes it once without waiting (for endpoints that do not answer a plain upgrade).")
    parser.add_argument('--retry-not-sent',action='store_true',
        help='Explicitly retry preflight only when a saved receipt proves the queue CLI was never invoked.')
    parser.add_argument("--pid", type=int)
    parser.add_argument("--start-ticks", type=int)
    args = parser.parse_args()
    if (args.pid is None) != (args.start_ticks is None):
        parser.error("--pid and --start-ticks must be supplied together")
    try:
        if args.pid is not None:
            wait_queue(args.queue_output, args.pid, args.start_ticks)
        receipt = notify_completion(args.queue_output, args.thread, args.codex, process_exited=args.pid is not None,
            remote=args.remote,transport_ready_timeout_s=args.transport_ready_timeout_s,retry_not_sent=args.retry_not_sent)
        print(json.dumps(receipt, ensure_ascii=False))
        return 0 if receipt["status"] == "sent" else 1
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{type(error).__name__}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
