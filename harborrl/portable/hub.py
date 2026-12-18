"""One rollout on a short-lived, loopback-only HubManager."""
from __future__ import annotations

import json
import logging
import secrets
import threading
from contextlib import closing
from http.client import HTTPConnection
from tempfile import TemporaryDirectory

from harborrl.deployment.hub_server import HubManager, make_hub_server
from harborrl.trajectories.native import digest, encode

_HOST = "127.0.0.1"
_TIMEOUT = 5


def _request(port, path, body=None, *, worker=None, expected=200):
    # A direct connection cannot be redirected or sent through a configured proxy.
    headers = {"Content-Type": "application/json"}
    if worker:
        headers["X-Worker-ID"] = worker
    with closing(HTTPConnection(_HOST, port, timeout=_TIMEOUT)) as client:
        if body is None:
            client.request("GET", path, headers=headers)
        else:
            client.request("POST", path, encode(body), headers)
        with client.getresponse() as response:
            if response.status != expected:
                raise ValueError(f"Hub {path} returned HTTP {response.status}")
            return json.loads(response.read())


def _dispatch(port, request, execute):
    run_id, worker = secrets.token_hex(12), secrets.token_hex(12)
    submitted = _request(port, "/hub/rollout_tasks", {"run_id": run_id, "request": request}, expected=201)
    task_id = submitted.get("task_id")
    if not task_id or submitted.get("status") != "queued":
        raise ValueError("Hub did not queue the rollout")
    binding = {"run_id": run_id, "group_id": request["group_id"]}
    pulled = _request(port, "/pull/rollout_task", worker=worker)
    if pulled != {**binding, "task_id": task_id, "request": request}:
        raise ValueError("Hub assignment mismatch")

    def report(receipt, state, error=None):
        ack = _request(port, "/report/rollout_result", {
            "worker_id": worker, "task_id": task_id, "result": receipt,
        })
        if ack.get("acknowledged") is not True or ack.get("task_id") != task_id:
            raise ValueError("Hub acknowledgement mismatch")
        status = _request(port, "/hub/rollout_tasks/status", {"task_ids": [task_id]})
        required = {**binding, "status": state, "result": receipt if error is None else None, "error": error}
        # Failed tasks have a null result, but the digest still covers the posted receipt.
        legacy = {"tasks": {task_id: required}}
        current = {"tasks": {task_id: {**required, "report_digest": digest(receipt)}}}
        if digest(status) not in (digest(legacy), digest(current)):
            raise ValueError("Hub receipt mismatch")

    # The worker and consumer share memory. Only digests enter the HTTP journal.
    try:
        batch, groups = execute(pulled["request"])
    except Exception as exc:
        error = type(exc).__name__
        report({"success": False, "error": error}, "failed", error)
        raise
    report({"success": True, "request_digest": digest(request), "ir_digest": digest(groups)}, "completed")
    return batch, groups


def via_hub(request, execute):
    with (TemporaryDirectory(prefix="harborrl-hub-") as root,
          closing(HubManager(hub_config={}, run_root=root)) as manager,
          make_hub_server(manager, host=_HOST, port=0, max_body_bytes=8192) as server):
        class Handler(server.RequestHandlerClass):
            def setup(self):
                super().setup()
                self.connection.settimeout(_TIMEOUT)

            def log_message(self, fmt, *args):
                logging.getLogger(__name__).debug(fmt, *args)

        server.RequestHandlerClass = Handler
        server.daemon_threads = False  # server_close joins the request handlers.
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), name="portable-hub")
        thread.start()
        try:
            return _dispatch(server.server_port, request, execute)
        finally:
            server.shutdown()
            thread.join(timeout=_TIMEOUT)
            if thread.is_alive():
                raise TimeoutError("Hub did not stop")
