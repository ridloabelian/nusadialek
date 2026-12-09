#!/usr/bin/env python3
"""Resilient Colab execution helper honoring isolated COLAB_SESSIONS_FILE and profile."""

from __future__ import annotations

import os
import sys

PROFILE = os.environ.get("COLAB_PROFILE", "default")
VAULT_MOUNT = os.environ.get("VAULT_MOUNT", "/root/vault")

if PROFILE == "default":
    PROFILE_HOME = VAULT_MOUNT
    XDG_CONFIG = f"{VAULT_MOUNT}/.config"
    XDG_CACHE = f"{VAULT_MOUNT}/.cache"
    CONFIG_DIR = f"{XDG_CONFIG}/colab-cli"
else:
    PROFILE_HOME = f"{VAULT_MOUNT}/.config/colab-cli/profiles/{PROFILE}"
    XDG_CONFIG = f"{PROFILE_HOME}/.config"
    XDG_CACHE = f"{PROFILE_HOME}/.cache"
    CONFIG_DIR = f"{XDG_CONFIG}/colab-cli"

os.environ["HOME"] = PROFILE_HOME
os.environ["XDG_CONFIG_HOME"] = XDG_CONFIG
os.environ["XDG_CACHE_HOME"] = XDG_CACHE
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = f"{CONFIG_DIR}/adc.json"

from colab_cli.auth import AuthProvider  # noqa: E402
from colab_cli.common import state  # noqa: E402
from colab_cli.runtime import ColabRuntime  # noqa: E402


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: colab_exec_wait.py <session_name> <python_code_string>", file=sys.stderr)
        return 2

    session_name = sys.argv[1]
    code = sys.argv[2]

    sessions_file = os.environ.get(
        "COLAB_SESSIONS_FILE",
        "/root/vault/.config/colab-cli/sessions-nusadialek.json",
    )
    state.config_path = sessions_file
    state.auth_provider = AuthProvider.ADC

    s = state.get_session(session_name)
    assert s is not None, f"Session {session_name} not found in {sessions_file}"

    by_ep = {a.endpoint: a for a in state.client.list_assignments()}
    if s.endpoint in by_ep:
        info = by_ep[s.endpoint].runtime_proxy_info
        s.token = info.token
        s.url = info.url
        s.token_expires_at = info.expires_at()

    def on_started(kid: str) -> None:
        s.kernel_id = kid
        state.store.add(s)

    def on_sess_started(sid: str) -> None:
        s.session_id = sid
        state.store.add(s)

    runtime = ColabRuntime(
        s.url,
        s.token,
        kernel_id=None,
        session_id=None,
        on_kernel_started=on_started,
        on_session_started=on_sess_started,
    )

    def hook(out: dict) -> None:
        otype = out.get("output_type")
        if otype == "stream":
            print(out.get("text", ""), end="", flush=True)
        elif otype == "error":
            print("\n".join(out.get("traceback", [])), file=sys.stderr, flush=True)

    exit_code = 0
    try:
        kc = runtime.kernel_client
        ready = kc._manager.client.connection_ready.wait(timeout=90)
        if not ready:
            raise RuntimeError("Timed out after 90s waiting for Colab WebSocket connection_ready")
        print("[colab_exec_wait] WebSocket READY, executing code...", flush=True)
        outputs = runtime.execute_code(code, output_hook=hook, timeout=3600)
        for out in outputs:
            if out.get("output_type") == "error":
                exit_code = 1
    except Exception as exc:
        print(f"[colab_exec_wait] ERROR: {exc}", file=sys.stderr, flush=True)
        exit_code = 1
    finally:
        try:
            runtime.stop()
        except Exception:
            pass
    os._exit(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
