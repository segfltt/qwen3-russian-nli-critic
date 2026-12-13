"""llama.cpp lifecycle and constrained next-token scores. Private port per instance."""

import contextlib
import ctypes
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

from contract import prompt


def own_children():
    if os.name != "nt":
        return None
    from ctypes import wintypes as w

    k = ctypes.WinDLL("kernel32", use_last_error=True)

    class Limits(ctypes.Structure):
        _fields_ = [
            ("times", ctypes.c_longlong * 2),
            ("flags", w.DWORD),
            ("ws", ctypes.c_size_t * 2),
            ("active", w.DWORD),
            ("mask", ctypes.c_size_t),
            ("prio", w.DWORD),
            ("sched", w.DWORD),
            ("io", ctypes.c_ulonglong * 6),
            ("mem", ctypes.c_size_t * 4),
        ]

    k.CreateJobObjectW.restype = w.HANDLE
    k.GetCurrentProcess.restype = w.HANDLE
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    k.SetInformationJobObject.argtypes = [w.HANDLE, w.DWORD, w.LPVOID, w.DWORD]
    job = k.CreateJobObjectW(None, None)
    lim = Limits(flags=0x2000)
    if (
        not job
        or not k.SetInformationJobObject(job, 9, ctypes.byref(lim), ctypes.sizeof(lim))
        or not k.AssignProcessToJobObject(job, k.GetCurrentProcess())
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return job  # held until process exit


class Engine:
    format_prompt = staticmethod(prompt)

    def __init__(self, port):
        self.url = f"http://127.0.0.1:{port}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def api(self, path, obj=None, timeout=90):
        req = urllib.request.Request(
            self.url + path,
            None if obj is None else json.dumps(obj).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with self.opener.open(req, timeout=timeout) as f:
                return json.load(f)
        except urllib.error.HTTPError as error:
            if error.code in (400, 413):
                raise ValueError(
                    "Превышено окно критика или некорректный запрос"
                ) from error
            raise

    def raw(self, context, claim):
        return self.api(
            "/completion",
            dict(
                prompt=self.format_prompt(context, claim),
                n_predict=1,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                min_p=0.0,
                repeat_penalty=1.0,
                seed=77,
                logit_bias=[[i, 80.0] for i in [32, 33, 34]],
                n_probs=3,
                post_sampling_probs=True,
                cache_prompt=True,
            ),
        )

    def score(self, context, claim):
        begin = time.perf_counter()
        if not all(isinstance(s, str) and s.strip() for s in (context, claim)):
            raise ValueError("Нужны непустые строки context и claim")
        if len(context) + len(claim) > 20000:
            raise ValueError("Разбейте текст на фрагменты")
        d = self.raw(context, claim)
        if d.get("truncated"):
            raise ValueError("Текст не поместился в окно")
        top = d["completion_probabilities"][0]["top_probs"]
        probs = {row["token"]: row["prob"] for row in top}
        if set(probs) != set("ABC") or not 0.999 < sum(probs.values()) < 1.001:
            raise RuntimeError("Unexpected label probabilities")
        t = d["timings"]
        return dict(
            probs=[probs[k] for k in "ABC"],
            ms=round(1000 * (time.perf_counter() - begin), 2),
            input_tokens=t["prompt_n"] + t.get("cache_n", 0),
            output_tokens=t["predicted_n"],
        )


@contextlib.contextmanager
def engine(path, gpu=False, slots=1):
    if not path.is_file():
        raise FileNotFoundError(path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [
        os.environ.get("LLAMA_SERVER", "llama-server"),
        "-m",
        str(path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(max(4096, slots * 1024)),
        "-np",
        str(slots),
        "-t",
        "8",
        "-tb",
        "12",
        "-ngl",
        "99" if gpu else "0",
        "--fit",
        "off",
        "-cram",
        "0",
        "--no-webui",
        "--no-warmup",
        "--no-context-shift",
        "--no-slots",
    ]
    if not gpu:
        args += ["--device", "none"]
    client = Engine(port)
    with tempfile.TemporaryFile() as logs:
        proc = subprocess.Popen(
            args,
            stdout=logs,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            until = time.monotonic() + 80
            while proc.poll() is None and time.monotonic() < until:
                try:
                    if client.api("/health", timeout=1).get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.15)
            else:
                logs.seek(0)
                raise RuntimeError(logs.read().decode(errors="replace")[-1200:])
            yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
