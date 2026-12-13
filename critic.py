"""Local verification of individual claims, interactive UI, HTTP and CLI."""

import argparse
import contextlib
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from contract import HERE, LABELS, MODELS
from engine import engine, own_children


def scale(p, t):
    q = [max(1e-30, v) ** (1 / t) for v in p]
    return [v / sum(q) for v in q]


PORT = 58349
THRESHOLD = 0.85
ALERTS = ("recheck", "evidence", "verify")
MESSAGES = {
    "verify": "В выводе может быть ошибка или недостающее основание. Проверь источник. Критик не уверен, какой именно случай перед ним.",
    "recheck": "Возможно противоречие. Сверь исходные факты, отрицания, числа и условия. Исправь вывод только при подтверждённой ошибке.",
    "evidence": "Возможно, основания не хватает. Найди прямое подтверждение или явно обозначь допущение.",
    "abstain": "Сигнал неоднозначен. Проверь вывод самостоятельно.",
    "pass": "Критик не видит явной проблемы. Это не гарантия истинности.",
}


def decision(probs, threshold=THRESHOLD, review_threshold=None):
    high = max(probs)
    index = probs.index(high)
    action = ["pass", "recheck", "evidence"][index] if high >= threshold else "abstain"
    if review_threshold is not None and index != 0:
        if sum(probs[1:]) < review_threshold:
            action = "abstain"
        elif high < threshold:
            action = "verify"
    return dict(
        verdict=list(LABELS.values())[index],
        action=action,
        feedback=MESSAGES[action],
        scores={k: round(p, 5) for k, p in zip(LABELS.values(), probs)},
    )


def review(client, temperature, context, claim):
    raw = client.score(context, claim)
    probs = scale(raw.pop("probs"), temperature)
    return dict(
        claim=claim,
        **decision(probs, review_threshold=getattr(client, "review_threshold", None)),
        **raw,
    )


def combine_candidate(candidate, action):
    """Only explicit categorical recommendations may replace a candidate label."""
    if candidate not in ("A", "B", "C"):
        raise ValueError("Метка candidate должна быть A, B или C")
    return {"pass": "A", "recheck": "B", "evidence": "C"}.get(action, candidate)


@contextlib.contextmanager
def worker(version, gpu):
    from encoder_v4 import Ensemble

    with engine(MODELS / "Critic-1.7B-Q8_0.gguf", gpu) as qwen:
        client = Ensemble(qwen, 0.35)
        client.review_threshold = 0.912
        yield client, 1.25


def batch(payload, client, temp, version):
    if not isinstance(payload, dict):
        raise ValueError("Ожидается объект JSON")
    ctx = payload.get("context")
    if "candidate" in payload and (
        "claim" not in payload or "steps" in payload or "claims" in payload
    ):
        raise ValueError("Для candidate нужен ровно один claim")
    if "steps" in payload:
        from cb_guard import check_steps

        if "claim" in payload or "claims" in payload:
            raise ValueError("Укажите только steps или только claims")
        return dict(
            model=version,
            threshold=THRESHOLD,
            review_threshold=getattr(client, "review_threshold", None),
            **check_steps(client, temp, ctx, payload["steps"]),
        )
    claims = payload.get("claims", [payload.get("claim")])
    if (
        not isinstance(claims, list)
        or not 1 <= len(claims) <= 8
        or ("claim" in payload and "claims" in payload)
    ):
        raise ValueError("Передайте claim или от 1 до 8 строк в claims")
    if not all(
        isinstance(s, str) and s.strip() and len(s) <= 20000 for s in [ctx, *claims]
    ):
        raise ValueError(
            "Укажите исходные данные и вывод. Пустая строка или слишком длинное поле."
        )
    if "candidate" in payload:
        combine_candidate(payload["candidate"], "abstain")
    result = dict(
        model=version,
        threshold=THRESHOLD,
        review_threshold=getattr(client, "review_threshold", None),
        checks=[review(client, temp, ctx, h) for h in claims],
    )
    if "candidate" in payload:
        candidate = payload["candidate"]
        proposed = combine_candidate(candidate, result["checks"][0]["action"])
        result.update(
            candidate=candidate, recommended=proposed, changed=proposed != candidate
        )
    return result


def handler(client, temp, version, port):
    allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
    lock = threading.Lock()

    class HTTP(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def setup(self):
            super().setup()
            self.connection.settimeout(15)

        def allowed(self):
            host = self.headers.get("Host")
            return (
                host in allowed
                and self.headers.get("Origin", "http://" + host) == "http://" + host
            )

        def reply(self, status, data):
            html = isinstance(data, bytes)
            content = data if html else json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header(
                "Content-Type",
                ("text/html" if html else "application/json") + "; charset=utf-8",
            )
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if not self.allowed():
                return self.reply(403, {})
            if self.path == "/":
                page = (HERE / "index.html").read_text(encoding="utf-8")
                return self.reply(
                    200, page.replace("__VERSION__", version).encode("utf-8")
                )
            if self.path == "/health":
                return self.reply(200, dict(service="LLMHub Critic", version=version))
            return self.reply(404, {})

        def do_POST(self):
            if not self.allowed():
                return self.reply(403, {})
            if self.path != "/check":
                return self.reply(404, {})
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 131072:
                    return self.reply(413, {})
                payload = json.loads(self.rfile.read(size))
                if not lock.acquire(timeout=3):
                    return self.reply(503, dict(error="Критик занят"))
                try:
                    result = batch(payload, client, temp, version)
                finally:
                    lock.release()
            except (ValueError, RecursionError) as err:
                return self.reply(400, dict(error=str(err)))
            except (OSError, RuntimeError, KeyError):
                return self.reply(503, dict(error="Движок не ответил"))
            return self.reply(200, result)

    return HTTP


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true", help="Use GPU instead of CPU")
    parser.set_defaults(version="v4")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--context")
    parser.add_argument("--claim", action="append")
    parser.add_argument("--step", action="append")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if (args.claim and args.step) or bool(args.context) != bool(
        args.claim or args.step
    ):
        parser.error("Use --context with --claim or --step")
    own_children()
    with worker(args.version, args.gpu) as (client, temp):
        if args.context:
            payload = (
                dict(context=args.context, steps=args.step)
                if args.step
                else dict(context=args.context, claims=args.claim)
            )
            print(
                json.dumps(
                    batch(payload, client, temp, args.version),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        with ThreadingHTTPServer(
            ("127.0.0.1", args.port), handler(client, temp, args.version, args.port)
        ) as server:
            url = f"http://127.0.0.1:{args.port}/"
            device = "GPU" if args.gpu else "CPU"
            print(
                f"LLMHub Critic · {args.version} · {device} · {url} · Ctrl+C для остановки",
                flush=True,
            )
            if args.open:
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
