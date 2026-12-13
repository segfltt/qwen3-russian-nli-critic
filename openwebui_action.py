"""
title: Критик V4 · Проверить выводы
description: Сверяет до восьми фраз ответа с указанным текстом на локальном сервере.
version: 4.0.0
"""

import re
from html import escape

import aiohttp
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

LABELS = {
    "pass": ("#078469", "Явных проблем не видно"),
    "abstain": ("#78869a", "Нет решения"),
    "verify": ("#bb790e", "Нужна проверка"),
    "evidence": ("#bb790e", "Возможно, мало данных"),
    "recheck": ("#cf5142", "Возможно противоречие"),
}


def visible(message):
    text = message.get("content", "")
    if isinstance(text, list):
        text = "\n".join(
            p.get("text", "")
            for p in text
            if isinstance(p, dict) and p.get("type") == "text"
        )
    if not isinstance(text, str):
        return ""
    text = re.sub(
        r"<(think|thinking|reasoning|details)\b[^>]*>.*?(?:</\1\s*>|\Z)",
        "\n",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return text.strip()


def extract(body):
    messages = body.get("messages") or []
    target = body.get("id")
    idx = next(
        (i for i, m in enumerate(messages) if target and m.get("id") == target),
        len(messages) - 1,
    )
    if idx < 0 or messages[idx].get("role") != "assistant":
        return "", []
    source = next(
        (visible(m) for m in reversed(messages[:idx]) if m.get("role") == "user"), ""
    )
    text = visible(messages[idx])
    text = re.sub(
        r"(?ms)^[ \t]*(```|~~~).*?(?:^[ \t]*\1[^\n]*|\Z)", "\n", text
    )
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    claims = []
    for line in text.splitlines():
        if line.startswith(("    ", "\t")) or line.strip().startswith(("#", "|", ">")) or not line.strip():
            continue
        line = re.sub(r"^\s*(?:[-*•] |\d+[.)] )", "", line).replace("**", "").strip()
        for part in re.split(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z0-9])", line):
            if part and not part.endswith(("?", ":")) and part not in claims:
                claims.append(part)
    return source, claims


def panel(title, content):
    return HTMLResponse(
        """<!doctype html><html lang="ru"><meta charset="utf-8">
<style>body{color-scheme:light dark;margin:0;font:14px/1.5 system-ui;color:light-dark(#20333d,#eee);overflow-wrap:anywhere}
main{border:1px solid #87929955;border-radius:14px;padding:14px}section{border-left:3px solid;padding-left:12px;margin:12px 0}
small{opacity:.79}b{display:block}strong{font-size:16px}</style>
<main><strong>Критик V4 · """
        + escape(title)
        + "</strong>"
        + content
        + "</main></html>",
        headers={"Content-Disposition": "inline"},
    )


class Action:
    class Valves(BaseModel):
        docker: bool = True

    def __init__(self):
        self.valves = self.Valves()

    async def action(self, body: dict, __event_call__):
        source, items = extract(body)
        if not items:
            return panel(
                "Нет выводов",
                "<p>Нужен ответ с явными утверждениями в обычном тексте.</p>",
            )
        source = await __event_call__(
            {
                "type": "input",
                "data": {
                    "title": "С чем сверить ответ?",
                    "message": f"Фраз для проверки — {min(len(items), 8)} из {len(items)}. Оставьте только факты или вставьте текст источника. Страницы и файлы автоматически не читаются.",
                    "placeholder": "Вставьте факты здесь",
                    "type": "textarea",
                    "value": source,
                },
            }
        )
        if not isinstance(source, str) or not source.strip():
            return {}
        host = "host.docker.internal" if self.valves.docker else "127.0.0.1"
        url = f"http://{host}:58349"
        try:
            async with aiohttp.ClientSession(
                headers={"Host": "127.0.0.1:58349"},
                timeout=aiohttp.ClientTimeout(total=70),
                trust_env=False,
            ) as client:
                async with client.get(url + "/health", allow_redirects=False) as r:
                    if r.status != 200 or (await r.json()).get("version") != "v4":
                        raise ValueError()
                async with client.post(
                    url + "/check",
                    json={"context": source.strip(), "steps": items[:8]},
                    allow_redirects=False,
                ) as r:
                    if r.status in (400, 413):
                        return panel(
                            "Слишком длинный текст",
                            "<p>Сократите источник или ответ и повторите проверку.</p>",
                        )
                    if r.status != 200:
                        raise ValueError()
                    checks = (await r.json())["checks"]
        except (aiohttp.ClientError, TimeoutError, ValueError, KeyError, OSError):
            return panel(
                "Нет связи",
                "<p>Проверьте, что V4 запущена на порту 58349 и доступна из Open WebUI. Повторите проверку.</p>",
            )
        rows = ""
        for row in checks:
            color, label = LABELS[row["action"]]
            if "calculation" in row:
                label = (
                    "Вычисление верно"
                    if row["action"] == "pass"
                    else "Ошибка вычисления"
                )
            rows += f'<section style="border-color:{color}"><b>{label}</b>{escape(row["claim"])}</section>'
        return panel(
            f"Проверено фраз {len(checks)} из {len(items)}",
            rows
            + "<small>Только по указанному тексту. Деление на фразы приблизительное. Молчание критика не подтверждает ответ.</small>",
        )
