# Qwen3 Russian NLI Critic

[![Tests](https://github.com/segfltt/qwen3-russian-nli-critic/actions/workflows/tests.yml/badge.svg)](https://github.com/segfltt/qwen3-russian-nli-critic/actions/workflows/tests.yml)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-V4_weights-ffd563)](https://huggingface.co/sneakybeaky/Qwen3-1.7B-Russian-NLI-Critic-GGUF)
[![Explore](https://img.shields.io/badge/Explore-11%2C200_pairs-087d69)](https://segfltt.github.io/qwen3-russian-nli-critic/)

**Does a Russian claim follow from the text?** Give this local verifier a passage and up to eight claims. It scores support, contradiction and insufficient evidence. Use the Open WebUI action, a standalone browser UI, the CLI or a loopback HTTP API.

[**Explore the benchmark →**](https://segfltt.github.io/qwen3-russian-nli-critic/) · [Weights & model card](https://huggingface.co/sneakybeaky/Qwen3-1.7B-Russian-NLI-Critic-GGUF) · [Инструкция на русском](README.ru.md)

![V4 benchmark overview with label accuracy and alert recall](docs/overview.svg)

> **Experimental.** On five unfamiliar task types V4 issued zero warnings and explicitly passed 90 unsupported claims. Use its warnings to guide review. Always check the source before acting.

## Run locally

Use Python 3.10+ and [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) with `llama-server` on your PATH. Tested with b13101 on Windows. Set `LLAMA_SERVER` to the executable path if needed. The default uses CPU. Allow about 4 GB disk space for weights and their download cache.

```sh
git clone https://github.com/segfltt/qwen3-russian-nli-critic.git
cd qwen3-russian-nli-critic
python -m pip install -r requirements.txt
python download.py
python critic.py --open
```

The downloader pins a model revision and checks SHA-256 for all three files. After setup, inference runs locally. The UI listens at [127.0.0.1:58349](http://127.0.0.1:58349). Stop with Ctrl+C. For one-off inference, use a separate invocation.

```sh
python critic.py --context "Поезд отправляется в 15 часов." --claim "Поезд отправляется в 16 часов."
```

## Connect Open WebUI

1. Start `python critic.py` on the same host. Verify [health](http://127.0.0.1:58349/health).
2. In Admin Panel → Functions, review and import [openwebui_action.py](openwebui_action.py) as a new function. Enable it and attach it under **Actions** on the model you use. Tested on Open WebUI v0.14.0.
3. For native installations set the function valve `docker` to false. Docker Desktop uses `host.docker.internal` by default. The container needs to reach the host loopback service. A Linux bridge may require different networking. Keep the service private.
4. Under a response, click **Критик V4 · Проверить выводы**. Replace the prefilled prompt with the facts to check against. Confirm to get a separate panel.

The action heuristically extracts up to eight distinct phrases, skipping fenced code and marked reasoning. Review the extracted text. It does not open links, fetch attachments or rewrite the answer. Open WebUI may retain the review in chat history. Only use it with a trusted local server.

## API

With the server running, send JSON to `POST /check`. Example using Python's standard library

```python
import json
from urllib.request import Request, urlopen

payload = {
    "context": "В отчёте за март указано 42 заказа.",
    "claims": ["В марте было 42 заказа.", "В апреле было 42 заказа."],
}
request = Request("http://127.0.0.1:58349/check", json.dumps(payload).encode(),
                  {"Content-Type": "application/json"})
with urlopen(request, timeout=60) as response:
    for row in json.load(response)["checks"]:
        print(row["claim"], row["action"], row["scores"])
```

Use `steps` instead of `claims` for exact numerical comparisons such as `0.1 + 0.2 = 0.3`. Each other step is checked independently against the same source. The tool does not verify how operands were derived. Keep each source–claim pair within the encoder's 2,048 tokens and Qwen's 4,096-token prompt window.

| Action | Interpretation |
|---|---|
| `recheck` | Possible contradiction |
| `evidence` | May need more evidence |
| `verify` | Review suggested, reason uncertain |
| `abstain` | No recommendation |
| `pass` | No strong objection, errors still possible |

## What was measured?

V4 pools Qwen3-1.7B Q8_0 and RuBERT-tiny2 ONNX scores with weights 0.65 and 0.35 in log space. Temperature is 1.25. A leading score of 0.85 permits an individual label. Warnings also require combined contradiction and insufficient-evidence scores of at least 0.912. These thresholds do not guarantee accuracy.

| Evaluation | Correct leading label | Warnings on unsupported | False alarms | Incorrect passes |
|---|---:|---:|---:|---:|
| Mixed | 6,565 / 10,000 | 1,465 / 6,664 | 72 / 3,336 | 2 |
| Unfamiliar types | 526 / 1,200 | 0 / 800 | 0 / 400 | 90 |

The mixed split includes 9,000 synthetic pairs and 1,000 translated NLI pairs. V4 got 706 of the translated pairs right. A baseline using the source alone got 6,493 synthetic labels right, suggesting shortcuts. Transfer changes the task families to schedules, connections, eligibility, revisions and units. V4 solved 12 of 400 three-claim groups completely. Label accuracy includes abstentions. The arithmetic helper is excluded.

[Inspect the counts](docs/metrics.json) or serve the interactive explorer locally with `python -m http.server 8000 --bind 127.0.0.1 --directory docs`. Run `python -m unittest -v` to check arithmetic, thresholds, input handling and report totals without weights. Raw examples and training code are outside this inference release.

[Training summary](https://huggingface.co/sneakybeaky/Qwen3-1.7B-Russian-NLI-Critic-GGUF) · [Model provenance and licenses](NOTICE.md)
