"""Small independent verifier, usable on CPU with no PyTorch dependency."""

import math
import time

from contract import MODELS


class Encoder:
    def __init__(self, path=None):
        import onnxruntime as rt
        from tokenizers import Tokenizer

        if path is None:
            path = MODELS / "encoder"
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        options = rt.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = rt.InferenceSession(
            str(path / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def score(self, context, claim):
        import numpy as np

        begin = time.perf_counter()
        if not all(isinstance(s, str) and s.strip() for s in (context, claim)):
            raise ValueError("Нужны непустые строки context и claim")
        if len(context) + len(claim) > 20000:
            raise ValueError("Разбейте текст на фрагменты")
        x = self.tokenizer.encode(context, claim)
        if len(x.ids) > 2048:
            raise ValueError(
                "Критик на 29M принимает до 2048 токенов. Разбейте текст на фрагменты."
            )
        feed = {
            k: np.asarray([v], dtype=np.int64)
            for k, v in zip(
                ("input_ids", "attention_mask", "token_type_ids"),
                (x.ids, x.attention_mask, x.type_ids),
            )
        }
        logits = self.session.run(None, feed)[0][0].tolist()
        values = [math.exp(x - max(logits)) for x in logits]
        return dict(
            probs=[v / sum(values) for v in values],
            input_tokens=len(x.ids),
            output_tokens=0,
            ms=round(1000 * (time.perf_counter() - begin), 2),
        )


def pool(left, right, weight):
    values = [
        max(a, 1e-30) ** (1 - weight) * max(b, 1e-30) ** weight
        for a, b in zip(left, right)
    ]
    return [v / sum(values) for v in values]


class Ensemble:
    def __init__(self, qwen, weight):
        self.encoder = Encoder()
        self.qwen = qwen
        self.weight = weight

    def score(self, context, claim):
        tiny = self.encoder.score(context, claim)
        row = self.qwen.score(context, claim)
        row["probs"] = pool(row["probs"], tiny["probs"], self.weight)
        row["encoder_tokens"] = tiny["input_tokens"]
        row["ms"] = round(row["ms"] + tiny["ms"], 2)
        return row
