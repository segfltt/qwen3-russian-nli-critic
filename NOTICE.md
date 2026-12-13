# Model provenance

* The Q8_0 GGUF is a modified [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) checkpoint from the Qwen team. Modifications include Russian NLI LoRA fine-tuning, merging and quantization. See [Apache License 2.0](LICENSE-QWEN).
* The FP32 ONNX classifier and tokenizer derive from [RuBERT-tiny2](https://huggingface.co/cointegrated/rubert-tiny2) by cointegrated. The encoder was fine-tuned for three-way NLI and exported to ONNX. See [MIT terms](LICENSE-RUBERT).
* Training uses synthetic examples and [Russian translations of NLI data](https://huggingface.co/datasets/cointegrated/nli-rus-translated-v2021). Translation errors and source-specific terms may apply. This distribution includes no training corpus or evaluation text. Check the original terms before reuse, particularly for commercial applications.
* Upstream licenses apply to their respective components. This independent research project has no affiliation with Qwen or Open WebUI.
