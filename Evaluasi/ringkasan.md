
| Aspek | Hasil |
|---|---|
| Data train / val / test STIF / test kustom | 2696 / 239 / 359 / 56 baris |
| Backbone | unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit |
| LoRA r / alpha | 16 / 32 |
| Lama training | 7.3 menit, berhenti di epoch 2.00 |
| Validation loss terbaik | 0.5903 |
| BLEU sebelum → sesudah | STIF: 9.86 → **44.72** (GGUF 40.93) | Kustom: 13.82 → **39.18** (GGUF 35.58) |
| chrF sebelum → sesudah | STIF: 39.79 → **71.88** (GGUF 69.66) | Kustom: 40.85 → **64.69** (GGUF 61.2) |
| Exact match (%) sebelum → sesudah | STIF: 0.28 → **2.23** (GGUF 1.67) | Kustom: 0.0 → **0.0** (GGUF 5.36) |
| Ukuran GGUF Q4_K_M | 0.92 GB |
| Respons Ollama (GPU Colab) | 0.23 detik/kalimat |
| Adapter LoRA | https://huggingface.co/faisalwp/qwen2.5-1.5b-slang-baku-lora |
| GGUF + Modelfile | https://huggingface.co/faisalwp/qwen2.5-1.5b-slang-baku-GGUF |
