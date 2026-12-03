<p align="center">
  <a href="https://galasulin.github.io/local-ai-hebrew/"><img src="docs/showcase/hero.png" alt="local-ai-hebrew" width="100%"></a>
</p>

<h1 align="center">local-ai-hebrew</h1>

<p align="center">
  <b>Local language models and Hebrew meeting transcription on one laptop, with real measurements.</b><br>
  Ollama and LM Studio for the models, Vibe with the ivrit.ai Whisper model for Hebrew speech. Nothing is sent to a cloud service.
</p>

<p align="center">
  <b>🇬🇧 English</b> · <a href="README.he.md">🇮🇱 עברית</a> ·
  <a href="https://galasulin.github.io/local-ai-hebrew/"><b>▶ Live page</b></a>
</p>

---

## At a glance

| | |
|---|---|
| **What** | A tested local AI setup for an IT manager's laptop: two LLMs for text and code, and Hebrew speech-to-text for meetings |
| **Hardware** | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM) · Intel Core i9-14900HX (24 cores) · 32 GB RAM · Windows 11 |
| **Software** | Ollama 0.40.17 · LM Studio 0.4.29 · Vibe 3.2.2 (whisper.cpp, Vulkan) |
| **Models** | `qwen3.5:9b` and `qwen2.5-coder:7b` (both Q4_K_M) · `ivrit-ai/whisper-large-v3-turbo-ggml` |
| **Measured on** | 03.12.2026, on this laptop. The raw output is in [`bench/results-2026-12-03.jsonl`](bench/results-2026-12-03.jsonl) |

| 42.0 | 51.4 | 0.09 s | 7.5 GB | 2.9 s |
|:-:|:-:|:-:|:-:|:-:|
| **tokens/s · qwen3.5:9b** | **tokens/s · qwen2.5-coder:7b** | **first token, warm** | **peak VRAM of 8 GB** | **38.6 s of Hebrew audio, transcribed** |

## Part 1 · Local LLMs

### Setup

```powershell
winget install Ollama.Ollama
ollama pull qwen3.5:9b
ollama pull qwen2.5-coder:7b
ollama run qwen3.5:9b "סכם בשלוש נקודות למה כדאי לגבות שרת SQL כל לילה"
```

Ollama serves a local API on `127.0.0.1:11434` that scripts and editors call. **LM Studio** runs next to it as the graphical side: a model browser, a chat window for quick tests, and a vision model (`Qwen2.5-VL-7B-Instruct`, Q4_K_M) for questions about screenshots.

### Why these two models

| Model | Size on the GPU | Why |
|---|---|---|
| `qwen3.5:9b` · Q4_K_M | 5.22 GiB | The largest general model that still fits **entirely** in 8 GB of VRAM together with a 4K context and what Windows already uses. Text, summaries, drafts, Hebrew prompts. |
| `qwen2.5-coder:7b` · Q4_K_M | 4.43 GiB | A model trained for code: PowerShell, SQL, Python. Smaller and faster (51 tokens/s), and it leaves room on the GPU. |

### Quantization and VRAM

- **Q4_K_M** stores the weights in about 4-5 bits instead of 16. A 9-billion-parameter model drops from about 18 GB to **5.22 GiB**, which is what makes it fit on an 8 GB laptop GPU.
- **The rule on this laptop:** the model, its context and the memory Windows already uses (1-2 GB) must all fit in 8 GB. When a model does not fit, Ollama moves layers to the CPU and system RAM, and generation becomes several times slower.
- **Measured:** both models ran 100 % on the GPU (`size_vram` equals the model size in `ollama ps`). Peak VRAM while generating was 7.5 GB for `qwen3.5:9b` and 5.8 GB for `qwen2.5-coder:7b`.

<p align="center"><img src="docs/assets/bench-chart.png" alt="Measured speed, first-token time, VRAM and cold start" width="100%"></p>

### Measurements

Two prompts (a Hebrew summary and a PowerShell function), 3 runs each, `temperature 0.2`, up to 300 generated tokens, `seed 7`, thinking mode off for `qwen3.5:9b`. Run 1 starts with the model unloaded.

| | `qwen3.5:9b` | `qwen2.5-coder:7b` |
|---|---|---|
| Generation speed (median) | **42.0 tokens/s** | **51.4 tokens/s** |
| Time to first token, model already loaded | 0.09 s | 0.05 s |
| Time to first token, cold (load + first token) | 7.9 s | 3.9 s |
| Prompt processing, model loaded (short prompts) | 640-1,060 tokens/s | 2,770-2,920 tokens/s |
| Model in VRAM | 5.22 GiB | 4.43 GiB |
| Peak VRAM during generation | 7.5 GB of 8 GB | 5.8 GB of 8 GB |
| Context window used | 4,096 | 4,096 |

Run it yourself: `python bench/bench.py` (it only talks to `127.0.0.1:11434` and reads `nvidia-smi`).

### When local, when cloud

| Local | Cloud |
|---|---|
| Anything with customer, patient, employee or internal data | Long documents and long context (well beyond 4-8K tokens) |
| Short drafts, summaries, rewrites, translations | Hard reasoning, architecture, multi-step agent work |
| Scripts and one-off code (PowerShell, SQL) | Large codebases and refactoring across many files |
| Offline work, or when the answer is needed in under a second | When the best model matters more than where the data sits |

## Part 2 · Hebrew meeting transcription, locally

### Why local

- **Privacy.** The recording and the transcript stay on the laptop.
- **No bot joins the meeting.** Nobody sees an extra participant, and nobody has to approve one.
- **No summary is e-mailed to every participant.** I decide what is shared, with whom, and when.

### Setup

1. Install **Vibe** (an open-source desktop app built on whisper.cpp) from its GitHub releases page.
2. In Vibe, choose the Hebrew model from **ivrit.ai**: `whisper-large-v3-turbo` in ggml format, 1.62 GB. The installed file is byte-identical to `ivrit-ai/whisper-large-v3-turbo-ggml` on Hugging Face (same size, same SHA-256).
3. Settings used here: language `he` · beam search, `beam_size 5`, `best_of 5` · speaker recognition on (a 4-speaker diarization model) · Silero voice-activity detection · right-to-left transcript · automatic export to DOCX · transcribe right after a recording ends.

Vibe also has a command line, used for the measurement:

```powershell
& "$env:LOCALAPPDATA\vibe\vibe-server.exe" transcribe -l he --beam-size 5 --gpu-device 1 `
  "$env:LOCALAPPDATA\github.com.thewh1teagle.vibe\ggml-model.bin" .\transcription\demo-meeting-he.wav
```

### The demo, and its quality

The demo audio is **invented**: a short IT team meeting I wrote for this test (backups, security updates, tasks), read aloud by the Windows Hebrew text-to-speech voice. No real meeting and no real person is in it. Listen: [`transcription/demo-meeting-he.wav`](transcription/demo-meeting-he.wav) (38.6 s).

<p align="center"><img src="docs/assets/transcript-card.png" alt="The invented script next to what Vibe wrote" width="100%"></p>

| | |
|---|---|
| RTX 4060 (Vulkan) | **2.9 s** for 38.6 s of audio · 9.9 s on the first run, including loading the model |
| Intel integrated GPU | 16.1 s |
| Word error rate against the script | **14.1 %** (numbers normalised: "מאה ועשרים" = "120") |
| Typical errors | A synthetic voice is harder than a person: "הגיבוי" became "הגיב", and the opening words of one sentence were dropped. Numbers were written as digits ("ב-8 בערב"). |

The script, the transcript and the audio are in [`transcription/`](transcription/); [`make-demo-audio.ps1`](transcription/make-demo-audio.ps1) recreates the audio from the script.

## Architecture

<p align="center"><img src="docs/showcase/architecture.png" alt="Hardware, runtimes, models and use" width="100%"></p>

## Technical parameters

| Parameter | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop, 8,188 MiB VRAM, driver 616.56 |
| CPU / RAM | Intel Core i9-14900HX, 24 cores / 32 threads · 32 GB |
| LLM runtime | Ollama 0.40.17, local API `127.0.0.1:11434` · LM Studio 0.4.29 |
| LLMs | `qwen3.5:9b` 9.0B Q4_K_M (5.22 GiB) · `qwen2.5-coder:7b` 7.6B Q4_K_M (4.43 GiB) · context 4,096 |
| Benchmark | 2 prompts × 3 runs × 2 models · temperature 0.2 · up to 300 tokens · seed 7 · streaming for time to first token |
| Speech runtime | Vibe 3.2.2 (whisper.cpp, Vulkan backend), GPU device 1 = RTX 4060 |
| Speech model | `ivrit-ai/whisper-large-v3-turbo-ggml`, 1,624,555,275 bytes |
| Transcription settings | `he` · beam 5 · best-of 5 · Silero VAD · 4-speaker diarization · RTL · DOCX export |
| Demo audio | 38.57 s, 16 kHz mono WAV, Windows `he-IL` text-to-speech |

## Engineering decisions

| # | Decision | Why | Trade-off |
|:-:|---|---|---|
| 01 | **Pick models that fit fully in VRAM** | A model split between GPU and CPU loses most of its speed. | No 14B+ models on this laptop. |
| 02 | **Q4_K_M quantization** | The best balance of size and quality for 8 GB. | Some loss of quality against full precision. |
| 03 | **One general model and one code model** | Each is smaller and better at its job than one bigger model would be. | Switching models costs a 4-8 s cold start. |
| 04 | **Transcribe on the GPU through Vulkan** | 5.5× faster than the integrated GPU on the same file, with the model already cached (2.9 s against 16.1 s). | Needs a dedicated GPU to be fast. |
| 05 | **Test transcription only on invented audio** | A real meeting is exactly the data this setup exists to protect. | A synthetic voice is not a perfect stand-in for people talking over each other. |

## Status

In daily use on my laptop. The numbers are re-measured when a runtime or a model is updated.

## Repository layout

```
bench/bench.py                       the benchmark (Ollama API + nvidia-smi)
bench/results-2026-12-03.jsonl       raw results, one line per run
transcription/script-he.txt          the invented meeting script
transcription/demo-meeting-he.wav    the script read by the Windows Hebrew voice
transcription/transcript-vibe-ivrit-ai.txt   what Vibe wrote
transcription/make-demo-audio.ps1    text-to-speech for the demo
docs/assets/                         charts
docs/showcase/                       hero and architecture images
index.html                           the live page (GitHub Pages)
```

## Privacy & scope

No computer names, user paths, people or organisations. The only audio is the invented demo.

---

<div align="center">

**Built by [Gal Asulin](https://github.com/galasulin), IT Manager**

</div>
