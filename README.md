# Saarthi: Full-Duplex Multilingual Voice Concierge

A low-latency, full-duplex conversational voice assistant powered by **Deepgram Nova-3 Live Streaming STT**, **Groq Streaming LLM** (`qwen/qwen3.8-27b`), and **Rime Coda TTS** (`coda`) over a bidirectional WebSocket pipeline (`/ws/voice`).

**Live Demo:** https://rime-callforge.onrender.com

---

## Repository Structure

```text
Rime_CallForge/
├── api/
│   └── index.py               # Vercel serverless FastAPI adapter
├── backend/
│   ├── __init__.py
│   ├── config.py              # Environment config, voice profiles & prompt loader
│   ├── clients.py             # Async httpx pools, Deepgram/Groq/Rime wrappers
│   ├── text_utils.py          # Zero-emoji sanitizer, <think> stripper, clause splitter
│   ├── logs.py                # Service telemetry store & aggregate stats
│   └── final.py               # FastAPI app, /ws/voice pipeline & REST endpoints
├── frontend/
│   ├── index.html             # Multi-tab Concierge UI
│   ├── app.css                # Dark & light theme styles
│   └── app.js                 # AudioWorklet/WebM capture, WS client & gapless WAV queue
├── tests/
│   └── test_voice_pipeline.py # Unit & WebSocket integration tests
├── .env.example               # Environment variable template
├── preflight_check.py         # API connectivity diagnostic
├── requirements.txt           # Python runtime dependencies
├── system_prompt.txt          # Concierge persona & conciseness rules
└── vercel.json                # Vercel rewrite configuration
```

---

## Architecture Overview

### Interactive Pipeline Diagram (Mermaid)

```mermaid
flowchart TD
    subgraph Client ["Client Browser - Full-Duplex WebSocket Engine (frontend/app.js)"]
        A["Continuous Mic Stream (echoCancellation + noiseSuppression)"] --> B["60 FPS AnalyserNode Orb Waveform"]
        A --> C["AudioWorkletNode PCM16 16kHz (or MediaRecorder 100ms WebM)"]
        C -->|"Binary Audio Frames via WS"| D["/ws/voice"]
        T["Text Input & Quick Hints"] -->|"JSON text_input (or REST fallback)"| D

        K["Sequential Web Audio Queue (AudioBufferSourceNode)"] --> L["Gapless Clause-by-Clause Playback"]
        M["interruptAgentSpeech()"] -->|"Stops active sources & flushes queue"| K
    end

    subgraph Backend ["FastAPI Async Backend (backend/final.py)"]
        D -->|"Proxy Binary Stream"| DG["Deepgram Nova-3 Live WS (endpointing=250, vad_events=true)"]
        DG -->|"Interim Transcript"| UI["JSON transcript is_final=false -> Live Input Box"]
        DG -.->|"SpeechStarted / Interim while Agent Busy"| BI["Cancel Active asyncio.Task + Emit barge_in"]
        BI -->|"JSON barge_in"| M

        DG -->|"speech_final=true"| HIST["Per-Connection Conversation History + Language Detection"]
        HIST -->|"Hindi -> nadi | Spanish -> luz | English -> astra"| LLM["Groq Streaming LLM via httpx.AsyncClient"]
        LLM -->|"Strip think-tags & emojis + Split Sentence/Clause"| TTS["Rime Coda TTS via httpx.AsyncClient"]
        TTS -->|"Base64 WAV + Real Measured Latency"| CHUNK["JSON audio_chunk + Service Log Entry"]
        CHUNK --> K
    end

    style Client fill:#08090b,stroke:#10b981,stroke-width:2px,color:#fff
    style Backend fill:#0d1117,stroke:#3b82f6,stroke-width:2px,color:#fff
```

1. **Full-Duplex Audio Streaming (`/ws/voice`)**:
   - Browser captures microphone audio via `AudioWorkletNode` (16 kHz PCM16, with automatic `MediaRecorder` 100 ms WebM fallback) while rendering a 60 fps `AnalyserNode` waveform.
   - Binary audio frames proxy directly to Deepgram Nova-3 Live Streaming (`endpointing=250`, `vad_events=true`, `interim_results=true`, `language=multi`).
   - Interim and final transcripts stream back to the client (`{"type": "transcript", ...}`).
2. **Server-Side Barge-In**:
   - Deepgram `SpeechStarted` or non-empty interim speech while the agent is generating or speaking cancels the active LLM/TTS `asyncio.Task` and emits `{"type": "barge_in"}` to flush the client's Web Audio queue immediately.
3. **Clause-Level Streaming Synthesis**:
   - Groq tokens stream via `httpx.AsyncClient`, strip `<think>` blocks and emojis, split at sentence/clause boundaries, and synthesize immediately via Rime Coda (`astra` English, `nadi` Hindi, `luz` Spanish) into gapless sequential WAV chunks (`{"type": "audio_chunk", ...}`) with real measured `stt_ms`, `llm_ttft_ms`, `tts_ms`, and `total_ms`.
4. **REST Fallback & Supporting Tabs**:
   - Text input and Quick Hints route over `/ws/voice` when connected, or fall back cleanly to `POST /api/concierge/chat`.
   - Includes Voice Announcement TTS Studio (`/api/tts/synthesize`), Live Audio Transcriber (`/api/stt/transcribe`), Service Logs (`/api/logs`), and Google OAuth routes.

---

## Setup & Running Locally

### 1. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
```
Set `DEEPGRAM_API_KEY`, `GROQ_API_KEY`, and `RIME_API_KEY` in `.env`.

### 3. Run Preflight Check & Launch Server
```bash
python preflight_check.py
python backend/final.py
```
Open `http://localhost:8000` in Chrome or Edge and grant microphone permissions.

### 4. Run Automated Tests
```bash
pytest tests/ -v
```
