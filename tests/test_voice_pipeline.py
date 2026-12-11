import asyncio
import base64
import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import backend.final as final  # noqa: E402


class FakeDeepgramWS:
    def __init__(self, incoming_messages):
        self._incoming = asyncio.Queue()
        for msg in incoming_messages:
            self._incoming.put_nowait(msg)
        self.sent_binary = []
        self.sent_text = []
        self.closed = False

    async def send(self, data):
        if isinstance(data, (bytes, bytearray)):
            self.sent_binary.append(bytes(data))
        else:
            self.sent_text.append(data)

    async def close(self):
        self.closed = True
        await self._incoming.put(None)

    def push_message(self, obj):
        self._incoming.put_nowait(json.dumps(obj))

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self._incoming.get()
        if item is None:
            raise StopAsyncIteration
        return item


class FakeGroqStreamResponse:
    def __init__(self, sse_lines, delay_per_line=0.0):
        self.status_code = 200
        self._sse_lines = sse_lines
        self._delay = delay_per_line

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def aread(self):
        return b""

    async def aiter_lines(self):
        for line in self._sse_lines:
            if self._delay:
                await asyncio.sleep(self._delay)
            yield line


class FakeGroqClient:
    def __init__(self, sse_batches, delay_per_line=0.0):
        self._sse_batches = list(sse_batches)
        self._delay = delay_per_line
        self.recorded_payloads = []
        self.is_closed = False

    def stream(self, method, url, json=None, timeout=None):
        self.recorded_payloads.append(json)
        batch = self._sse_batches.pop(0) if self._sse_batches else ["data: [DONE]"]
        return FakeGroqStreamResponse(batch, delay_per_line=self._delay)


def _make_sse(tokens):
    lines = ["data: " + json.dumps({"choices": [{"delta": {"content": tok}}]}) for tok in tokens]
    lines.append("data: [DONE]")
    return lines


def test_rest_endpoints_and_clean_tts(monkeypatch):
    final.service_logs.clear()
    final.http_session_histories.clear()

    cleaned = final.clean_tts_text("<think>internal thought</think>Hello! 🚕 **Book** a cab?")
    assert cleaned == "Hello! Book a cab?"
    assert "🚕" not in cleaned
    assert "internal thought" not in cleaned

    async def fake_llm(messages):
        return {"text": "Sure, where would you like the cab?", "latency_ms": 125.4, "ttft_ms": 48.2}

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        return {"audio_base64": base64.b64encode(b"RIFFfakewav").decode("utf-8"), "latency_ms": 210.5}

    async def fake_stt(audio_bytes, content_type="audio/webm"):
        return {"transcript": "Book a cab", "language": "en", "confidence": 0.98, "latency_ms": 140.0}

    monkeypatch.setattr(final, "run_llm_async", fake_llm)
    monkeypatch.setattr(final, "run_tts_async", fake_tts)
    monkeypatch.setattr(final, "run_stt_async", fake_stt)

    with TestClient(final.app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200

        status_res = client.get("/api/status")
        assert status_res.status_code == 200
        assert "stt" in status_res.json()

        logs_empty = client.get("/api/logs")
        assert logs_empty.status_code == 200
        assert logs_empty.json()["stats"]["avg_latency_ms"] == 0.0

        chat_res = client.post("/api/concierge/chat", json={"text": "Book a cab", "session_id": "s1"})
        assert chat_res.status_code == 200
        body = chat_res.json()
        assert body["agent_reply"] == "Sure, where would you like the cab?"
        assert body["latency"]["stt_ms"] == 0.0
        assert body["latency"]["llm_ttft_ms"] == 48.2
        assert body["latency"]["tts_ms"] == 210.5
        assert body["latency"]["total_ms"] > 0.0

        tts_res = client.post("/api/tts/synthesize", json={"text": "Boarding gate 4"})
        assert tts_res.status_code == 200
        assert tts_res.json()["audio_base64"]

        stt_res = client.post("/api/stt/transcribe", files={"audio": ("test.webm", b"1234", "audio/webm")})
        assert stt_res.status_code == 200
        assert stt_res.json()["transcript"] == "Book a cab"

        assert client.get("/api/auth/config").status_code == 200

        logs_res = client.get("/api/logs")
        assert logs_res.status_code == 200
        assert logs_res.json()["stats"]["total_requests"] == 1


def test_ws_voice_streaming_multiturn_and_clause_splitting(monkeypatch):
    final.service_logs.clear()
    monkeypatch.setattr(final, "DEEPGRAM_API_KEY", "dg_test_key")

    captured_dg_urls = []
    fake_dg = FakeDeepgramWS([])

    async def fake_connect_dg(url):
        captured_dg_urls.append(url)
        return fake_dg

    fake_groq = FakeGroqClient([
        _make_sse(["<think>plan</think>Sure, I can help! ", "Where are you traveling? 🚕"]),
        _make_sse(["Got it. ", "Checking Delhi cabs now."]),
    ])

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        await asyncio.sleep(0.01)
        return {"audio_base64": base64.b64encode(f"WAV:{text}".encode()).decode(), "latency_ms": 12.3}

    monkeypatch.setattr(final, "_connect_deepgram_ws", fake_connect_dg)
    monkeypatch.setattr(final, "get_groq_client", lambda: fake_groq)
    monkeypatch.setattr(final, "run_tts_async", fake_tts)

    with TestClient(final.app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            assert len(captured_dg_urls) == 1
            assert captured_dg_urls[0] == (
                "wss://api.deepgram.com/v1/listen"
                "?model=nova-3&language=multi&smart_format=true"
                "&interim_results=true&endpointing=250&vad_events=true"
            )

            ws.send_bytes(b"\x01\x02\x03\x04")

            fake_dg.push_message({
                "type": "Results",
                "is_final": False,
                "speech_final": False,
                "channel": {"alternatives": [{"transcript": "Book a"}]},
            })
            assert ws.receive_json() == {"type": "transcript", "text": "Book a", "is_final": False}

            fake_dg.push_message({
                "type": "Results",
                "is_final": True,
                "speech_final": True,
                "channel": {"alternatives": [{"transcript": "Book a cab"}]},
            })
            assert ws.receive_json() == {"type": "transcript", "text": "Book a cab", "is_final": True}
            assert ws.receive_json()["type"] == "form_state"

            chunk0 = ws.receive_json()
            assert chunk0["type"] == "audio_chunk"
            assert chunk0["text"] == "Sure, I can help!"
            assert "🚕" not in chunk0["text"]
            assert chunk0["latency"]["stt_ms"] > 0
            assert chunk0["latency"]["tts_ms"] > 0
            assert chunk0["latency"]["total_ms"] > 0

            chunk1 = ws.receive_json()
            assert chunk1["type"] == "audio_chunk"
            assert chunk1["text"] == "Where are you traveling?"
            assert "🚕" not in chunk1["text"]

            assert ws.receive_json()["type"] == "turn_complete"

            ws.send_json({"type": "text_input", "text": "To Delhi Airport"})
            assert ws.receive_json()["type"] == "form_state"
            c2_0 = ws.receive_json()
            assert c2_0["type"] == "audio_chunk"
            assert c2_0["latency"]["stt_ms"] == 0.0
            assert ws.receive_json()["type"] == "audio_chunk"
            assert ws.receive_json()["type"] == "turn_complete"

    assert b"\x01\x02\x03\x04" in fake_dg.sent_binary

    second_msgs = fake_groq.recorded_payloads[1]["messages"]
    roles_and_contents = [(m["role"], m["content"]) for m in second_msgs]
    assert ("user", "Book a cab") in roles_and_contents
    assert ("assistant", "Sure, I can help! Where are you traveling?") in roles_and_contents
    assert roles_and_contents[-1] == ("user", "To Delhi Airport")
    assert len(final.service_logs) == 2


def test_ws_voice_barge_in_cancels_inflight_generation(monkeypatch):
    final.service_logs.clear()
    monkeypatch.setattr(final, "DEEPGRAM_API_KEY", "dg_test_key")

    fake_dg = FakeDeepgramWS([])

    async def fake_connect_dg(url):
        return fake_dg

    fake_groq = FakeGroqClient([
        _make_sse(["First sentence. ", "Second ", "slow ", "tokens ", "never ", "finish."]),
    ], delay_per_line=0.08)

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        await asyncio.sleep(0.05)
        return {"audio_base64": base64.b64encode(b"WAV").decode(), "latency_ms": 50.0}

    monkeypatch.setattr(final, "_connect_deepgram_ws", fake_connect_dg)
    monkeypatch.setattr(final, "get_groq_client", lambda: fake_groq)
    monkeypatch.setattr(final, "run_tts_async", fake_tts)

    with TestClient(final.app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            fake_dg.push_message({
                "type": "Results",
                "is_final": True,
                "speech_final": True,
                "channel": {"alternatives": [{"transcript": "Tell me about hotels"}]},
            })
            t_msg = ws.receive_json()
            assert t_msg["type"] == "transcript" and t_msg["is_final"] is True
            assert ws.receive_json()["type"] == "form_state"

            # Raw SpeechStarted and filler sound should NOT falsely trigger barge_in
            fake_dg.push_message({"type": "SpeechStarted"})
            fake_dg.push_message({
                "type": "Results",
                "is_final": False,
                "speech_final": False,
                "channel": {"alternatives": [{"transcript": "uh", "confidence": 0.9}]},
            })
            uh_ev = ws.receive_json()
            assert uh_ev == {"type": "transcript", "text": "uh", "is_final": False}

            # Real user speech triggers barge_in and cancels the in-flight generation
            fake_dg.push_message({
                "type": "Results",
                "is_final": False,
                "speech_final": False,
                "channel": {"alternatives": [{"transcript": "Cancel that", "confidence": 0.95}]},
            })

            events = []
            for _ in range(6):
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] == "barge_in":
                    break

            assert any(e["type"] == "barge_in" for e in events)


def test_ws_voice_interim_barge_in_and_multisegment_utterance(monkeypatch):
    final.service_logs.clear()
    monkeypatch.setattr(final, "DEEPGRAM_API_KEY", "dg_test_key")

    captured_dg_urls = []
    fake_dg = FakeDeepgramWS([])

    async def fake_connect_dg(url):
        captured_dg_urls.append(url)
        return fake_dg

    fake_groq = FakeGroqClient([_make_sse(["Hello there!"])])

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        return {"audio_base64": base64.b64encode(b"WAV").decode(), "latency_ms": 15.0}

    monkeypatch.setattr(final, "_connect_deepgram_ws", fake_connect_dg)
    monkeypatch.setattr(final, "get_groq_client", lambda: fake_groq)
    monkeypatch.setattr(final, "run_tts_async", fake_tts)

    with TestClient(final.app) as client:
        with client.websocket_connect("/ws/voice?encoding=linear16&sample_rate=16000&channels=1") as ws:
            assert "encoding=linear16&sample_rate=16000&channels=1" in captured_dg_urls[0]

            fake_dg.push_message({
                "type": "Results",
                "is_final": True,
                "speech_final": False,
                "channel": {"alternatives": [{"transcript": "Book a"}]},
            })
            assert ws.receive_json() == {"type": "transcript", "text": "Book a", "is_final": False}

            fake_dg.push_message({
                "type": "Results",
                "is_final": True,
                "speech_final": True,
                "channel": {"alternatives": [{"transcript": "cab"}]},
            })
            assert ws.receive_json() == {"type": "transcript", "text": "Book a cab", "is_final": True}
            assert ws.receive_json()["type"] == "form_state"

            assert ws.receive_json()["type"] == "audio_chunk"
            assert ws.receive_json()["type"] == "turn_complete"

            ws.send_json({"type": "playback_state", "playing": True})
            ws.send_bytes(b"\x00\x00")
            fake_dg.push_message({
                "type": "Results",
                "is_final": False,
                "speech_final": False,
                "channel": {"alternatives": [{"transcript": "Wait"}]},
            })
            barge_ev = ws.receive_json()
            assert barge_ev["type"] == "barge_in"
            assert isinstance(barge_ev["min_turn_seq"], int)
            assert ws.receive_json() == {"type": "transcript", "text": "Wait", "is_final": False}


def test_ws_voice_stt_ms_accuracy_and_total_ms(monkeypatch):
    import time as _time

    final.service_logs.clear()
    monkeypatch.setattr(final, "DEEPGRAM_API_KEY", "dg_test_key")

    fake_dg = FakeDeepgramWS([])

    async def fake_connect_dg(url):
        return fake_dg

    fake_groq = FakeGroqClient([_make_sse(["Sure, booking now."])])

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        await asyncio.sleep(0.02)
        return {"audio_base64": base64.b64encode(b"WAV").decode(), "latency_ms": 20.0}

    monkeypatch.setattr(final, "_connect_deepgram_ws", fake_connect_dg)
    monkeypatch.setattr(final, "get_groq_client", lambda: fake_groq)
    monkeypatch.setattr(final, "run_tts_async", fake_tts)

    with TestClient(final.app) as client:
        with client.websocket_connect("/ws/voice?encoding=linear16&sample_rate=16000&channels=1") as ws:
            # Stream 200ms of PCM16 (2 x 100ms chunks = 6400 bytes)
            ws.send_bytes(b"\x00" * 3200)
            _time.sleep(0.05)
            ws.send_bytes(b"\x00" * 3200)
            _time.sleep(0.08)

            # Deepgram reports utterance ended at 0.20s (start=0.05, duration=0.15)
            fake_dg.push_message({
                "type": "Results",
                "start": 0.05,
                "duration": 0.15,
                "is_final": True,
                "speech_final": True,
                "channel": {"alternatives": [{"transcript": "Book a cab."}]},
            })
            t_msg = ws.receive_json()
            assert t_msg == {"type": "transcript", "text": "Book a cab.", "is_final": True}
            assert ws.receive_json()["type"] == "form_state"

            chunk = ws.receive_json()
            done = ws.receive_json()

            # stt_ms must reflect the ~80ms+ since chunk 2 (cursor 0.20s) was sent, never 1.0ms
            assert chunk["latency"]["stt_ms"] >= 50.0
            assert done["latency"]["stt_ms"] == chunk["latency"]["stt_ms"]
            # total_ms must include stt_ms + post-STT LLM/TTS time
            assert done["latency"]["total_ms"] > done["latency"]["stt_ms"] + 15.0


def test_ws_interruption_preserves_state_discards_stale_tts_and_deduplicates_stt(monkeypatch):
    final.service_logs.clear()
    monkeypatch.setattr(final, "DEEPGRAM_API_KEY", "dg_test_key")

    fake_dg = FakeDeepgramWS([])

    async def fake_connect_dg(url):
        return fake_dg

    fake_groq = FakeGroqClient(
        [
            _make_sse(["Where are you ", "flying from?"]),
            _make_sse(["Got it, flying from Bangalore to Mumbai."]),
        ],
        delay_per_line=0.05,
    )

    tts_started = asyncio.Event()

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        tts_started.set()
        await asyncio.sleep(0.08)
        return {"audio_base64": base64.b64encode(f"WAV:{text}".encode()).decode(), "latency_ms": 80.0}

    monkeypatch.setattr(final, "_connect_deepgram_ws", fake_connect_dg)
    monkeypatch.setattr(final, "get_groq_client", lambda: fake_groq)
    monkeypatch.setattr(final, "run_tts_async", fake_tts)

    with TestClient(final.app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            # 1. Turn 1: "Book a flight to Mumbai"
            fake_dg.push_message({
                "type": "Results",
                "is_final": True,
                "speech_final": True,
                "channel": {"alternatives": [{"transcript": "Book a flight to Mumbai"}]},
            })
            assert ws.receive_json() == {"type": "transcript", "text": "Book a flight to Mumbai", "is_final": True}
            assert ws.receive_json()["type"] == "form_state"

            # 2. Duplicate STT final transcript within 2.5s must be deduplicated
            fake_dg.push_message({
                "type": "Results",
                "is_final": True,
                "speech_final": True,
                "channel": {"alternatives": [{"transcript": "Book a flight to Mumbai."}]},
            })

            # 3. Interrupt mid-turn with origin "Actually from Bangalore"
            fake_dg.push_message({
                "type": "Results",
                "is_final": False,
                "speech_final": False,
                "channel": {"alternatives": [{"transcript": "Actually from Bangalore"}]},
            })

            barge_ev = ws.receive_json()
            assert barge_ev["type"] == "barge_in"
            min_seq = barge_ev["min_turn_seq"]

            interim_ev = ws.receive_json()
            assert interim_ev == {"type": "transcript", "text": "Actually from Bangalore", "is_final": False}

            fake_dg.push_message({
                "type": "Results",
                "is_final": True,
                "speech_final": True,
                "channel": {"alternatives": [{"transcript": "Actually from Bangalore"}]},
            })
            final_ev = ws.receive_json()
            assert final_ev == {"type": "transcript", "text": "Actually from Bangalore", "is_final": True}
            assert ws.receive_json()["type"] == "form_state"

            chunk_ev = ws.receive_json()
            assert chunk_ev["type"] == "audio_chunk"
            assert chunk_ev["turn_seq"] >= min_seq
            done_ev = ws.receive_json()
            assert done_ev["type"] == "turn_complete"

    # Both destination="Mumbai" (from interrupted turn 1) and origin="Bangalore" (turn 2) are preserved in state
    second_sys_prompt = fake_groq.recorded_payloads[1]["messages"][0]["content"]
    assert "'destination': 'Mumbai'" in second_sys_prompt
    assert "'origin': 'Bangalore'" in second_sys_prompt
    # Duplicate transcript did not trigger a 3rd Groq call
    assert len(fake_groq.recorded_payloads) == 2
