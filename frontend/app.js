/**
 * Saarthi - Full-Duplex Bidirectional WebSocket Voice AI Client
 * Deepgram Nova-3 Live Streaming STT, Groq Streaming LLM,
 * Rime Coda Sub-Clause TTS, Gapless WAV Playback & Instant Barge-In
 */

// Global Application State
const state = {
  activeTab: "live-concierge",
  selectedVoice: "astra",
  selectedLanguage: "en",
  micActive: false,
  agentAudioPlaying: false,
  ws: null,
  wsConnecting: false,
  chatTurns: [],
  activeAgentTurn: null,
  activePlaybackTurnSeq: null,
  minValidTurnSeq: 0,
  isDarkTheme: true,
  // Microphone Capture & 60fps Analyser
  mediaStream: null,
  audioContext: null,
  analyser: null,
  workletNode: null,
  silentGainNode: null,
  workletBlobUrl: null,
  mediaRecorder: null,
  // Gapless Sequential Web Audio Playback Queue
  playbackAudioContext: null,
  audioDecodeQueue: [],
  isDecodingAudio: false,
  activeAudioSources: [],
  nextAudioStartTime: 0,
  playbackGeneration: 0,
  activeFallbackAudio: null,
  // Live Booking Form Controller
  bookingForm: null,
  // Tab 3: Live Audio Transcriber
  transcriberRecording: false,
  transcriberRecorder: null,
  transcriberChunks: [],
};

// ============================================================================
// Initialization
// ============================================================================

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initBookingForm();
  initAuth();
  loadSystemStatus();
  setupVoiceSelector();
  fetchServiceLogs();
});

function initBookingForm() {
  const panel = document.getElementById("booking-form-panel");
  const workspace = document.getElementById("concierge-workspace");
  if (!panel || !window.BookingFormRender) return;
  const { BookingFormController } = window.BookingFormRender;
  state.bookingForm = new BookingFormController(panel, {
    lang: state.selectedLanguage,
    onEdit: (slot, value) => {
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify({ type: "slot_edit", slot, value }));
      }
    },
    onConfirm: () => {
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify({ type: "form_confirm" }));
      }
    },
    onCancel: () => {
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify({ type: "form_cancel" }));
      } else if (state.bookingForm) {
        state.bookingForm.clear();
      }
    },
    onVisibilityChange: (visible) => {
      if (workspace) {
        workspace.classList.toggle("form-visible", Boolean(visible));
      }
    },
  });
}

// ============================================================================
// System Status & Top Bar
// ============================================================================

async function loadSystemStatus() {
  try {
    const res = await fetch("/api/status");
    if (res.ok) {
      const data = await res.json();
      if (data.stt) {
        document.getElementById("stt-status-label").textContent = `STT: ${data.stt.name} (${data.stt.status})`;
      }
      if (data.llm) {
        document.getElementById("llm-status-label").textContent = `LLM: ${data.llm.name} (${data.llm.status})`;
      }
      if (data.tts) {
        document.getElementById("tts-status-label").textContent = `TTS: ${data.tts.name}`;
      }
    }
  } catch (err) {
    console.warn("Status fetch failed:", err);
  }
}

function setupVoiceSelector() {
  const sel = document.getElementById("header-voice-select");
  if (sel) {
    sel.value = state.selectedVoice;
  }
  updateLanguagePill(state.selectedVoice);
}

function getOrCreateSessionId() {
  try {
    const existing = sessionStorage.getItem("saarthi_sid");
    if (existing && /^[0-9a-f]{32}$/i.test(existing)) {
      return existing.toLowerCase();
    }
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    sessionStorage.setItem("saarthi_sid", hex);
    return hex;
  } catch (e) {
    if (!state._fallbackSid) {
      const bytes = new Uint8Array(16);
      crypto.getRandomValues(bytes);
      state._fallbackSid = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    }
    return state._fallbackSid;
  }
}

function getClientTimezone() {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || "Asia/Kolkata";
  } catch (e) {
    return "Asia/Kolkata";
  }
}

function onVoiceSelectionChanged(voiceId) {
  state.selectedVoice = voiceId;
  updateLanguagePill(voiceId);
  if (state.bookingForm) {
    const langKey = voiceId === "nadi" ? "hin" : voiceId === "luz" ? "spa" : "eng";
    state.bookingForm.setLanguage(langKey);
  }
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ type: "config", voice: voiceId, timezone: getClientTimezone() }));
  }
}

function updateLanguagePill(voiceId, languageKey = null) {
  const pillLabel = document.getElementById("active-language-label");
  if (!pillLabel) return;

  if (languageKey === "hin" || voiceId === "nadi") {
    pillLabel.textContent = "Hindi (nadi)";
  } else if (languageKey === "spa" || voiceId === "luz") {
    pillLabel.textContent = "Spanish (luz)";
  } else if (languageKey === "eng" || voiceId === "astra") {
    pillLabel.textContent = "English (astra)";
  } else {
    const map = {
      astra: "English (astra)",
      marsh: "English (marsh)",
      nadi: "Hindi (nadi)",
      luz: "Spanish (luz)",
      aurelie: "French (aurelie)",
      greta: "German (greta)",
    };
    pillLabel.textContent = map[voiceId] || `${voiceId}`;
  }
}

function applyDetectedLanguage(detectedLang, speaker) {
  if (detectedLang === "hin" || speaker === "nadi") {
    state.selectedVoice = "nadi";
    state.selectedLanguage = "hi";
    updateLanguagePill("nadi", "hin");
    if (state.bookingForm) state.bookingForm.setLanguage("hin");
  } else if (detectedLang === "spa" || speaker === "luz") {
    state.selectedVoice = "luz";
    state.selectedLanguage = "es";
    updateLanguagePill("luz", "spa");
    if (state.bookingForm) state.bookingForm.setLanguage("spa");
  } else if (detectedLang === "eng" || speaker === "astra" || speaker === "marsh") {
    state.selectedVoice = speaker === "marsh" ? "marsh" : "astra";
    state.selectedLanguage = "en";
    updateLanguagePill(state.selectedVoice, "eng");
    if (state.bookingForm) state.bookingForm.setLanguage("eng");
  }
  const sel = document.getElementById("header-voice-select");
  if (sel) {
    sel.value = state.selectedVoice;
  }
}

function applyTheme(isDark) {
  state.isDarkTheme = isDark;
  document.documentElement.classList.toggle("dark", isDark);
  document.documentElement.classList.toggle("light", !isDark);
  document.documentElement.setAttribute("data-theme", isDark ? "dark" : "light");
  try {
    localStorage.setItem("saarthi_theme", isDark ? "dark" : "light");
  } catch (e) {}

  const btn = document.getElementById("theme-toggle-btn");
  if (btn) {
    btn.title = isDark ? "Switch to Light Mode" : "Switch to Dark Mode";
    btn.innerHTML = isDark
      ? `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="4"/>
          <path d="M12 2v2"/>
          <path d="M12 20v2"/>
          <path d="m4.93 4.93 1.41 1.41"/>
          <path d="m17.66 17.66 1.41 1.41"/>
          <path d="M2 12h2"/>
          <path d="M20 12h2"/>
          <path d="m6.34 17.66-1.41 1.41"/>
          <path d="m19.07 4.93-1.41 1.41"/>
        </svg>`
      : `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>
        </svg>`;
  }
}

function initTheme() {
  let isDark = true;
  try {
    const saved = localStorage.getItem("saarthi_theme");
    if (saved === "light") {
      isDark = false;
    } else if (saved === "dark") {
      isDark = true;
    }
  } catch (e) {}
  applyTheme(isDark);
}

function toggleTheme() {
  applyTheme(!state.isDarkTheme);
}

// ============================================================================
// Tab Navigation
// ============================================================================

function switchTab(tabId) {
  state.activeTab = tabId;

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabId);
  });

  document.querySelectorAll(".tab-pane").forEach((pane) => {
    pane.classList.remove("active");
  });
  const target = document.getElementById(`tab-${tabId}`);
  if (target) {
    target.classList.add("active");
  }

  if (tabId === "service-logs") {
    fetchServiceLogs();
  }
}

// ============================================================================
// Full-Duplex Bidirectional WebSocket Voice Pipeline (/ws/voice)
// ============================================================================

const PCM16_WORKLET_CODE = `
class Pcm16CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._targetRate = 16000;
    this._chunkSize = 1600; // 100ms at 16kHz
    this._buffer = new Int16Array(this._chunkSize);
    this._offset = 0;
    this._resamplePos = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) return true;
    const channel = input[0];
    const ratio = sampleRate / this._targetRate;

    if (ratio <= 1.001 && ratio >= 0.999) {
      for (let i = 0; i < channel.length; i++) {
        const s = Math.max(-1, Math.min(1, channel[i]));
        this._buffer[this._offset++] = s < 0 ? s * 0x8000 : s * 0x7fff;
        if (this._offset >= this._chunkSize) {
          const out = this._buffer;
          this.port.postMessage(out.buffer, [out.buffer]);
          this._buffer = new Int16Array(this._chunkSize);
          this._offset = 0;
        }
      }
    } else {
      while (this._resamplePos < channel.length) {
        const idx = Math.floor(this._resamplePos);
        const frac = this._resamplePos - idx;
        const s0 = channel[idx];
        const s1 = idx + 1 < channel.length ? channel[idx + 1] : s0;
        const sample = Math.max(-1, Math.min(1, s0 + (s1 - s0) * frac));
        this._buffer[this._offset++] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
        if (this._offset >= this._chunkSize) {
          const out = this._buffer;
          this.port.postMessage(out.buffer, [out.buffer]);
          this._buffer = new Int16Array(this._chunkSize);
          this._offset = 0;
        }
        this._resamplePos += ratio;
      }
      this._resamplePos -= channel.length;
    }
    return true;
  }
}
registerProcessor("pcm16-capture-processor", Pcm16CaptureProcessor);
`;

function runAudioVisualizerLoop() {
  if (!state.micActive || !state.analyser) return;

  const dataArray = new Uint8Array(state.analyser.frequencyBinCount);
  state.analyser.getByteFrequencyData(dataArray);

  let sum = 0;
  for (let i = 0; i < dataArray.length; i++) {
    sum += dataArray[i];
  }
  const avg = sum / dataArray.length;
  const pct = Math.min(100, Math.round((avg / 128) * 100));

  const levelBar = document.getElementById("speech-level-bar");
  if (levelBar) {
    levelBar.style.width = `${pct}%`;
  }

  const waveBars = document.querySelectorAll(".wave-bar");
  if (waveBars.length > 0 && state.micActive) {
    waveBars.forEach((bar, idx) => {
      const factor = Math.sin((idx / (waveBars.length - 1)) * Math.PI);
      const h = Math.max(5, Math.round(5 + pct * 0.35 * factor));
      bar.style.height = `${h}px`;
      bar.style.borderRadius = h > 6 ? "9999px" : "50%";
    });
  }

  requestAnimationFrame(runAudioVisualizerLoop);
}

function sendPlaybackState(isPlaying) {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    try {
      state.ws.send(JSON.stringify({ type: "playback_state", playing: isPlaying }));
    } catch (e) {}
  }
}

function handleVoiceSocketMessage(rawData) {
  let data;
  try {
    data = JSON.parse(rawData);
  } catch (e) {
    return;
  }

  const statusText = document.getElementById("mic-status-text");
  const inputEl = document.getElementById("chat-text-input");

  switch (data.type) {
    case "transcript": {
      const text = (data.text || "").trim();
      if (!data.is_final) {
        if (inputEl && text) {
          inputEl.value = text;
        }
        if (statusText && state.micActive && !state.agentAudioPlaying) {
          statusText.textContent = "I'm listening...";
        }
      } else {
        if (inputEl) {
          inputEl.value = "";
        }
        if (text) {
          if (state.agentAudioPlaying || state.audioDecodeQueue.length > 0) {
            interruptAgentSpeech();
          }
          if (state.activePlaybackTurnSeq !== null) {
            state.minValidTurnSeq = Math.max(state.minValidTurnSeq, state.activePlaybackTurnSeq + 1);
          }
          state.activeAgentTurn = null;
          appendChatTurn("user", text);
          if (statusText && state.micActive) {
            statusText.textContent = "Synthesizing response...";
          }
        }
      }
      break;
    }

    case "barge_in": {
      if (typeof data.min_turn_seq === "number") {
        state.minValidTurnSeq = Math.max(state.minValidTurnSeq, data.min_turn_seq);
      } else if (state.activePlaybackTurnSeq !== null) {
        state.minValidTurnSeq = Math.max(state.minValidTurnSeq, state.activePlaybackTurnSeq + 1);
      }
      interruptAgentSpeech();
      state.activeAgentTurn = null;
      break;
    }

    case "audio_chunk": {
      // Discard stale TTS chunks from interrupted or superseded turns
      if (typeof data.turn_seq === "number" && data.turn_seq < state.minValidTurnSeq) {
        break;
      }
      if (typeof data.turn_seq === "number") {
        state.activePlaybackTurnSeq = data.turn_seq;
      }

      if (data.detected_language || data.speaker) {
        applyDetectedLanguage(data.detected_language, data.speaker);
      }

      const chunkText = (data.text || "").trim();
      if (chunkText) {
        upsertStreamingAgentTurn(data.turn_id, chunkText, data.latency, data.speaker);
      } else if (data.latency && state.activeAgentTurn) {
        updateTurnTelemetry(state.activeAgentTurn.telemetryEl, data.latency);
      }

      if (data.audio_base64) {
        enqueueAgentAudio(data.audio_base64);
      }
      break;
    }

    case "form_state": {
      if (state.bookingForm) {
        state.bookingForm.applyFormState(data, data.language || state.selectedLanguage);
      }
      break;
    }

    case "form_preview": {
      if (state.bookingForm && data.slots) {
        state.bookingForm.applyPreview(data.slots);
      }
      break;
    }

    case "form_error": {
      if (state.bookingForm) {
        state.bookingForm.applyFormError(data);
      }
      break;
    }

    case "form_clear": {
      if (state.bookingForm) {
        state.bookingForm.clear();
      }
      break;
    }

    case "turn_complete": {
      if (typeof data.turn_seq === "number" && data.turn_seq < state.minValidTurnSeq) {
        break;
      }
      if (data.detected_language || data.speaker) {
        applyDetectedLanguage(data.detected_language, data.speaker);
      }
      if (state.bookingForm && data.text) {
        const low = data.text.toLowerCase();
        if (low.includes("not connected") || data.text.includes("उपलब्ध नहीं") || low.includes("no está disponible")) {
          state.bookingForm.setCompletionNote(data.text);
        }
      }
      if (state.activeAgentTurn && data.latency) {
        updateTurnTelemetry(state.activeAgentTurn.telemetryEl, data.latency);
        const lastTurn = state.chatTurns[state.chatTurns.length - 1];
        if (lastTurn && lastTurn.role === "agent") {
          lastTurn.latency = data.latency;
        }
      } else if (!state.activeAgentTurn && data.text) {
        appendChatTurn("agent", data.text, data.latency, data.speaker);
      }
      state.activeAgentTurn = null;

      if (!state.agentAudioPlaying && state.audioDecodeQueue.length === 0 && statusText) {
        statusText.textContent = state.micActive ? "I'm listening..." : "How can I help you today?";
      }
      break;
    }

    case "error": {
      console.warn("[Voice WebSocket Error]:", data.message);
      if (statusText && state.micActive) {
        statusText.textContent = data.message || "Voice connection issue";
      }
      break;
    }

    default:
      break;
  }
}

async function toggleContinuousMic() {
  if (state.micActive) {
    stopContinuousMic();
  } else {
    await startContinuousMic();
  }
}

async function startContinuousMic() {
  if (state.micActive || state.wsConnecting) return;

  const micBtn = document.getElementById("big-mic-btn");
  const ring = document.getElementById("visualizer-ring");
  const statusText = document.getElementById("mic-status-text");
  const levelContainer = document.getElementById("speech-level-container");

  state.micActive = true;
  state.wsConnecting = true;

  if (micBtn) micBtn.classList.add("recording");
  if (ring) ring.classList.add("active");
  if (levelContainer) levelContainer.classList.add("visible");
  if (statusText) statusText.textContent = "Connecting voice stream...";

  try {
    // Prepare playback AudioContext on user gesture so queued WAV chunks play immediately
    ensurePlaybackAudioContext();

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    });

    if (!state.micActive) {
      stream.getTracks().forEach((t) => t.stop());
      state.wsConnecting = false;
      return;
    }
    state.mediaStream = stream;

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const captureCtx = new AudioCtx();
    if (captureCtx.state === "suspended") {
      await captureCtx.resume();
    }
    state.audioContext = captureCtx;

    const source = captureCtx.createMediaStreamSource(stream);
    const analyser = captureCtx.createAnalyser();
    analyser.fftSize = 256;
    source.connect(analyser);
    state.analyser = analyser;

    runAudioVisualizerLoop();

    // Prefer AudioWorkletNode (PCM16 @ 16kHz), fallback to MediaRecorder (100ms WebM)
    let useWorklet = false;
    if (captureCtx.audioWorklet && typeof AudioWorkletNode !== "undefined") {
      try {
        const blob = new Blob([PCM16_WORKLET_CODE], { type: "application/javascript" });
        state.workletBlobUrl = URL.createObjectURL(blob);
        await captureCtx.audioWorklet.addModule(state.workletBlobUrl);
        useWorklet = true;
      } catch (workletErr) {
        console.warn("AudioWorklet unavailable, falling back to MediaRecorder:", workletErr);
        useWorklet = false;
      }
    }

    if (!state.micActive) {
      stopContinuousMic();
      return;
    }

    const wsProtocol = location.protocol === "https:" ? "wss:" : "ws:";
    const params = new URLSearchParams({
      voice: state.selectedVoice,
      sid: getOrCreateSessionId(),
    });
    if (useWorklet) {
      params.set("encoding", "linear16");
      params.set("sample_rate", "16000");
      params.set("channels", "1");
    }
    const wsUrl = `${wsProtocol}//${location.host}/ws/voice?${params.toString()}`;

    const ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";
    state.ws = ws;

    ws.onopen = () => {
      state.wsConnecting = false;
      if (!state.micActive || state.ws !== ws) {
        try { ws.close(); } catch (e) {}
        return;
      }

      if (statusText) statusText.textContent = "I'm listening...";

      try {
        ws.send(JSON.stringify({ type: "config", voice: state.selectedVoice, timezone: getClientTimezone() }));
        ws.send(JSON.stringify({ type: "form_sync" }));
      } catch (e) {}

      if (useWorklet) {
        const workletNode = new AudioWorkletNode(captureCtx, "pcm16-capture-processor");
        const silentGain = captureCtx.createGain();
        silentGain.gain.value = 0;

        workletNode.port.onmessage = (event) => {
          if (state.micActive && state.ws === ws && ws.readyState === WebSocket.OPEN) {
            ws.send(event.data);
          }
        };

        source.connect(workletNode);
        workletNode.connect(silentGain);
        silentGain.connect(captureCtx.destination);

        state.workletNode = workletNode;
        state.silentGainNode = silentGain;
      } else {
        const mimeOptions = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
          ? { mimeType: "audio/webm;codecs=opus" }
          : { mimeType: "audio/webm" };
        const recorder = new MediaRecorder(stream, mimeOptions);
        recorder.ondataavailable = (e) => {
          if (e.data && e.data.size > 0 && state.micActive && state.ws === ws && ws.readyState === WebSocket.OPEN) {
            ws.send(e.data);
          }
        };
        recorder.start(100);
        state.mediaRecorder = recorder;
      }
    };

    ws.onmessage = (event) => {
      if (typeof event.data === "string") {
        handleVoiceSocketMessage(event.data);
      }
    };

    ws.onerror = (err) => {
      console.warn("WebSocket error:", err);
      state.wsConnecting = false;
    };

    ws.onclose = () => {
      state.wsConnecting = false;
      if (state.ws === ws) {
        state.ws = null;
      }
      if (state.micActive) {
        stopContinuousMic();
      }
    };
  } catch (err) {
    console.error("Failed to start continuous mic:", err);
    state.wsConnecting = false;
    stopContinuousMic();
    if (statusText) {
      statusText.textContent = "Microphone access required.";
    }
  }
}

function stopContinuousMic() {
  state.micActive = false;
  state.wsConnecting = false;

  if (state.mediaRecorder) {
    try {
      if (state.mediaRecorder.state !== "inactive") {
        state.mediaRecorder.stop();
      }
    } catch (e) {}
    state.mediaRecorder = null;
  }

  if (state.workletNode) {
    try {
      state.workletNode.port.onmessage = null;
      state.workletNode.disconnect();
    } catch (e) {}
    state.workletNode = null;
  }

  if (state.silentGainNode) {
    try { state.silentGainNode.disconnect(); } catch (e) {}
    state.silentGainNode = null;
  }

  if (state.workletBlobUrl) {
    try { URL.revokeObjectURL(state.workletBlobUrl); } catch (e) {}
    state.workletBlobUrl = null;
  }

  if (state.ws) {
    const wsToClose = state.ws;
    state.ws = null;
    try { wsToClose.close(); } catch (e) {}
  }

  if (state.mediaStream) {
    state.mediaStream.getTracks().forEach((t) => t.stop());
    state.mediaStream = null;
  }

  if (state.audioContext) {
    try { state.audioContext.close(); } catch (e) {}
    state.audioContext = null;
  }
  state.analyser = null;

  interruptAgentSpeech();

  const micBtn = document.getElementById("big-mic-btn");
  const ring = document.getElementById("visualizer-ring");
  const statusText = document.getElementById("mic-status-text");
  const levelContainer = document.getElementById("speech-level-container");

  if (micBtn) micBtn.classList.remove("recording", "speaking");
  if (ring) ring.classList.remove("active");
  if (levelContainer) levelContainer.classList.remove("visible");
  if (statusText) statusText.textContent = "How can I help you today?";

  const waveBars = document.querySelectorAll(".wave-bar");
  waveBars.forEach((bar) => {
    bar.style.height = "5px";
    bar.style.borderRadius = "50%";
  });
}

// ============================================================================
// Sequential Gapless Audio Playback Queue & Instant Barge-In
// ============================================================================

function ensurePlaybackAudioContext() {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!state.playbackAudioContext || state.playbackAudioContext.state === "closed") {
    state.playbackAudioContext = new AudioCtx();
  }
  if (state.playbackAudioContext.state === "suspended") {
    state.playbackAudioContext.resume().catch(() => {});
  }
  return state.playbackAudioContext;
}

function base64ToArrayBuffer(base64) {
  const binaryString = atob(base64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes.buffer;
}

function enqueueAgentAudio(base64Audio) {
  if (!base64Audio) return;
  try {
    const arrayBuffer = base64ToArrayBuffer(base64Audio);
    state.audioDecodeQueue.push({
      arrayBuffer,
      base64Audio,
      gen: state.playbackGeneration,
    });
    processAudioQueue();
  } catch (err) {
    console.warn("Failed to queue audio chunk:", err);
  }
}

async function processAudioQueue() {
  if (state.isDecodingAudio) return;
  state.isDecodingAudio = true;

  try {
    while (state.audioDecodeQueue.length > 0) {
      const item = state.audioDecodeQueue.shift();
      if (!item || item.gen !== state.playbackGeneration) {
        continue;
      }

      try {
        const ctx = ensurePlaybackAudioContext();
        if (ctx.state === "suspended") {
          await ctx.resume();
        }
        const audioBuffer = await ctx.decodeAudioData(item.arrayBuffer);

        if (item.gen !== state.playbackGeneration) {
          continue;
        }

        const source = ctx.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(ctx.destination);

        const now = ctx.currentTime;
        const startAt = Math.max(now + 0.005, state.nextAudioStartTime);
        state.nextAudioStartTime = startAt + audioBuffer.duration;

        state.activeAudioSources.push(source);

        if (!state.agentAudioPlaying) {
          state.agentAudioPlaying = true;
          sendPlaybackState(true);
          const micBtn = document.getElementById("big-mic-btn");
          if (micBtn) micBtn.classList.add("speaking");
          const statusText = document.getElementById("mic-status-text");
          if (statusText) statusText.textContent = "Speaking...";
        }

        source.onended = () => {
          state.activeAudioSources = state.activeAudioSources.filter((s) => s !== source);
          if (
            item.gen === state.playbackGeneration &&
            state.activeAudioSources.length === 0 &&
            state.audioDecodeQueue.length === 0 &&
            !state.isDecodingAudio
          ) {
            onPlaybackQueueDrained();
          }
        };

        source.start(startAt);
      } catch (decodeErr) {
        console.warn("Web Audio decode error, using fallback Audio element:", decodeErr);
        if (item.gen === state.playbackGeneration) {
          await playFallbackAudioElement(item.base64Audio, item.gen);
        }
      }
    }
  } finally {
    state.isDecodingAudio = false;
    if (state.activeAudioSources.length === 0 && state.audioDecodeQueue.length === 0 && !state.activeFallbackAudio) {
      onPlaybackQueueDrained();
    }
  }
}

function playFallbackAudioElement(base64Audio, gen) {
  return new Promise((resolve) => {
    if (gen !== state.playbackGeneration) {
      resolve();
      return;
    }
    const audio = new Audio("data:audio/wav;base64," + base64Audio);
    state.activeFallbackAudio = audio;
    if (!state.agentAudioPlaying) {
      state.agentAudioPlaying = true;
      sendPlaybackState(true);
      const micBtn = document.getElementById("big-mic-btn");
      if (micBtn) micBtn.classList.add("speaking");
      const statusText = document.getElementById("mic-status-text");
      if (statusText) statusText.textContent = "Speaking...";
    }
    const finish = () => {
      if (state.activeFallbackAudio === audio) {
        state.activeFallbackAudio = null;
      }
      resolve();
    };
    audio.onended = finish;
    audio.onerror = finish;
    audio.play().catch(finish);
  });
}

function onPlaybackQueueDrained() {
  state.agentAudioPlaying = false;
  state.nextAudioStartTime = 0;
  sendPlaybackState(false);

  const micBtn = document.getElementById("big-mic-btn");
  if (micBtn) micBtn.classList.remove("speaking");

  const statusText = document.getElementById("mic-status-text");
  if (statusText) {
    statusText.textContent = state.micActive ? "I'm listening..." : "How can I help you today?";
  }
}

function interruptAgentSpeech() {
  state.playbackGeneration += 1;
  state.audioDecodeQueue = [];
  state.nextAudioStartTime = 0;

  for (const source of state.activeAudioSources) {
    try {
      source.onended = null;
      source.stop(0);
      source.disconnect();
    } catch (e) {}
  }
  state.activeAudioSources = [];

  if (state.activeFallbackAudio) {
    try {
      state.activeFallbackAudio.pause();
      state.activeFallbackAudio.currentTime = 0;
    } catch (e) {}
    state.activeFallbackAudio = null;
  }

  const wasPlaying = state.agentAudioPlaying;
  state.agentAudioPlaying = false;
  if (wasPlaying) {
    sendPlaybackState(false);
  }

  const micBtn = document.getElementById("big-mic-btn");
  if (micBtn) {
    micBtn.classList.remove("speaking");
    if (state.micActive) {
      micBtn.classList.add("recording");
    }
  }

  const statusText = document.getElementById("mic-status-text");
  if (statusText) {
    statusText.textContent = state.micActive ? "Interrupted. Listening to you..." : "How can I help you today?";
  }
}

// ============================================================================
// Text Input & Quick Service Hints (WebSocket primary, REST fallback)
// ============================================================================

async function sendConciergeMessage(rawText) {
  const text = (rawText || "").trim();
  if (!text) return;

  ensurePlaybackAudioContext();

  const inputEl = document.getElementById("chat-text-input");
  if (inputEl) inputEl.value = "";

  if (state.agentAudioPlaying) {
    interruptAgentSpeech();
  }

  if (state.activePlaybackTurnSeq !== null) {
    state.minValidTurnSeq = Math.max(state.minValidTurnSeq, state.activePlaybackTurnSeq + 1);
  }
  state.activeAgentTurn = null;
  appendChatTurn("user", text);

  const statusText = document.getElementById("mic-status-text");
  if (statusText) statusText.textContent = "Synthesizing response...";

  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(
      JSON.stringify({
        type: "text_input",
        text: text,
        voice: state.selectedVoice,
        language: state.selectedLanguage,
      })
    );
    return;
  }

  // Fallback to REST /api/concierge/chat when mic WebSocket is closed
  try {
    const response = await fetch("/api/concierge/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: text,
        voice: state.selectedVoice,
        language: state.selectedLanguage,
        session_id: getOrCreateSessionId(),
      }),
    });

    const data = await response.json();
    if (response.ok && data.agent_reply) {
      if (data.detected_language || data.speaker) {
        applyDetectedLanguage(data.detected_language, data.speaker);
      }
      if (state.bookingForm) {
        if (data.form_state) {
          state.bookingForm.applyFormState(data.form_state, data.detected_language || state.selectedLanguage);
        }
      }
      appendChatTurn("agent", data.agent_reply, data.latency, data.speaker);
      if (data.audio_base64) {
        enqueueAgentAudio(data.audio_base64);
      } else if (statusText) {
        statusText.textContent = "How can I help you today?";
      }
    } else if (statusText) {
      statusText.textContent = "How can I help you today?";
    }
  } catch (err) {
    console.error("Text chat error:", err);
    if (statusText) {
      statusText.textContent = "How can I help you today?";
    }
  }
}

async function handleTextSubmit(e) {
  if (e) e.preventDefault();
  const inputEl = document.getElementById("chat-text-input");
  const text = inputEl ? inputEl.value.trim() : "";
  if (!text) return false;
  await sendConciergeMessage(text);
  return false;
}

async function executeQuickHint(hintText) {
  if (!hintText) return;

  if (state.activeTab !== "live-concierge") {
    switchTab("live-concierge");
  }

  await sendConciergeMessage(hintText);
}

// ============================================================================
// Chat Stream & Telemetry Rendering
// ============================================================================

function formatTelemetryParts(latency, telemetryEl) {
  telemetryEl.innerHTML = "";
  if (!latency) return;

  const latencyBadge = document.createElement("span");
  latencyBadge.className = "latency-badge";
  const totalVal = latency.total_ms !== undefined && latency.total_ms !== null ? latency.total_ms : 0;
  latencyBadge.textContent = `Latency: ${totalVal}ms`;
  telemetryEl.appendChild(latencyBadge);

  const breakdown = document.createElement("span");
  breakdown.className = "sub-latency-item";
  const parts = [];
  if (latency.stt_ms !== undefined && latency.stt_ms !== null) {
    parts.push(`STT: ${latency.stt_ms}ms`);
  }
  if (latency.llm_ttft_ms !== undefined && latency.llm_ttft_ms !== null) {
    parts.push(`LLM TTFT: ${latency.llm_ttft_ms}ms`);
  } else if (latency.llm_ms !== undefined && latency.llm_ms !== null) {
    parts.push(`LLM: ${latency.llm_ms}ms`);
  }
  if (latency.tts_ms !== undefined && latency.tts_ms !== null) {
    parts.push(`TTS: ${latency.tts_ms}ms`);
  }
  breakdown.textContent = parts.length > 0 ? `(${parts.join(" | ")})` : "";
  telemetryEl.appendChild(breakdown);
}

function updateTurnTelemetry(telemetryEl, latency) {
  if (!telemetryEl || !latency) return;
  formatTelemetryParts(latency, telemetryEl);
}

function upsertStreamingAgentTurn(turnId, clauseText, latency = null, speaker = null) {
  const stream = document.getElementById("chat-stream");
  if (!state.activeAgentTurn || (turnId && state.activeAgentTurn.turnId !== turnId)) {
    const entry = appendChatTurn("agent", clauseText, latency, speaker);
    state.activeAgentTurn = {
      turnId: turnId || `turn_${Date.now()}`,
      turnDiv: entry.turnDiv,
      bubble: entry.bubble,
      telemetryEl: entry.telemetryEl,
      textParts: [clauseText],
    };
    return;
  }

  state.activeAgentTurn.textParts.push(clauseText);
  const fullText = state.activeAgentTurn.textParts.join(" ");
  state.activeAgentTurn.bubble.textContent = fullText;

  if (latency && state.activeAgentTurn.telemetryEl) {
    updateTurnTelemetry(state.activeAgentTurn.telemetryEl, latency);
  }

  const lastTurn = state.chatTurns[state.chatTurns.length - 1];
  if (lastTurn && lastTurn.role === "agent") {
    lastTurn.text = fullText;
    if (latency) lastTurn.latency = latency;
  }

  if (stream) {
    stream.scrollTop = stream.scrollHeight;
  }
}

function appendChatTurn(role, text, latency = null, speaker = null) {
  const stream = document.getElementById("chat-stream");
  const turnDiv = document.createElement("div");
  turnDiv.className = `chat-turn ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "turn-bubble";
  bubble.textContent = text;
  turnDiv.appendChild(bubble);

  let telemetryEl = null;
  if (role === "agent") {
    telemetryEl = document.createElement("div");
    telemetryEl.className = "turn-telemetry";
    if (latency) {
      formatTelemetryParts(latency, telemetryEl);
    }
    turnDiv.appendChild(telemetryEl);
  }

  stream.appendChild(turnDiv);
  stream.scrollTop = stream.scrollHeight;

  state.chatTurns.push({ role, text, latency, timestamp: new Date().toISOString() });
  updateTurnCounter();

  return { turnDiv, bubble, telemetryEl };
}

function updateTurnCounter() {
  const counter = document.getElementById("turn-counter");
  if (counter) {
    counter.textContent = `${state.chatTurns.length} turns`;
  }
}

function clearConciergeChat() {
  const stream = document.getElementById("chat-stream");
  if (stream) stream.innerHTML = "";
  state.chatTurns = [];
  state.activeAgentTurn = null;
  updateTurnCounter();
  if (state.bookingForm) {
    state.bookingForm.clear();
  }
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    try {
      state.ws.send(JSON.stringify({ type: "clear_history" }));
    } catch (e) {}
  }
}

// ============================================================================
// TAB 2: Voice Announcement TTS Studio
// ============================================================================

const ANNOUNCEMENT_PRESETS = {
  flight: "Attention passengers on Flight SG 402 to Mumbai. Boarding is now commencing at Gate number 14. Please keep your boarding passes ready.",
  taxi: "Your Apex executive cab has arrived at Terminal 3, Pillar number 7. Vehicle registration number is DL 01 AB 4921.",
  hotel: "Welcome to The Grand Apex Resort. Your presidential suite on the ninth floor is prepared for check-in. Our concierge team is at your service.",
  hindi: "यात्रीगण कृपया ध्यान दें। गाड़ी संख्या 12004 नई दिल्ली से लखनऊ जाने वाली शताब्दी एक्सप्रेस प्लेटफार्म संख्या 4 पर आ रही है।",
};

function loadAnnouncementPreset(key) {
  const text = ANNOUNCEMENT_PRESETS[key];
  if (text) {
    document.getElementById("announcement-text").value = text;
    if (key === "hindi") {
      document.getElementById("announcement-voice").value = "nadi";
    }
  }
}

async function synthesizeAnnouncement() {
  const text = document.getElementById("announcement-text").value.trim();
  const voice = document.getElementById("announcement-voice").value;
  const model = document.getElementById("announcement-model").value;
  const speed = parseFloat(document.getElementById("announcement-speed").value);
  const btn = document.getElementById("btn-synthesize-tts");

  if (!text) {
    alert("Please enter announcement script.");
    return;
  }

  btn.disabled = true;

  try {
    const res = await fetch("/api/tts/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: text,
        speaker: voice,
        model: model,
        speed_alpha: speed,
      }),
    });

    const data = await res.json();
    if (res.ok && data.audio_base64) {
      const resultCard = document.getElementById("announcement-result-card");
      resultCard.classList.remove("hidden");

      const badge = document.getElementById("announcement-latency-badge");
      badge.textContent = `Latency: ${data.latency_ms}ms (Total: ${data.total_ms}ms)`;

      const player = document.getElementById("announcement-audio-player");
      const audioUrl = "data:audio/wav;base64," + data.audio_base64;
      player.src = audioUrl;
      player.play().catch(() => {});

      const dlLink = document.getElementById("download-announcement-link");
      dlLink.href = audioUrl;
    } else {
      alert("TTS synthesis error: " + (data.detail || "Check Rime API key."));
    }
  } catch (err) {
    console.error("Synthesize error:", err);
    alert("Error connecting to TTS synthesis endpoint.");
  } finally {
    btn.disabled = false;
  }
}

// ============================================================================
// TAB 3: Live Audio Transcriber
// ============================================================================

async function toggleDedicatedTranscriber() {
  if (state.transcriberRecording) {
    stopDedicatedTranscriber();
  } else {
    await startDedicatedTranscriber();
  }
}

async function startDedicatedTranscriber() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.transcriberChunks = [];

    const options = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? { mimeType: "audio/webm;codecs=opus" }
      : { mimeType: "audio/webm" };

    state.transcriberRecorder = new MediaRecorder(stream, options);

    state.transcriberRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) {
        state.transcriberChunks.push(e.data);
      }
    };

    state.transcriberRecorder.onstop = async () => {
      if (state.transcriberChunks.length > 0) {
        const blob = new Blob(state.transcriberChunks, { type: "audio/webm" });
        await sendToTranscriber(blob);
      }
      stream.getTracks().forEach((t) => t.stop());
    };

    state.transcriberRecorder.start(100);
    state.transcriberRecording = true;

    document.getElementById("transcriber-btn-label").textContent = "Stop & Transcribe";
    document.getElementById("btn-toggle-transcriber").classList.add("danger");
    document.getElementById("transcriber-empty-hint").textContent = "Recording audio stream... Speak clearly.";
  } catch (err) {
    console.error("Transcriber start error:", err);
    alert("Microphone permission denied.");
  }
}

function stopDedicatedTranscriber() {
  if (state.transcriberRecorder && state.transcriberRecorder.state !== "inactive") {
    state.transcriberRecorder.stop();
  }
  state.transcriberRecording = false;
  document.getElementById("transcriber-btn-label").textContent = "Start Live Recording";
  document.getElementById("btn-toggle-transcriber").classList.remove("danger");
}

async function sendToTranscriber(blob) {
  const formData = new FormData();
  formData.append("audio", blob, "transcribe.webm");
  formData.append("language", "multi");

  try {
    const res = await fetch("/api/stt/transcribe", {
      method: "POST",
      body: formData,
    });

    const data = await res.json();
    if (res.ok) {
      document.getElementById("stt-detected-lang").textContent = data.language || "Unknown";
      document.getElementById("stt-last-latency").textContent = `${data.latency_ms || 0} ms`;
      document.getElementById("stt-confidence").textContent = data.confidence ? `${Math.round(data.confidence * 100)}%` : "--";

      const words = (data.transcript || "").trim().split(/\s+/).filter(Boolean);
      document.getElementById("stt-word-count").textContent = `${words.length} words`;

      const contentBox = document.getElementById("transcription-text-content");
      const hint = document.getElementById("transcriber-empty-hint");
      if (data.transcript) {
        hint.style.display = "none";
        contentBox.textContent += (contentBox.textContent ? "\n" : "") + data.transcript;
      } else {
        hint.textContent = "No audible speech recognized. Please try again.";
        hint.style.display = "block";
      }
    }
  } catch (err) {
    console.error("Transcription error:", err);
  }
}

function copyTranscriptionText() {
  const text = document.getElementById("transcription-text-content").textContent;
  if (!text) return;
  navigator.clipboard.writeText(text);
  alert("Transcript copied to clipboard.");
}

function clearTranscriptionText() {
  document.getElementById("transcription-text-content").textContent = "";
  document.getElementById("transcriber-empty-hint").style.display = "block";
  document.getElementById("transcriber-empty-hint").textContent =
    "Start speaking with the microphone or click below to start a dedicated transcription capture session.";
  document.getElementById("stt-word-count").textContent = "0 words";
}

// ============================================================================
// TAB 4: Service Logs & History
// ============================================================================

let currentFilter = "all";

function filterLogs(filterType) {
  currentFilter = filterType;
  document.querySelectorAll(".btn-filter").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.filter === filterType);
  });
  fetchServiceLogs();
}

async function fetchServiceLogs() {
  try {
    const url = currentFilter === "all" ? "/api/logs" : `/api/logs?filter_type=${encodeURIComponent(currentFilter)}`;
    const res = await fetch(url);
    if (!res.ok) return;

    const data = await res.json();

    if (data.stats) {
      document.getElementById("stat-total-requests").textContent = data.stats.total_requests;
      document.getElementById("stat-avg-latency").textContent = `${data.stats.avg_latency_ms} ms`;
      document.getElementById("stat-avg-stt").textContent = `${data.stats.avg_stt_ms} ms`;
      document.getElementById("stat-avg-llm").textContent = `${data.stats.avg_llm_ms} ms`;
      document.getElementById("stat-avg-tts").textContent = `${data.stats.avg_tts_ms} ms`;
    }

    const tbody = document.getElementById("logs-table-body");
    if (!data.logs || data.logs.length === 0) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-table-msg">No service interactions logged yet.</td></tr>`;
      return;
    }

    tbody.innerHTML = data.logs
      .map((log) => {
        const b = log.latency_breakdown || {};
        const breakdownStr = `STT: ${b.stt_ms || 0}ms | LLM: ${b.llm_ms || 0}ms | TTS: ${b.tts_ms || 0}ms`;

        return `
        <tr>
          <td><span style="font-family: monospace; font-size: 0.78rem; color: var(--text-muted);">${log.timestamp}</span></td>
          <td><span class="status-tag" style="background: rgba(255,255,255,0.06);">${log.type}</span></td>
          <td style="max-width: 220px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="${escapeHtml(log.input)}">${escapeHtml(log.input)}</td>
          <td style="max-width: 260px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="${escapeHtml(log.output)}">${escapeHtml(log.output)}</td>
          <td><span class="latency-badge">${log.latency_ms} ms</span></td>
          <td><span style="font-size: 0.76rem; font-family: monospace; color: var(--text-secondary);">${breakdownStr}</span></td>
          <td><span class="status-tag success">${log.status}</span></td>
        </tr>
      `;
      })
      .join("");
  } catch (err) {
    console.error("Error fetching logs:", err);
  }
}

async function clearAllLogs() {
  if (!confirm("Are you sure you want to clear all service history?")) return;
  try {
    await fetch("/api/logs", { method: "DELETE" });
    fetchServiceLogs();
  } catch (err) {
    console.error("Error clearing logs:", err);
  }
}

function escapeHtml(str) {
  if (!str) return "";
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

// ============================================================================
// Google Authentication Module (Left Bottom Corner)
// ============================================================================

const authState = {
  user: null,
  isAuthenticating: false,
  error: null,
  tokenClient: null,
  googleClientId: "1072307292104-qus3oc2qtdtpg170emovenopnkei6ccb.apps.googleusercontent.com",
};

async function initAuth() {
  try {
    const saved = localStorage.getItem("voice_ai_user");
    if (saved) {
      const parsed = JSON.parse(saved);
      if (parsed && parsed.email && parsed.email !== "alex.dev@gmail.com") {
        authState.user = parsed;
      }
    }
  } catch (e) {
    console.warn("Failed reading saved user session:", e);
  }

  try {
    const params = new URLSearchParams(window.location.search);
    const authData = params.get("auth_data");
    if (authData) {
      const jsonStr = decodeURIComponent(escape(atob(authData.replace(/-/g, "+").replace(/_/g, "/"))));
      const profile = JSON.parse(jsonStr);
      if (profile && profile.email) {
        authState.user = profile;
        localStorage.setItem("voice_ai_user", JSON.stringify(profile));
      }
      window.history.replaceState({}, document.title, window.location.pathname);
    }

    const errorMsg = params.get("auth_error");
    if (errorMsg) {
      authState.error = decodeURIComponent(errorMsg);
      window.history.replaceState({}, document.title, window.location.pathname);
    }
  } catch (e) {
    console.error("Failed processing OAuth redirect query:", e);
    authState.error = "Could not process login redirect.";
  }

  renderAuthState();
  await fetchAuthConfig();
}

async function fetchAuthConfig() {
  try {
    const res = await fetch("/api/auth/config");
    if (res.ok) {
      const data = await res.json();
      if (data && data.google_client_id) {
        authState.googleClientId = data.google_client_id;
        initGoogleIdentity();
      }
    }
  } catch (err) {
    console.warn("Failed loading Google Client ID from .env:", err);
  }
}

function initGoogleIdentity() {
  if (!authState.googleClientId) return;
  if (window.google && window.google.accounts && window.google.accounts.oauth2) {
    try {
      authState.tokenClient = window.google.accounts.oauth2.initTokenClient({
        client_id: authState.googleClientId,
        scope: "openid email profile",
        callback: async (tokenResponse) => {
          if (tokenResponse.error) {
            console.warn("Google popup error:", tokenResponse.error);
            authState.isAuthenticating = false;
            authState.error =
              tokenResponse.error === "access_denied"
                ? "Google Sign-In was cancelled."
                : "Google Sign-In failed: " + tokenResponse.error;
            renderAuthState();
            return;
          }

          if (tokenResponse.access_token) {
            try {
              const res = await fetch("https://www.googleapis.com/oauth2/v3/userinfo", {
                headers: { Authorization: `Bearer ${tokenResponse.access_token}` },
              });
              const data = await res.json();
              const profile = {
                name: data.name || (data.email ? data.email.split("@")[0] : "User"),
                email: data.email,
                picture: data.picture,
                id: data.sub,
                provider: "google",
              };
              authState.user = profile;
              localStorage.setItem("voice_ai_user", JSON.stringify(profile));
              authState.error = null;
            } catch (err) {
              console.error("Failed fetching Google profile:", err);
              authState.error = "Could not fetch Google profile details.";
            } finally {
              authState.isAuthenticating = false;
              renderAuthState();
            }
          }
        },
        error_callback: (error) => {
          console.warn("Google Identity error:", error);
          authState.isAuthenticating = false;
          if (error && error.type === "popup_failed_to_open") {
            authState.error = "Popup blocked by browser. Please allow popups or use fallback.";
          } else if (error && error.type === "popup_closed") {
            authState.error = "Sign-in popup was closed.";
          } else {
            authState.error = `Google Sign-in: ${error?.message || error?.type || "Connection failed"}`;
          }
          renderAuthState();
        },
      });
    } catch (e) {
      console.warn("Google Identity Services client error:", e);
    }
  } else {
    setTimeout(initGoogleIdentity, 300);
  }
}

function triggerGoogleSignIn() {
  authState.error = null;
  authState.isAuthenticating = true;
  renderAuthState();

  if (authState.tokenClient) {
    try {
      authState.tokenClient.requestAccessToken({ prompt: "select_account" });
      setTimeout(() => {
        if (authState.isAuthenticating) {
          authState.isAuthenticating = false;
          renderAuthState();
        }
      }, 7000);
      return;
    } catch (err) {
      console.warn("Token client request failed, falling back to server redirect:", err);
    }
  }

  window.location.href = "/api/auth/google/login";
}

function signInAsGuest() {
  const guestUser = {
    name: "Guest User",
    email: "guest@rime.internal",
    picture: null,
    provider: "guest",
  };
  authState.user = guestUser;
  authState.error = null;
  authState.isAuthenticating = false;
  localStorage.setItem("voice_ai_user", JSON.stringify(guestUser));
  renderAuthState();
}

function signOutUser() {
  authState.user = null;
  authState.error = null;
  authState.isAuthenticating = false;
  localStorage.removeItem("voice_ai_user");
  renderAuthState();
}

function dismissAuthError() {
  authState.error = null;
  const banner = document.getElementById("auth-error-banner");
  if (banner) banner.style.display = "none";
}

function renderAuthState() {
  const loggedOutBox = document.getElementById("auth-logged-out");
  const loggedInBox = document.getElementById("auth-logged-in");
  const errorBanner = document.getElementById("auth-error-banner");
  const errorText = document.getElementById("auth-error-text");
  const googleBtnText = document.getElementById("google-btn-text");
  const googleBtn = document.getElementById("btn-google-signin");

  if (errorBanner && errorText) {
    if (authState.error) {
      errorText.textContent = authState.error;
      errorBanner.style.display = "flex";
    } else {
      errorBanner.style.display = "none";
    }
  }

  if (googleBtn && googleBtnText) {
    googleBtn.disabled = authState.isAuthenticating;
    googleBtnText.textContent = authState.isAuthenticating ? "Connecting..." : "Sign in with Google";
  }

  if (authState.user) {
    if (loggedOutBox) loggedOutBox.style.display = "none";
    if (loggedInBox) loggedInBox.style.display = "flex";

    const nameEl = document.getElementById("user-display-name");
    const emailEl = document.getElementById("user-email-label");
    const avatarImg = document.getElementById("user-avatar-img");
    const avatarFallback = document.getElementById("user-avatar-fallback");

    const displayName = authState.user.name || (authState.user.email ? authState.user.email.split("@")[0] : "User");
    const email = authState.user.email || "";
    const initial = displayName.charAt(0).toUpperCase();

    if (nameEl) nameEl.textContent = displayName;
    if (emailEl) emailEl.textContent = email;

    if (authState.user.picture && avatarImg) {
      avatarImg.src = authState.user.picture;
      avatarImg.style.display = "block";
      if (avatarFallback) avatarFallback.style.display = "none";
    } else {
      if (avatarImg) avatarImg.style.display = "none";
      if (avatarFallback) {
        avatarFallback.textContent = initial;
        avatarFallback.style.display = "flex";
      }
    }
  } else {
    if (loggedOutBox) loggedOutBox.style.display = "flex";
    if (loggedInBox) loggedInBox.style.display = "none";
  }
}
