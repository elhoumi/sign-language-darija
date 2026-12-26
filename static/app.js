"use strict";

// ═══════════════════════════════════════════════
// DOM References
// ═══════════════════════════════════════════════
const videoEl = document.getElementById("videoEl");
const overlayCanvas = document.getElementById("overlayCanvas");
const ctx = overlayCanvas ? overlayCanvas.getContext("2d") : null;

const cameraMsg = document.getElementById("cameraMsg");
const cameraBadge = document.getElementById("cameraBadge");
const statusDot = document.getElementById("statusDot");
const statusLabel = document.getElementById("statusLabel");

const btnStart = document.getElementById("btnStart");
const btnStop = document.getElementById("btnStop");
const btnReset = document.getElementById("btnReset");
const btnSpeak = document.getElementById("btnSpeak");
const btn = document.getElementById("themeToggle");

if (localStorage.getItem("theme") === "light") {
  document.body.classList.add("light-theme");
  btn.textContent = "🌙";
} else {
  btn.textContent = "☀️";
}

btn.addEventListener("click", () => {
  document.body.classList.toggle("light-theme");

  if (document.body.classList.contains("light-theme")) {
    localStorage.setItem("theme", "light");
    btn.textContent = "☀️";
  } else {
    localStorage.setItem("theme", "dark");
    btn.textContent = "🌙";
  }
});


const predictionWord = document.getElementById("predictionWord");
const predictionArabic = document.getElementById("predictionArabic");
const confidenceBadge = document.getElementById("confidenceBadge");
const confidencePct = document.getElementById("confidencePct");
const progressFill = document.getElementById("progressFill");
const bufferPct = document.getElementById("bufferPct");
const bufferFill = document.getElementById("bufferFill");

const autoSpeakToggle = document.getElementById("autoSpeak");
const thresholdSlider = document.getElementById("thresholdSlider");
const thresholdVal = document.getElementById("thresholdVal");
const smoothingSlider = document.getElementById("smoothingSlider");
const smoothingVal = document.getElementById("smoothingVal");
const intervalSlider = document.getElementById("intervalSlider");
const intervalVal = document.getElementById("intervalVal");

const speakerTabs = document.querySelectorAll(".speaker-tab");
const historyList = document.getElementById("historyList");
const logOutput = document.getElementById("logOutput");
const btnClearHistory = document.getElementById("btnClearHistory");
const btnClearLogs = document.getElementById("btnClearLogs");
const audioPlayer = document.getElementById("audioPlayer");

// ═══════════════════════════════════════════════
// State
// ═══════════════════════════════════════════════
const state = {
  running: false,
  stream: null,
  sendTimer: null,
  speaker: "ayoub",
  prediction: null,       // normalized
  predDisplay: null,      // exact label from labels.json
  confidence: 0,
  smoothBuffer: [],
  lastSpoken: null,
  landmarks: [],
  sending: false
};

// ═══════════════════════════════════════════════
// Safety check
// ═══════════════════════════════════════════════
const requiredElements = [
  ["videoEl", videoEl],
  ["overlayCanvas", overlayCanvas],
  ["cameraMsg", cameraMsg],
  ["cameraBadge", cameraBadge],
  ["statusDot", statusDot],
  ["statusLabel", statusLabel],
  ["btnStart", btnStart],
  ["btnStop", btnStop],
  ["btnReset", btnReset],
  ["btnSpeak", btnSpeak],
  ["predictionWord", predictionWord],
  ["predictionArabic", predictionArabic],
  ["confidenceBadge", confidenceBadge],
  ["confidencePct", confidencePct],
  ["progressFill", progressFill],
  ["bufferPct", bufferPct],
  ["bufferFill", bufferFill],
  ["autoSpeak", autoSpeakToggle],
  ["thresholdSlider", thresholdSlider],
  ["thresholdVal", thresholdVal],
  ["smoothingSlider", smoothingSlider],
  ["smoothingVal", smoothingVal],
  ["intervalSlider", intervalSlider],
  ["intervalVal", intervalVal],
  ["historyList", historyList],
  ["logOutput", logOutput],
  ["btnClearHistory", btnClearHistory],
  ["btnClearLogs", btnClearLogs],
  ["audioPlayer", audioPlayer]
];

const missingElements = requiredElements.filter(([, el]) => !el).map(([name]) => name);
if (missingElements.length > 0) {
  console.error("Missing DOM elements:", missingElements);
  alert("كاينين عناصر ناقصين فـ index.html:\n" + missingElements.join(", "));
}

// ═══════════════════════════════════════════════
// Helpers
// ═══════════════════════════════════════════════
const getThreshold = () => Number(thresholdSlider.value) / 100;
const getSmoothing = () => Number(smoothingSlider.value);
const getSendInterval = () => Number(intervalSlider.value);

function log(msg, level = "info") {
  if (!logOutput) return;

  const now = new Date();
  const ts = now.toTimeString().slice(0, 8);

  const line = document.createElement("span");
  line.className = `log-line ${level}`;
  line.innerHTML = `<span class="log-time">[${ts}]</span>${escapeHtml(msg)}`;

  logOutput.appendChild(line);
  logOutput.appendChild(document.createTextNode("\n"));
  logOutput.scrollTop = logOutput.scrollHeight;
}

function setStatus(text, type = "") {
  if (statusLabel) statusLabel.textContent = text;
  if (statusDot) statusDot.className = `status-dot ${type}`.trim();
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

// ═══════════════════════════════════════════════
// Init
// ═══════════════════════════════════════════════
async function init() {
  log("Checking server health...");

  try {
    const res = await fetch("/api/health");
    const data = await res.json();

    if (res.ok && data.status === "ok" && data.model_loaded && data.num_labels) {
      setStatus("Server OK", "ok");
      log(`Model loaded: ${data.model_loaded} | Labels: ${data.num_labels}`, "success");
    } else {
      setStatus("Server Error", "error");
      log("Health check failed", "error");
    }
  } catch (e) {
    setStatus("Unreachable", "error");
    log(`Server unreachable: ${e.message}`, "error");
  }

  thresholdVal.textContent = `${thresholdSlider.value}%`;
  smoothingVal.textContent = smoothingSlider.value;
  intervalVal.textContent = `${intervalSlider.value}ms`;
}

// ═══════════════════════════════════════════════
// Camera
// ═══════════════════════════════════════════════
async function startCamera() {
  if (state.running) return;

  log("Requesting camera access...");

  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 640 },
        height: { ideal: 480 },
        facingMode: "user"
      },
      audio: false
    });

    videoEl.srcObject = state.stream;
    await videoEl.play();

    await resetBuffer();
    state.running = true;

    cameraMsg.classList.add("hidden");
    cameraBadge.textContent = "LIVE";
    cameraBadge.classList.add("live");

    btnStart.disabled = true;
    btnStop.disabled = false;
    btnReset.disabled = false;

    setStatus("Recording", "active");
    log("Camera started.", "success");

    syncCanvasSize();
    drawLandmarksLoop();
    scheduleSend();
  } catch (e) {
    log(`Camera error: ${e.message}`, "error");
    setStatus("Camera error", "error");
  }
}

function stopCamera() {
  state.running = false;

  if (state.sendTimer) {
    clearTimeout(state.sendTimer);
    state.sendTimer = null;
  }

  if (state.stream) {
    state.stream.getTracks().forEach(track => track.stop());
    state.stream = null;
  }

  videoEl.srcObject = null;

  cameraBadge.textContent = "OFF";
  cameraBadge.classList.remove("live");

  cameraMsg.classList.remove("hidden");
  cameraMsg.innerHTML = 'Click <strong>Start</strong> to activate camera';

  btnStart.disabled = false;
  btnStop.disabled = true;
  btnReset.disabled = true;
  btnSpeak.disabled = true;

  state.landmarks = [];
  state.smoothBuffer = [];

  if (ctx && overlayCanvas) {
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  }

  setStatus("Stopped", "");
  log("Camera stopped.");
}

function syncCanvasSize() {
  if (!videoEl || !overlayCanvas) return;
  overlayCanvas.width = videoEl.videoWidth || 640;
  overlayCanvas.height = videoEl.videoHeight || 480;
}

// ═══════════════════════════════════════════════
// Sending frames
// ═══════════════════════════════════════════════
function scheduleSend(latency=0) {
  if (!state.running) return;

  state.sendTimer = setTimeout(async () => {
    const t0 = performance.now();
    await sendFrame();
    if (state.running) scheduleSend(performance.now()-t0);
  }, Math.max(0,getSendInterval()-latency));
}

async function sendFrame() {
  if (!state.running || !state.stream || state.sending) return;

  state.sending = true;

  try {
    const capCanvas = document.createElement("canvas");
    capCanvas.width = videoEl.videoWidth || 640;
    capCanvas.height = videoEl.videoHeight || 480;

    const capCtx = capCanvas.getContext("2d");
    const capture_ms = performance.now();
    capCtx.translate(capCanvas.width, 0);
    capCtx.scale(-1, 1);
    capCtx.drawImage(videoEl, 0, 0, capCanvas.width, capCanvas.height);

    const dataUrl = capCanvas.toDataURL("image/jpeg", 0.7);

    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frame: dataUrl, capture_ms })
    });

    if (!res.ok) {
      log(`Server error ${res.status}`, "error");
      return;
    }

    const data = await res.json();

    if (data.error) {
      log(`Predict error: ${data.error}`, "warn");
      return;
    }

    if (state.running) handlePredictResponse(data);
  } catch (e) {
    log(`Network error: ${e.message}`, "error");
  } finally {
    state.sending = false;
  }
}

// ═══════════════════════════════════════════════
// Prediction handling
// ═══════════════════════════════════════════════
function handlePredictResponse(data) {
  const bufRatio = Math.min((data.buffer_size || 0) / 90, 1);

  bufferPct.textContent = `${data.buffer_size || 0} / 90`;
  bufferFill.style.width = `${Math.round(bufRatio * 100)}%`;

  state.landmarks = Array.isArray(data.landmarks) ? data.landmarks : [];

  if (!data.ready) return;
  if (!data.prediction_display || data.confidence < getThreshold()) {
    state.smoothBuffer = [];
    state.lastSpoken = null;
    state.predDisplay = null;
    btnSpeak.disabled = true;
    updatePredictionUI(null, 0);
    return;
  }

  const smoothN = getSmoothing();

  state.smoothBuffer.push({
    label: data.prediction,
    display: data.prediction_display,
    conf: Number(data.confidence || 0)
  });

  if (state.smoothBuffer.length > smoothN) {
    state.smoothBuffer.shift();
  }

  const freq = {};
  state.smoothBuffer.forEach(entry => {
    freq[entry.display] = (freq[entry.display] || 0) + 1;
  });

  const sorted = Object.entries(freq).sort((a, b) => b[1] - a[1]);
  if (!sorted.length) return;

  const bestDisplay = sorted[0][0];
  const filtered = state.smoothBuffer.filter(e => e.display === bestDisplay);
  const bestEntry = filtered[0];
  const smoothedConf = filtered.reduce((acc, e) => acc + e.conf, 0) / filtered.length;

  if (smoothedConf < getThreshold()) return;

  state.prediction = bestEntry.label;
  state.predDisplay = bestDisplay;
  state.confidence = smoothedConf;

  updatePredictionUI(bestDisplay, smoothedConf);

  const isNewStablePrediction = bestDisplay !== state.lastSpoken;

  if (isNewStablePrediction) {
    addHistory(bestDisplay, smoothedConf);

    if (autoSpeakToggle.checked) {
      playAudio(bestDisplay);
    }

    state.lastSpoken = bestDisplay;
  }

  btnSpeak.disabled = false;
}

function updatePredictionUI(label, confidence) {
  predictionWord.textContent = label || "—";
  predictionArabic.textContent = ({"salam":"سلام","shukran":"شكراً","mzyan":"مزيان","alhamdoli lah":"الحمد لله","ana farhan":"أنا فرحان","ch7al f sa3a":"شحال فالساعة؟","fin sakn":"فين ساكن؟","fina blasa":"فينا بلاصة؟","khayb":"خايب","kidayre":"كيداير؟","mabrok 3lik":"مبروك عليك","sma7 liya":"سمح ليا","t3asabt":"تعصبت","zwiin":"زوين"})[label] || "";

  const pct = Math.round(confidence * 100);
  confidenceBadge.textContent = `${pct}%`;
  confidencePct.textContent = `${pct}%`;
  progressFill.style.width = `${pct}%`;

  if (pct >= 80) {
    progressFill.style.background = "linear-gradient(90deg, #27c97a, #4f8ef7)";
  } else if (pct >= 50) {
    progressFill.style.background = "linear-gradient(90deg, #f7a94f, #4f8ef7)";
  } else {
    progressFill.style.background = "linear-gradient(90deg, #f74f5a, #f7a94f)";
  }
}

// ═══════════════════════════════════════════════
// Audio
// Keeps names exactly as they are + extension .m4a
// Example: /static/audio/ayoub/alhamdoli%20lah.m4a
// ═══════════════════════════════════════════════
function playAudio(displayLabel) {
  if (!displayLabel) return;

  const aliases = {
    ayoub: {"ch7al f sa3a":"Ch7al f sa3a"},
    zakariya: {"ch7al f sa3a":"Ch7al f Sa3a","alhamdoli lah":"alhmadoli lah","fina blasa":"fina blassa","kidayre":"kidayr","mabrok 3lik":"mabrouk 3lik","sma7 liya":"sma7 lia"}
  };
  const fileName = (aliases[state.speaker]?.[displayLabel] || displayLabel) + ".m4a";
  const encodedFileName = encodeURIComponent(fileName);
  const src = `/static/audio/${state.speaker}/${encodedFileName}`;

  log(`Playing: ${src}`, "info");

  audioPlayer.src = src;
  audioPlayer.currentTime = 0;

  audioPlayer.play().then(() => {
    log(`Audio started: ${displayLabel}`, "success");
  }).catch(e => {
    log(`Audio play failed: ${e.message}`, "error");
    console.error("Audio error:", e);
  });
}

// ═══════════════════════════════════════════════
// History
// ═══════════════════════════════════════════════
function addHistory(label, confidence) {
  const empty = historyList.querySelector(".history-empty");
  if (empty) empty.remove();

  const pct = Math.round(confidence * 100);
  const time = new Date().toLocaleTimeString("en-GB", { hour12: false });

  const li = document.createElement("li");
  li.className = "history-item";
  li.innerHTML = `
    <span class="history-word">${escapeHtml(label)}</span>
    <span class="history-meta">
      <span class="history-conf">${pct}%</span>
      <span class="history-time">${time}</span>
    </span>
  `;

  historyList.insertBefore(li, historyList.firstChild);

  while (historyList.children.length > 30) {
    historyList.removeChild(historyList.lastChild);
  }
}

function clearHistory() {
  historyList.innerHTML = '<li class="history-empty">No predictions yet</li>';
  state.lastSpoken = null;
}

// ═══════════════════════════════════════════════
// Landmarks drawing
// ═══════════════════════════════════════════════
const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [0,9],[9,10],[10,11],[11,12],
  [0,13],[13,14],[14,15],[15,16],
  [0,17],[17,18],[18,19],[19,20],
  [5,9],[9,13],[13,17]
];

function drawLandmarksLoop() {
  if (!state.running) return;
  drawLandmarks();
  requestAnimationFrame(drawLandmarksLoop);
}

function drawLandmarks() {
  if (!ctx || !overlayCanvas) return;

  const W = overlayCanvas.width;
  const H = overlayCanvas.height;
  ctx.clearRect(0, 0, W, H);

  if (!state.landmarks || state.landmarks.length === 0) return;

  state.landmarks.forEach(handData => {
    const pts = handData.points || [];
    const isLeft = handData.hand === "Left";

    const dotColor = isLeft ? "#4f8ef7" : "#27c97a";
    const lineColor = "rgba(255,255,255,0.25)";

    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 1.5;

    HAND_CONNECTIONS.forEach(([a, b]) => {
      if (!pts[a] || !pts[b]) return;

      const x1 = pts[a].x * W;
      const y1 = pts[a].y * H;
      const x2 = pts[b].x * W;
      const y2 = pts[b].y * H;

      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    });

    pts.forEach((pt, i) => {
      const x = pt.x * W;
      const y = pt.y * H;
      const r = i === 0 ? 5 : 3;

      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = dotColor;
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1;
      ctx.stroke();
    });

    if (pts[0]) {
      const labelX = pts[0].x * W;
      const labelY = pts[0].y * H;

      ctx.fillStyle = dotColor;
      ctx.font = "bold 12px sans-serif";
      ctx.fillText(handData.hand, labelX + 8, labelY - 8);
    }
  });
}

// ═══════════════════════════════════════════════
// Reset
// ═══════════════════════════════════════════════
async function resetBuffer() {
  try {
    await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reset: true })
    });

    state.smoothBuffer = [];
    state.prediction = null;
    state.predDisplay = null;
    state.confidence = 0;
    state.lastSpoken = null;
    state.landmarks = [];

    predictionWord.textContent = "—";
    predictionArabic.textContent = "";
    confidenceBadge.textContent = "0%";
    confidencePct.textContent = "0%";
    progressFill.style.width = "0%";
    bufferPct.textContent = "0 / 90";
    bufferFill.style.width = "0%";
    btnSpeak.disabled = true;

    if (ctx && overlayCanvas) {
      ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }

    log("Buffer reset.", "info");
  } catch (e) {
    log(`Reset failed: ${e.message}`, "error");
  }
}

// ═══════════════════════════════════════════════
// Events
// ═══════════════════════════════════════════════
btnStart.addEventListener("click", startCamera);
btnStop.addEventListener("click", stopCamera);
btnReset.addEventListener("click", resetBuffer);

btnSpeak.addEventListener("click", () => {
  if (state.predDisplay) {
    playAudio(state.predDisplay);
    log(`Manual speak: ${state.predDisplay}`, "info");
  }
});

speakerTabs.forEach(tab => {
  tab.addEventListener("click", () => {
    speakerTabs.forEach(t => t.classList.remove("active"));
    tab.classList.add("active");
    state.speaker = tab.dataset.speaker;
    log(`Speaker changed to: ${state.speaker}`, "info");
  });
});

thresholdSlider.addEventListener("input", () => {
  thresholdVal.textContent = `${thresholdSlider.value}%`;
});

smoothingSlider.addEventListener("input", () => {
  smoothingVal.textContent = smoothingSlider.value;
});

intervalSlider.addEventListener("input", () => {
  intervalVal.textContent = `${intervalSlider.value}ms`;

  if (state.running) {
    clearTimeout(state.sendTimer);
    scheduleSend();
  }
});

btnClearHistory.addEventListener("click", clearHistory);

btnClearLogs.addEventListener("click", () => {
  logOutput.innerHTML = "";
  log("Logs cleared.");
});

autoSpeakToggle.addEventListener("change", () => {
  log(`Auto speak ${autoSpeakToggle.checked ? "enabled" : "disabled"}.`, "info");
});

videoEl.addEventListener("loadedmetadata", syncCanvasSize);
window.addEventListener("resize", syncCanvasSize);

// ═══════════════════════════════════════════════
// Boot
// ═══════════════════════════════════════════════
init();

