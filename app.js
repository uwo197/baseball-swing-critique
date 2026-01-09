
// app.js — main pipeline (video -> pose -> metrics -> grades -> labeled categories -> tips -> snapshots)
// Enhancements:
// - Round display to 1 decimal
// - Prompt for player name on upload; save results per player (localStorage)
// - Per-player history + averages + simple trend arrows (UP/DOWN/FLAT)
// - Settings panel to tune target ranges/tolerances
// - CSV export: selected player or all players
// - NEW: Download all snapshot canvases as PNG images

import { detectPhases, computeMetrics, gradeMetrics } from './analysis.js';
import { generateCoaching } from './coaching.js';

const fileInput   = document.getElementById('fileInput');
const video       = document.getElementById('video');
const overlay     = document.getElementById('overlay');
const ctx         = overlay.getContext('2d');
const analyzeBtn  = document.getElementById('analyzeBtn');

// Snapshot canvases + captions
const snapHead      = document.getElementById('snapHead');
const snapSep       = document.getElementById('snapSeparation');
const snapStride    = document.getElementById('snapStride');
const snapWeight    = document.getElementById('snapWeight');
const snapRotation  = document.getElementById('snapRotation');

const snapHeadCap   = document.getElementById('snapHeadCaption');
const snapSepCap    = document.getElementById('snapSeparationCaption');
const snapStrideCap = document.getElementById('snapStrideCaption');
const snapWeightCap = document.getElementById('snapWeightCaption');
const snapRotCap    = document.getElementById('snapRotationCaption');

// CSV export controls
const exportPlayerSelect = document.getElementById('exportPlayerSelect');
const exportPlayerCsvBtn = document.getElementById('exportPlayerCsv');
const exportAllCsvBtn    = document.getElementById('exportAllCsv');

// NEW: snapshots download button
const downloadAllBtn     = document.getElementById('downloadAllPng');

let keypoints = [];           // [{ tMs, landmarks }]
let analyzing = false;
let poseInstance = null;

// -------- Settings (editable via UI) --------
let scoringSettings = {
  sepIdeal: 35,   // degrees
  sepTol: 10,     // degrees
  strideIdeal: 14, // percent
  strideTol: 6,    // percent
  rotIdeal: 85,    // ms lead
  rotTol: 45       // ms tolerance
};

// -------- Persistence (localStorage) --------
const LS_KEY = 'swingCritiquePlayerData_v1';

function loadPlayerData() {
  try {
    const raw = localStorage.getItem(LS_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}
function savePlayerData(data) {
  try {
    localStorage.setItem(LS_KEY, JSON.stringify(data));
  } catch {}
}

// In-memory cache (load once)
let playerData = loadPlayerData();

// -------- Helpers --------
function gradeLabel(score) {
  if (!Number.isFinite(score)) return '';
  if (score <= 4) return 'Developing';
  if (score <= 7) return 'Good';
  return 'Best';
}
function safeNum(x) { return Number.isFinite(x) ? Number(x).toFixed(1) : '-'; }
function fmt(n)     { return Number(n).toFixed(1); } // 1 decimal for grades too
function nowString() {
  const d = new Date();
  const yyyy = d.getFullYear();
  const mm = String(d.getMonth()+1).padStart(2,'0');
  const dd = String(d.getDate()).padStart(2,'0');
  const hh = String(d.getHours()).padStart(2,'0');
  const mi = String(d.getMinutes()).padStart(2,'0');
  return `${yyyy}-${mm}-${dd} ${hh}:${mi}`;
}
function arrow(delta) {
  if (!Number.isFinite(delta)) return '';
  if (delta > 0.05)  return `UP ${fmt(delta)}`;
  if (delta < -0.05) return `DOWN ${fmt(delta)}`;
  return `FLAT ${fmt(delta)}`;
}
function nearestSample(samples, tMs) {
  let best = samples[0]; let bestDelta = Infinity;
  for (const s of samples) {
    const d = Math.abs((s?.tMs ?? 0) - tMs);
    if (d < bestDelta) { bestDelta = d; best = s; }
  }
  return best ?? samples[samples.length - 1];
}

// -------- File load (prompt for player) --------
fileInput.addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;

  const playerName = prompt("Enter player name for this video:");
  if (!playerName) {
    alert("Player name is required to track performance.");
    fileInput.value = ''; // reset
    return;
  }
  video.dataset.playerName = playerName.trim();

  video.src = URL.createObjectURL(file);
  video.onloadedmetadata = () => {
    const maxW = 640;
    const vidW = video.videoWidth || 640;
    const vidH = video.videoHeight || 360;
    overlay.width  = Math.min(maxW, vidW);
    overlay.height = Math.floor(overlay.width * (vidH / vidW));
    analyzeBtn.disabled = false;

    ctx.drawImage(video, 0, 0, overlay.width, overlay.height);
    // Scale snapshot canvases to match (optional)
    [snapHead, snapSep, snapStride, snapWeight, snapRotation].forEach(c => {
      c.width = overlay.width; c.height = overlay.height;
    });
  };
});

// -------- Analyze --------
analyzeBtn.addEventListener('click', async () => {
  if (!video.src) return alert('Upload a video first.');
  if (!video.dataset.playerName) return alert('Please select a video and enter a player name.');
  analyzeBtn.disabled = true;

  try {
    await runPoseStreaming();

    if (!keypoints.length || !hasUsableLandmarks(keypoints)) {
      throw new Error('No landmarks detected');
    }

    // compute phases + metrics + grades
    const phases  = detectPhases(keypoints);
    const metrics = computeMetrics(keypoints, phases);
    const grades  = gradeMetrics(metrics, scoringSettings);

    // coaching
    const report = generateCoaching(metrics);

    // render
    renderScorecard(metrics, grades);
    renderTips(report.tips);

    // save record under player
    saveRecord(video.dataset.playerName, metrics, grades);

    // refresh history UI + export selector
    renderPlayerHistory();
    buildPlayerSelector();

    // Render annotated snapshots
    await renderSnapshots(phases, metrics, grades);

  } catch (err) {
    console.error(err);
    alert('Analysis failed. Try a clearer, side-view video');
  } finally {
    analyzeBtn.disabled = false;
    analyzing = false;
  }
});

function hasUsableLandmarks(samples) {
  return samples.some(s => Array.isArray(s.landmarks) && s.landmarks.length > 0);
}

// -------- Pose streaming --------
async function runPoseStreaming() {
  keypoints = [];
  analyzing = true;

  if (!poseInstance) {
    // global Pose (from CDN)
    poseInstance = new Pose({
      locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/pose@0.5/${file}`
    });
    poseInstance.setOptions({
      modelComplexity: 1,
      smoothLandmarks: true,
      enableSegmentation: false,
      minDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5
    });
    poseInstance.onResults((res) => {
      const lms = Array.isArray(res.poseLandmarks) ? res.poseLandmarks : [];
      keypoints.push({ tMs: video.currentTime * 1000, landmarks: lms });

      // draw video + landmarks
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      ctx.drawImage(video, 0, 0, overlay.width, overlay.height);
      if (lms.length) drawLandmarksOnCanvas(ctx, lms, overlay.width, overlay.height);
    });
  }

  await video.play();
  await new Promise((resolve) => {
    const step = async () => {
      if (!analyzing || video.ended) return resolve();
      try {
        await poseInstance.send({ image: video });
      } catch (e) {
        console.error('pose.send error:', e);
        analyzing = false;
        return resolve();
      }
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });

  video.pause();
}

function drawLandmarksOnCanvas(ctx, landmarks, w, h) {
  ctx.fillStyle = 'rgb(56, 189, 248)'; // cyan dots
  for (const lm of landmarks) {
    if (lm && Number.isFinite(lm.x) && Number.isFinite(lm.y)) {
      ctx.fillRect(lm.x * w - 2, lm.y * h - 2, 4, 4);
    }
  }
}

// -------- UI: Scorecard & Tips --------
function renderScorecard(m, g) {
  const el = document.getElementById('scorecard');

  const headLbl = gradeLabel(g.headStability);
  const sepLbl  = gradeLabel(g.separation);
  const strLbl  = gradeLabel(g.stride);
  const wtLbl   = gradeLabel(g.weightTransfer);
  const rotLbl  = gradeLabel(g.rotationTiming);

  el.innerHTML = `
    <p><strong>Head stability:</strong> ${fmt(g.headStability)}/10 <em>(${headLbl})</em>
       <span class="muted">- raw ${safeNum(m.headStabilityScore)}</span></p>

    <p><strong>Hip-shoulder separation:</strong> ${fmt(g.separation)}/10 <em>(${sepLbl})</em>
       <span class="muted">- ${safeNum(m.separationDeg)} deg</span></p>

    <p><strong>Stride length:</strong> ${fmt(g.stride)}/10 <em>(${strLbl})</em>
       <span class="muted">- ${safeNum(m.stridePct * 100)}% of body height</span></p>

    <p><strong>Weight transfer:</strong> ${fmt(g.weightTransfer)}/10 <em>(${wtLbl})</em>
       <span class="muted">- ${safeNum(m.weightShift)}</span></p>

    <p><strong>Rotation timing:</strong> ${fmt(g.rotationTiming)}/10 <em>(${rotLbl})</em>
       <span class="muted">- ${safeNum(m.rotationPeakLeadMs)} ms lead</span></p>
  `;
}

function renderTips(tips) {
  const list = document.getElementById('tips');
  list.innerHTML = '';
  tips.forEach((t) => {
    const li = document.createElement('li');
    li.textContent = t;
    list.appendChild(li);
  });
}

// -------- Settings panel --------
document.getElementById('applySettings').addEventListener('click', () => {
  scoringSettings.sepIdeal    = parseFloat(document.getElementById('sepIdeal').value);
  scoringSettings.sepTol      = parseFloat(document.getElementById('sepTol').value);
  scoringSettings.strideIdeal = parseFloat(document.getElementById('strideIdeal').value);
  scoringSettings.strideTol   = parseFloat(document.getElementById('strideTol').value);
  scoringSettings.rotIdeal    = parseFloat(document.getElementById('rotIdeal').value);
  scoringSettings.rotTol      = parseFloat(document.getElementById('rotTol').value);

  // Re-grade the most recent analysis if present
  if (keypoints.length) {
    const phases  = detectPhases(keypoints);
    const metrics = computeMetrics(keypoints, phases);
    const grades  = gradeMetrics(metrics, scoringSettings);
    renderScorecard(metrics, grades);
  }
});

// -------- Persistence: Save + History + Trends --------
function saveRecord(playerName, metrics, grades) {
  if (!playerData[playerName]) playerData[playerName] = [];
  playerData[playerName].push({
    ts: nowString(),
    grades: {
      headStability : Number(grades.headStability),
      separation    : Number(grades.separation),
      stride        : Number(grades.stride),
      weightTransfer: Number(grades.weightTransfer),
      rotationTiming: Number(grades.rotationTiming)
    },
    metrics: {
      headStabilityScore: Number(metrics.headStabilityScore),
      separationDeg     : Number(metrics.separationDeg),
      stridePct         : Number(metrics.stridePct * 100), // store % here
      weightShift       : Number(metrics.weightShift),
      rotationPeakLeadMs: Number(metrics.rotationPeakLeadMs)
    }
  });
  savePlayerData(playerData);
}

function renderPlayerHistory() {
  const container = document.getElementById('playerHistory');
  container.innerHTML = '';

  const players = Object.keys(playerData).sort((a,b)=>a.localeCompare(b));
  if (!players.length) {
    container.innerHTML = `<p class="muted">No saved results yet. Upload a video, enter a player name, and run analysis to begin tracking.</p>`;
    return;
  }

  for (const player of players) {
    const records = playerData[player];
    if (!records || !records.length) continue;

    // Averages
    const avg = { headStability: 0, separation: 0, stride: 0, weightTransfer: 0, rotationTiming: 0 };
    for (const r of records) {
      avg.headStability += r.grades.headStability;
      avg.separation    += r.grades.separation;
      avg.stride        += r.grades.stride;
      avg.weightTransfer+= r.grades.weightTransfer;
      avg.rotationTiming+= r.grades.rotationTiming;
    }
    const n = records.length;
    for (const k in avg) avg[k] = n ? (avg[k] / n) : 0;

    // Trends (latest vs previous)
    const last = records[n-1].grades;
    const prev = n>1 ? records[n-2].grades : null;
    const deltas = prev ? {
      headStability : last.headStability - prev.headStability,
      separation    : last.separation    - prev.separation,
      stride        : last.stride        - prev.stride,
      weightTransfer: last.weightTransfer- prev.weightTransfer,
      rotationTiming: last.rotationTiming- prev.rotationTiming
    } : null;

    // History list (latest first)
    const histItems = records.slice().reverse().map(r => {
      const g = r.grades;
      return `<li>${r.ts} - HS ${fmt(g.headStability)}, Sep ${fmt(g.separation)}, Stride ${fmt(g.stride)}, WT ${fmt(g.weightTransfer)}, Rot ${fmt(g.rotationTiming)}</li>`;
    }).join('');

    container.insertAdjacentHTML('beforeend', `
      <div class="player-block" style="margin-bottom:1rem;">
        <h3 style="margin:.25rem 0;">${player}</h3>
        <p class="muted" style="margin:.25rem 0;">Sessions: ${n}</p>

        <p style="margin:.25rem 0;">
          <strong>Averages:</strong>
          HS ${fmt(avg.headStability)}, Sep ${fmt(avg.separation)}, Stride ${fmt(avg.stride)},
          WT ${fmt(avg.weightTransfer)}, Rot ${fmt(avg.rotationTiming)}
        </p>

        ${deltas ? `
        <p style="margin:.25rem 0;">
          <strong>Latest vs Previous:</strong>
          HS ${arrow(deltas.headStability)}, Sep ${arrow(deltas.separation)},
          Stride ${arrow(deltas.stride)}, WT ${arrow(deltas.weightTransfer)},
          Rot ${arrow(deltas.rotationTiming)}
        </p>` : `
        <p class="muted" style="margin:.25rem 0;">Run at least two sessions to see trends.</p>`}

        <details>
          <summary>History</summary>
          <ul class="tips" style="margin-top:.5rem;">${histItems}</ul>
        </details>
      </div>
    `);
  }
}

// Build export player dropdown
function buildPlayerSelector() {
  const players = Object.keys(playerData).sort((a,b)=>a.localeCompare(b));
  exportPlayerSelect.innerHTML = players.map(p => `<option value="${p}">${p}</option>`).join('');
}
buildPlayerSelector();   // initial render
renderPlayerHistory();   // initial render if saved data exists

// -------- CSV Export --------
function toCsvHeader() {
  return [
    'player','timestamp',
    'grade_headStability','grade_separation','grade_stride','grade_weightTransfer','grade_rotationTiming',
    'raw_headStabilityScore','raw_separationDeg','raw_stridePct','raw_weightShift','raw_rotationPeakLeadMs'
  ].join(',');
}
function toCsvRow(player, r) {
  const g = r.grades;
  const m = r.metrics;
  return [
    escapeCsv(player),
    escapeCsv(r.ts),
    fmt(g.headStability), fmt(g.separation), fmt(g.stride), fmt(g.weightTransfer), fmt(g.rotationTiming),
    fmt(m.headStabilityScore), fmt(m.separationDeg), fmt(m.stridePct), fmt(m.weightShift), fmt(m.rotationPeakLeadMs)
  ].join(',');
}
function escapeCsv(v) {
  const s = String(v ?? '');
  if (s.includes(',') || s.includes('"') || s.includes('\n')) {
    return `"${s.replace(/"/g,'""')}"`;
  }
  return s;
}
function playerToCsv(player) {
  const rows = [toCsvHeader()];
  const recs = playerData[player] || [];
  for (const r of recs) rows.push(toCsvRow(player, r));
  return rows.join('\n');
}
function allPlayersToCsv() {
  const rows = [toCsvHeader()];
  const players = Object.keys(playerData).sort((a,b)=>a.localeCompare(b));
  for (const p of players) {
    for (const r of (playerData[p] || [])) rows.push(toCsvRow(p, r));
  }
  return rows.join('\n');
}
function downloadCsv(filename, csvText) {
  const blob = new Blob([csvText], { type: 'text/csv;charset=utf-8;' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href     = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

// Event handlers for export buttons
exportPlayerCsvBtn.addEventListener('click', () => {
  const player = exportPlayerSelect.value;
  if (!player) return alert('Please select a player.');
  const csv = playerToCsv(player);
  downloadCsv(`swing_${player.replace(/\s+/g,'_')}.csv`, csv);
});
exportAllCsvBtn.addEventListener('click', () => {
  const players = Object.keys(playerData);
  if (!players.length) return alert('No player data to export.');
  const csv = allPlayersToCsv();
  downloadCsv(`swing_all_players.csv`, csv);
});

// -------- Snapshots: Draw annotated images for each scored area --------

async function renderSnapshots(phases, metrics, grades) {
  // Head at contact
  await drawSnapshotAtTime(snapHead, phases.contactMs);
  drawHeadTrace(snapHead.getContext('2d'), keypoints, phases, metrics, grades);

  // Separation at load
  await drawSnapshotAtTime(snapSep, phases.loadMs);
  drawSeparation(snapSep.getContext('2d'), keypoints, phases, metrics, grades);

  // Stride at stride time
  await drawSnapshotAtTime(snapStride, phases.strideMs);
  drawStride(snapStride.getContext('2d'), keypoints, phases, metrics, grades);

  // Weight transfer at contact (overlay load vs contact)
  await drawSnapshotAtTime(snapWeight, phases.contactMs);
  drawWeightTransfer(snapWeight.getContext('2d'), keypoints, phases, metrics, grades);

  // Rotation timing at peak time (contact - rotationPeakLeadMs)
  const peakMs = Math.max(phases.loadMs, phases.contactMs - (metrics.rotationPeakLeadMs || 0));
  await drawSnapshotAtTime(snapRotation, peakMs);
  drawRotationTiming(snapRotation.getContext('2d'), keypoints, phases, metrics, grades, peakMs);

  // Captions
  snapHeadCap.textContent   = `Trace shows nose path from load to contact. Stability score: ${fmt(grades.headStability)}/10 (raw ${safeNum(metrics.headStabilityScore)})`;
  snapSepCap.textContent    = `Blue: shoulders, Red: hips at load. Separation: ${safeNum(metrics.separationDeg)} deg (grade ${fmt(grades.separation)}/10)`;
  snapStrideCap.textContent = `Yellow dots: stance vs stride lead ankle; arrow shows stride length. Stride: ${safeNum(metrics.stridePct * 100)}% (grade ${fmt(grades.stride)}/10)`;
  snapWeightCap.textContent = `COM circles (load = orange, contact = green); arrow shows shift. Weight transfer: ${safeNum(metrics.weightShift)} (grade ${fmt(grades.weightTransfer)}/10)`;
  snapRotCap.textContent    = `Shoulder line at rotation-speed peak time. Peak lead: ${safeNum(metrics.rotationPeakLeadMs)} ms (grade ${fmt(grades.rotationTiming)}/10)`;
}

function drawSnapshotAtTime(canvas, tMs) {
  return new Promise((resolve) => {
    const ctx = canvas.getContext('2d');
    const tSec = tMs / 1000;
    video.currentTime = tSec;
    video.onseeked = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      resolve();
    };
  });
}

// --- Snapshot overlays ---
function drawHeadTrace(ctx, samples, phases, metrics, grades) {
  const w = ctx.canvas.width, h = ctx.canvas.height;
  const seg = samples.filter(k => k.tMs >= phases.loadMs && k.tMs <= phases.contactMs);
  const nosePts = seg
    .map(k => k.landmarks?.[0]) // nose index 0
    .filter(lm => lm && Number.isFinite(lm.x) && Number.isFinite(lm.y))
    .map(lm => [lm.x * w, lm.y * h]);

  ctx.strokeStyle = 'yellow';
  ctx.lineWidth = 2;
  ctx.beginPath();
  nosePts.forEach((p, i) => {
    if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
  });
  ctx.stroke();

  drawLabel(ctx, 8, 20, `Head stability: ${fmt(grades.headStability)}/10`);
}

function drawSeparation(ctx, samples, phases, metrics, grades) {
  const w = ctx.canvas.width, h = ctx.canvas.height;
  const atLoad = nearestSample(samples, phases.loadMs).landmarks || [];

  const LS = atLoad[11], RS = atLoad[12]; // shoulders
  const LH = atLoad[23], RH = atLoad[24]; // hips
  if (!LS || !RS || !LH || !RH) return;

  // Shoulder line (blue)
  ctx.strokeStyle = 'rgba(60,150,255,1)';
  ctx.lineWidth = 3;
  drawLine(ctx, LS.x*w, LS.y*h, RS.x*w, RS.y*h);

  // Hip line (red)
  ctx.strokeStyle = 'rgba(255,80,80,1)';
  drawLine(ctx, LH.x*w, LH.y*h, RH.x*w, RH.y*h);

  drawLabel(ctx, 8, 20, `Separation: ${safeNum(metrics.separationDeg)} deg (grade ${fmt(grades.separation)}/10)`);
}

function drawStride(ctx, samples, phases, metrics, grades) {
  const w = ctx.canvas.width, h = ctx.canvas.height;
  const atStance = nearestSample(samples, phases.stanceMs).landmarks || [];
  const atStride = nearestSample(samples, phases.strideMs).landmarks || [];

  const stanceAnk = atStance[27]; // left_ankle
  const strideAnk = atStride[27];
  if (!stanceAnk || !strideAnk) return;

  // Mark stance ankle and stride ankle (yellow)
  ctx.fillStyle = 'yellow';
  drawDot(ctx, stanceAnk.x*w, stanceAnk.y*h, 6);
  drawDot(ctx, strideAnk.x*w, strideAnk.y*h, 6);

  // Arrow showing stride distance
  ctx.strokeStyle = 'yellow';
  ctx.lineWidth = 2;
  drawArrow(ctx, stanceAnk.x*w, stanceAnk.y*h, strideAnk.x*w, strideAnk.y*h);

  drawLabel(ctx, 8, 20, `Stride: ${safeNum(metrics.stridePct * 100)}% of height (grade ${fmt(grades.stride)}/10)`);
}

function drawWeightTransfer(ctx, samples, phases, metrics, grades) {
  const w = ctx.canvas.width, h = ctx.canvas.height;
  const loadLms    = nearestSample(samples, phases.loadMs).landmarks || [];
  const contactLms = nearestSample(samples, phases.contactMs).landmarks || [];

  const comLoadX    = avgX(loadLms, [23,24,11,12]);   // hips + shoulders
  const comLoadY    = avgY(loadLms, [23,24,11,12]);
  const comContactX = avgX(contactLms, [23,24,11,12]);
  const comContactY = avgY(contactLms, [23,24,11,12]);

  // Circles for COM
  ctx.fillStyle = 'orange';
  drawDot(ctx, comLoadX*w, comLoadY*h, 7);
  ctx.fillStyle = 'lime';
  drawDot(ctx, comContactX*w, comContactY*h, 7);

  // Arrow from load COM to contact COM
  ctx.strokeStyle = 'white';
  ctx.lineWidth = 2;
  drawArrow(ctx, comLoadX*w, comLoadY*h, comContactX*w, comContactY*h);

  drawLabel(ctx, 8, 20, `Weight transfer: ${safeNum(metrics.weightShift)} (grade ${fmt(grades.weightTransfer)}/10)`);
}

function drawRotationTiming(ctx, samples, phases, metrics, grades, peakMs) {
  const w = ctx.canvas.width, h = ctx.canvas.height;
  const atPeak = nearestSample(samples, peakMs).landmarks || [];
  const LS = atPeak[11], RS = atPeak[12];
  if (!LS || !RS) return;

  // Shoulder line
  ctx.strokeStyle = 'white';
  ctx.lineWidth = 3;
  drawLine(ctx, LS.x*w, LS.y*h, RS.x*w, RS.y*h);

  drawLabel(ctx, 8, 20, `Rotation peak lead: ${safeNum(metrics.rotationPeakLeadMs)} ms (grade ${fmt(grades.rotationTiming)}/10)`);
}

// --- low-level drawing helpers ---
function drawLine(ctx, x1, y1, x2, y2) {
  ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
}
function drawDot(ctx, x, y, r=4) {
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI*2); ctx.fill();
}
function drawArrow(ctx, x1, y1, x2, y2) {
  drawLine(ctx, x1, y1, x2, y2);
  const angle = Math.atan2(y2 - y1, x2 - x1);
  const len = 12;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - len * Math.cos(angle - Math.PI/6), y2 - len * Math.sin(angle - Math.PI/6));
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - len * Math.cos(angle + Math.PI/6), y2 - len * Math.sin(angle + Math.PI/6));
  ctx.stroke();
}
function drawLabel(ctx, x, y, text) {
  ctx.fillStyle = 'rgba(0,0,0,0.6)';
  const padding = 6;
  ctx.font = '14px system-ui, -apple-system, Segoe UI, Roboto, sans-serif';
  const w = ctx.measureText(text).width + padding*2;
  ctx.fillRect(x-4, y-16, w, 22);
  ctx.fillStyle = 'white';
  ctx.fillText(text, x + padding - 4, y);
}
function avgX(lms, idxs) {
  const xs = idxs.map(i => lms[i]?.x).filter(Number.isFinite);
  return xs.length ? xs.reduce((s,v)=>s+v,0)/xs.length : NaN;
}
function avgY(lms, idxs) {
  const ys = idxs.map(i => lms[i]?.y).filter(Number.isFinite);
  return ys.length ? ys.reduce((s,v)=>s+v,0)/ys.length : NaN;
}

// ---------- PNG download helpers (NEW) ----------

// Convert a canvas to PNG and trigger a download
function downloadCanvasPng(canvas, filename) {
  try {
    const url = canvas.toDataURL('image/png'); // fast & widely supported
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  } catch (e) {
    console.error('PNG download failed:', e);
    alert('Unable to download snapshot PNGs. Try re-running analysis.');
  }
}

// Build a safe filename with player + timestamp + label
function buildSnapFilename(label) {
  const player = (video.dataset.playerName || 'player').replace(/\s+/g, '_');
  const ts = nowString().replace(/[^\dA-Za-z_-]/g, '_'); // avoid separators like ":" or spaces
  return `snap_${player}_${ts}_${label}.png`;
}

// Download all five snapshots as PNG
function downloadAllSnapshotsPng() {
  const snaps = [
    { canvas: snapHead,     label: 'head' },
    { canvas: snapSeparation, label: 'separation' }, // match ID in HTML
    { canvas: snapStride,   label: 'stride' },
    { canvas: snapWeight,   label: 'weight' },
    { canvas: snapRotation, label: 'rotation' }
  ];
  const anyUnready = snaps.some(s => !s.canvas || s.canvas.width === 0 || s.canvas.height === 0);
  if (anyUnready || !keypoints.length) {
    alert('Please run Analyze Swing first to generate the snapshots.');
    return;
  }
  for (const s of snaps) {
    downloadCanvasPng(s.canvas, buildSnapFilename(s.label));
  }
}

// Hook up the button
if (downloadAllBtn) {
  downloadAllBtn.addEventListener('click', downloadAllSnapshotsPng);
}

