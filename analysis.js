
// analysis.js — pose indexing, phase detection, metrics, grading (1..10) with tunable settings

export const LANDMARK_INDEX = {
  nose: 0,
  left_eye_inner: 1, left_eye: 2, left_eye_outer: 3,
  right_eye_inner: 4, right_eye: 5, right_eye_outer: 6,
  left_ear: 7, right_ear: 8,
  mouth_left: 9, mouth_right: 10,
  left_shoulder: 11, right_shoulder: 12,
  left_elbow: 13, right_elbow: 14,
  left_wrist: 15, right_wrist: 16,
  left_pinky: 17, right_pinky: 18,
  left_index: 19, right_index: 20,
  left_thumb: 21, right_thumb: 22,
  left_hip: 23, right_hip: 24,
  left_knee: 25, right_knee: 26,
  left_ankle: 27, right_ankle: 28,
  left_heel: 29, right_heel: 30,
  left_foot_index: 31, right_foot_index: 32
};

// ---- utils ----
function xy(lms, name) {
  const lm = lms?.[LANDMARK_INDEX[name]];
  return lm ? [lm.x, lm.y] : [NaN, NaN];
}
function angleDeg(a, b) { return Math.atan2(b[1]-a[1], b[0]-a[0]) * 180 / Math.PI; }
function variance(vals) {
  if (!vals.length) return 0;
  const m = vals.reduce((s,v)=>s+v,0)/vals.length;
  return vals.reduce((s,v)=>s+(v-m)*(v-m),0)/vals.length;
}
function finitePair(p) { return Number.isFinite(p[0]) && Number.isFinite(p[1]); }
function normalizeDeg(d) { while (d > 180) d -= 360; while (d < -180) d += 360; return d; }

function nearestSample(samples, tMs) {
  if (!samples?.length) return { tMs, landmarks: [] };
  let best = samples[0]; let bestDelta = Infinity;
  for (const s of samples) {
    const d = Math.abs((s?.tMs ?? 0) - tMs);
    if (d < bestDelta) { bestDelta = d; best = s; }
  }
  return best ?? samples[samples.length - 1];
}

function indexOfMin(arr) {
  let idx = 0, val = Infinity;
  arr.forEach((v,i)=>{ if (Number.isFinite(v) && v < val) { val = v; idx = i; } });
  return idx;
}

// ---- phase detection ----
export function detectPhases(keypoints) {
  if (!Array.isArray(keypoints) || !keypoints.length) {
    return { stanceMs: 0, loadMs: 200, strideMs: 400, contactMs: 650, followMs: 900 };
  }

  // Heuristic: stride ~ local min around lead-ankle Y (foot plant)
  const ankY = keypoints.map(k => k.landmarks?.[LANDMARK_INDEX.left_ankle]?.y ?? NaN);
  const win = 5;
  let strideIdx = Math.max(0, ankY.findIndex((y,i)=>{
    if (i < win || i > ankY.length - win - 1) return false;
    const prev = ankY[i-1], next = ankY[i+1];
    return isFinite(y) && isFinite(prev) && isFinite(next) && (prev - y) > 0 && (next - y) < 0;
  }));
  if (!Number.isFinite(ankY[strideIdx])) strideIdx = Math.floor(keypoints.length * 0.35);

  // Contact ~ wrist X extremum (min) pre follow-through
  const lwX = keypoints.map(k => k.landmarks?.[LANDMARK_INDEX.left_wrist]?.x ?? NaN);
  const rwX = keypoints.map(k => k.landmarks?.[LANDMARK_INDEX.right_wrist]?.x ?? NaN);
  const minL = indexOfMin(lwX), minR = indexOfMin(rwX);
  const contactIdx = Math.min(
    Number.isFinite(lwX[minL]) ? minL : Infinity,
    Number.isFinite(rwX[minR]) ? minR : Infinity
  );

  const stanceIdx  = Math.floor(keypoints.length * 0.05);
  const loadIdx    = Math.floor(keypoints.length * 0.20);
  const followIdx  = Math.min(keypoints.length - 1, contactIdx + Math.floor(keypoints.length * 0.15));

  return {
    stanceMs:  keypoints[stanceIdx]?.tMs  ?? 0,
    loadMs:    keypoints[loadIdx]?.tMs    ?? 200,
    strideMs:  keypoints[strideIdx]?.tMs  ?? 400,
    contactMs: keypoints[contactIdx]?.tMs ?? 650,
    followMs:  keypoints[followIdx]?.tMs  ?? 900
  };
}

// ---- metrics ----
export function computeMetrics(keypoints, phases) {
  const { loadMs, contactMs } = phases;

  const atLoad    = nearestSample(keypoints, loadMs);
  const atContact = nearestSample(keypoints, contactMs);

  // Head stability (lower variance → better); map to 0..1
  const seg = keypoints.filter(k => k.tMs >= loadMs && k.tMs <= contactMs);
  const noseX = seg.map(k => k.landmarks?.[LANDMARK_INDEX.nose]?.x ?? NaN).filter(Number.isFinite);
  const noseY = seg.map(k => k.landmarks?.[LANDMARK_INDEX.nose]?.y ?? NaN).filter(Number.isFinite);
  const headVar = variance(noseX) + variance(noseY);
  const headStabilityScore = 1 / (1 + headVar); // 0..1 (1 = very stable)

  // Separation (shoulder vs hip line) — peak pre-contact
  const sepLoad    = separationDeg(atLoad.landmarks);
  const sepContact = separationDeg(atContact.landmarks);
  const separationDegVal = Math.max(sepLoad, sepContact);

  // Stride % of body height proxy (normalized coordinates)
  const stanceSample = nearestSample(keypoints, phases.stanceMs);
  const bodyScale = bodyHeight(stanceSample.landmarks); // normalized
  const strideLen = strideLength(keypoints, phases);
  const stridePct = bodyScale > 0 ? (strideLen / bodyScale) : 0;

  // Weight transfer (COM X shift load→contact)
  const comLoad    = comX(atLoad.landmarks);
  const comContact = comX(atContact.landmarks);
  const weightShift = (Number.isFinite(comLoad) && Number.isFinite(comContact))
    ? (comLoad - comContact) : 0;

  // Rotation timing (shoulder-line angular velocity peak lead)
  const { peakLeadMs } = shoulderRotationTiming(keypoints, phases);

  return {
    headStabilityScore,
    separationDeg: separationDegVal,
    stridePct,
    weightShift,
    rotationPeakLeadMs: peakLeadMs
  };
}

// --- helpers for metrics ---
function separationDeg(lms) {
  const ls = xy(lms, 'left_shoulder'), rs = xy(lms, 'right_shoulder');
  const lh = xy(lms, 'left_hip'),      rh = xy(lms, 'right_hip');
  if (!finitePair(ls) || !finitePair(rs) || !finitePair(lh) || !finitePair(rh)) return 0;
  const shoulderAng = angleDeg(ls, rs);
  const hipAng      = angleDeg(lh, rh);
  return Math.abs(normalizeDeg(shoulderAng - hipAng));
}

function bodyHeight(lms) {
  const s = xy(lms, 'left_shoulder');
  const a = xy(lms, 'left_ankle');
  if (!finitePair(s) || !finitePair(a)) return 1;
  return Math.abs(s[1] - a[1]);
}

function strideLength(keypoints, phases) {
  const stance = nearestSample(keypoints, phases.stanceMs);
  const stride = nearestSample(keypoints, phases.strideMs);
  const sAnk   = xy(stance.landmarks, 'left_ankle');
  const stAnk  = xy(stride.landmarks, 'left_ankle');
  if (!finitePair(sAnk) || !finitePair(stAnk)) return 0;
  return Math.abs(stAnk[0] - sAnk[0]); // horizontal delta (normalized pixels)
}

function comX(lms) {
  const parts = ['left_hip','right_hip','left_shoulder','right_shoulder'];
  const xs = parts.map(p => xy(lms, p)[0]).filter(Number.isFinite);
  if (!xs.length) return NaN;
  return xs.reduce((s,v)=>s+v,0)/xs.length;
}

function shoulderRotationTiming(keypoints, phases) {
  const seg = keypoints.filter(k => k.tMs >= phases.loadMs && k.tMs <= phases.followMs);
  const angles = seg.map(k => {
    const ls = xy(k.landmarks, 'left_shoulder');
    const rs = xy(k.landmarks, 'right_shoulder');
    if (!finitePair(ls) || !finitePair(rs)) return NaN;
    return angleDeg(ls, rs);
  });

  const vel = [];
  for (let i=1;i<angles.length;i++) {
    if (!isFinite(angles[i]) || !isFinite(angles[i-1])) { vel.push(NaN); continue; }
    const dt = seg[i].tMs - seg[i-1].tMs;
    vel.push(dt>0 ? (angles[i]-angles[i-1]) / dt : 0);
  }

  const contactMs = phases.contactMs;
  const before = seg.map((k,i)=>({ i, tMs: k.tMs, v: vel[i-1] ?? 0 })).filter(x => x.tMs <= contactMs);
  let peak = before[0];
  for (const x of before) if (Math.abs(x.v) > Math.abs(peak.v)) peak = x;
  const peakLeadMs = Math.max(0, contactMs - (peak?.tMs ?? contactMs));
  return { peakLeadMs };
}

// ---- grading (1..10) with tunable targets/tolerances ----
function clamp10(x) { return Math.max(1, Math.min(10, x)); }
function centeredGrade(val, ideal, tolLow, tolHigh) {
  const delta = val - ideal;
  const tol   = delta < 0 ? tolLow : tolHigh;
  const score = 10 - (Math.abs(delta) / tol) * 9;  // linear drop to ~1 past tolerance
  return clamp10(score);
}

/**
 * Convert raw metrics to 1–10 grades using user-provided settings.
 * Settings:
 *  - sepIdeal / sepTol: separation target and tolerance in degrees
 *  - strideIdeal / strideTol: stride target and tolerance in percent
 *  - rotIdeal / rotTol: rotation peak lead target and tolerance in ms
 */
export function gradeMetrics(m, settings) {
  const { sepIdeal, sepTol, strideIdeal, strideTol, rotIdeal, rotTol } = settings;
  return {
    headStability : clamp10(Math.round(1 + (m.headStabilityScore * 9))),       // 0..1 → 1..10
    separation    : centeredGrade(m.separationDeg,      sepIdeal,   sepTol,   sepTol),
    stride        : centeredGrade(m.stridePct * 100,    strideIdeal, strideTol, strideTol),
    weightTransfer: clamp10((m.weightShift / 0.25) * 10),                       // 0.25 ≈ strong shift → near 10
    rotationTiming: centeredGrade(m.rotationPeakLeadMs, rotIdeal,   rotTol,    rotTol)
  };
}

