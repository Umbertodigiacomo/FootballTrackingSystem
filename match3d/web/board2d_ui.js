/**
 * Match3D Studio — Synced Video + Interactive 2D Tactical Board & Coach Sandbox (100% Local, Zero API)
 *
 * Features:
 *  - Side-by-side Real Match Video + 60fps Interpolated FIFA 105x68m 2D Tactical Board
 *  - Bidirectional Play / Pause Sync (Spacebar, scrubber, frame step, speed selector)
 *  - Pause -> Instant Coach Sandbox:
 *      * Drag & drop ANY player pawn or the football (with ghost original marker & displacement arrow!)
 *      * Live What-If 'Zone Indifendibili' heatmap recomputed in real time (<1ms) as you move defenders!
 *      * Pro Drawing Tools: Solid Pass Arrow, Dashed Run Arrow, Tactical Zone Ellipse, Line, Freehand Pen, Text Note
 *      * Undo, Reset Pawns, Clear Drawings, Save Situation Bookmark to SQLite, Export Combined Split-Screen PNG
 */

const PITCH_L = 105.0;
const PITCH_W = 68.0;

const b2d = {
  board: null,            // loaded board JSON from /api/tactical/board/{match_id}
  matchId: null,
  isPaused: true,
  currentTime: 0,
  livePawns: [],          // [{id, team, num, label, x, y, origX, origY, hex, isGk, isBall, isRef, moved}]
  pawnsModified: false,
  drawings: [],           // [{type, color, ...}]
  undoStack: [],          // snapshots of {pawns, drawings}
  activeTool: 'move',     // 'move' | 'arrow' | 'run' | 'zone' | 'line' | 'pen' | 'text'
  activeColor: '#FACC15',
  draggingPawnId: null,
  draftDrawing: null,
  showCorridors: true,
  showLines: true,
  showWhatIfHeat: true,
  showPose: false,
  showLabels: true,
  pawnSize: 'M',          // 'S' (0.78) | 'M' (1.0) | 'L' (1.28)
  activeDeadBall: null,   // {t0, t1, type, label_it} when ball is out of play
  activeSetPieceHighlight: null, // {x, y, rx, ry, label} when jumping to a Set-Piece!
  activeSpFilter: 'ALL',
  _lastCueIdx: -1,
  rafId: null,
  padL: 34,
  padR: 34,
  padT: 32,
  padB: 28,
};

function fmtClock(sec) {
  const s = Math.max(0, Math.round(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

function getBoardTimeWindow() {
  const meta = b2d.board?.meta || {};
  const frames = b2d.board?.frames || [];
  const fullDur = Math.max(1, Number(meta.duration_sec || 1));
  if (meta.is_clip && meta.clip_start_sec != null && meta.clip_end_sec != null && meta.clip_end_sec > meta.clip_start_sec) {
    return { tStart: Number(meta.clip_start_sec), tEnd: Number(meta.clip_end_sec), span: Math.max(1, Number(meta.clip_end_sec) - Number(meta.clip_start_sec)), isClip: true };
  }
  if (frames.length >= 2) {
    const f0 = Number(frames[0].t || 0);
    const f1 = Number(frames[frames.length - 1].t || fullDur);
    if (f0 > 15 && f1 < fullDur - 15) {
      return { tStart: f0, tEnd: f1, span: Math.max(1, f1 - f0), isClip: true };
    }
  }
  return { tStart: 0, tEnd: fullDur, span: fullDur, isClip: false };
}

function contrastText(hex) {
  const h = (hex || '#ffffff').replace('#', '');
  if (h.length !== 6) return '#0f172a';
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  return 0.299 * r + 0.587 * g + 0.114 * b > 152 ? '#0f172a' : '#ffffff';
}

function getPitchMetrics(canvas) {
  const pw = canvas.width - b2d.padL - b2d.padR;
  const ph = canvas.height - b2d.padT - b2d.padB;
  return {
    pw,
    ph,
    toX: (xm) => b2d.padL + (xm / PITCH_L) * pw,
    toY: (ym) => b2d.padT + (ym / PITCH_W) * ph,
    fromX: (px) => Math.max(0, Math.min(PITCH_L, ((px - b2d.padL) / pw) * PITCH_L)),
    fromY: (py) => Math.max(0, Math.min(PITCH_W, ((py - b2d.padT) / ph) * PITCH_W)),
  };
}

function canvasClientToPitch(canvas, clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const sx = canvas.width / rect.width;
  const sy = canvas.height / rect.height;
  const cx = (clientX - rect.left) * sx;
  const cy = (clientY - rect.top) * sy;
  const m = getPitchMetrics(canvas);
  return { x: m.fromX(cx), y: m.fromY(cy), cx, cy };
}

// =========================================================================
// INTERPOLATED FRAME EXTRACTION FROM 2D BOARD STREAM
// =========================================================================
function buildPawnsAtTime(timeSec) {
  if (!b2d.board || !b2d.board.frames || !b2d.board.frames.length) return { pawns: [], frameInfo: null };
  const frames = b2d.board.frames;
  const meta = b2d.board.meta || {};

  // Binary search nearest frame pair bracketing timeSec
  let lo = 0, hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (frames[mid].t <= timeSec) lo = mid;
    else hi = mid - 1;
  }
  const f0 = frames[lo];
  const f1 = lo + 1 < frames.length ? frames[lo + 1] : f0;
  const dtSeg = f1 !== f0 ? f1.t - f0.t : 0;
  const canInterp = f1 !== f0 && f1.seg === f0.seg && dtSeg > 0 && dtSeg <= 4.5;
  const u = canInterp ? Math.max(0, Math.min(1, (timeSec - f0.t) / dtSeg)) : 0.0;
  const maxPlayerStep = Math.max(8.0, 13.5 * Math.max(0.2, dtSeg));
  const maxBallStep = Math.max(16.0, 36.0 * Math.max(0.2, dtSeg));

  const poseMap0 = f0.pose || {};
  const poseMap1 = f1.pose || {};
  const blendYaw = (pid) => {
    const p0 = poseMap0[pid];
    if (!p0) return { yaw: null, postureIdx: 0, blindExposed: 0 };
    const p1 = canInterp ? poseMap1[pid] : null;
    let yaw = p0[0];
    if (p1) {
      const r0 = (p0[0] * Math.PI) / 180, r1 = (p1[0] * Math.PI) / 180;
      const cx = (1 - u) * Math.cos(r0) + u * Math.cos(r1);
      const cy = (1 - u) * Math.sin(r0) + u * Math.sin(r1);
      yaw = (Math.atan2(cy, cx) * 180) / Math.PI;
    }
    return { yaw, postureIdx: p0[1] || 0, blindExposed: p0[2] || 0 };
  };

  const interpTeam = (list0, list1, teamKey, hex) => {
    const map1 = new Map();
    if (canInterp && list1) {
      for (const p of list1) map1.set(p[2], p);
    }
    const prefix = teamKey === 'team_left' ? 'L_' : 'R_';
    const out = [];
    for (const p of list0 || []) {
      const num = p[2];
      const lbl = p[3] || String(num);
      const q = map1.get(num);
      const okLerp = q && Math.hypot(q[0] - p[0], q[1] - p[1]) <= maxPlayerStep;
      const x = okLerp ? p[0] + u * (q[0] - p[0]) : p[0];
      const y = okLerp ? p[1] + u * (q[1] - p[1]) : p[1];
      const ps = blendYaw(`${prefix}${num}`);
      const isGhost = Boolean(p[4] === 1);
      out.push({
        id: `${teamKey}_${num}`,
        team: teamKey,
        num,
        label: lbl,
        x,
        y,
        origX: x,
        origY: y,
        hex,
        yaw: ps.yaw,
        postureIdx: ps.postureIdx,
        blindExposed: ps.blindExposed,
        isGk: false,
        isBall: false,
        isRef: false,
        isGhost,
        moved: false,
      });
    }
    return out;
  };

  const pawns = [
    ...interpTeam(f0.l, f1.l, 'team_left', meta.team_left_hex || '#6CABDD'),
    ...interpTeam(f0.r, f1.r, 'team_right', meta.team_right_hex || '#F8FAFC'),
  ];

  const addSingle = (p0, p1, id, team, num, hex, extra) => {
    if (!p0) return;
    const stepLim = extra.isBall ? maxBallStep : maxPlayerStep;
    const okLerp = canInterp && p1 && Math.hypot(p1[0] - p0[0], p1[1] - p0[1]) <= stepLim;
    const x = okLerp ? p0[0] + u * (p1[0] - p0[0]) : p0[0];
    const y = okLerp ? p0[1] + u * (p1[1] - p0[1]) : p0[1];
    pawns.push({
      id,
      team,
      num: p0[2] || num,
      label: p0[3] || (extra.isRef ? 'REF' : extra.isBall ? '' : 'GK'),
      x,
      y,
      origX: x,
      origY: y,
      hex,
      isGk: Boolean(extra.isGk),
      isBall: Boolean(extra.isBall),
      isRef: Boolean(extra.isRef),
      moved: false,
    });
  };

  addSingle(f0.gkl, f1.gkl, 'gk_left', 'team_left', 1, meta.gk_left_hex || '#22C55E', { isGk: true });
  addSingle(f0.gkr, f1.gkr, 'gk_right', 'team_right', 1, meta.gk_right_hex || '#F97316', { isGk: true });
  addSingle(f0.ref, f1.ref, 'referee', 'referee', 0, '#18181B', { isRef: true });

  // Check if current timestamp falls inside a detected Out-of-Play / Dead-Ball restart segment
  b2d.activeDeadBall = null;
  const restarts = b2d.board.ball_restarts || [];
  for (const rst of restarts) {
    if (timeSec >= rst.t0 && timeSec <= rst.t1) {
      b2d.activeDeadBall = rst;
      break;
    }
  }

  // Prefer ultra-crisp 25/50Hz native ball_hires stream when present, fallback to frame ball!
  const bh = b2d.board.ball_hires;
  const ballTrail = [];
  if (bh && bh.length >= 2) {
    let blo = 0, bhi = bh.length - 1;
    while (blo < bhi) {
      const bm = (blo + bhi + 1) >> 1;
      if (bh[bm][0] <= timeSec) blo = bm;
      else bhi = bm - 1;
    }
    const b0 = bh[blo];
    const b1 = blo + 1 < bh.length ? bh[blo + 1] : b0;
    const bdt = b1[0] - b0[0];
    // Respect genuine Out-of-Play dead-ball pauses (do not show phantom ball across >1.2s gap!)
    const inGap = (bdt > 1.25 && timeSec > b0[0] + 0.25 && timeSec < b1[0] - 0.25);
    if (inGap && !b2d.activeDeadBall) {
      b2d.activeDeadBall = { t0: b0[0], t1: b1[0], type: 'OUT_OF_PLAY', label_it: 'Palla Fuori / Rimessa' };
    }
    let bx = b0[1], by = b0[2], bz = b0.length >= 4 ? (b0[3] || 0) : 0;
    if (!inGap && bdt > 0 && bdt <= 1.25 && Math.abs(timeSec - b0[0]) <= 1.25) {
      const bu = Math.max(0, Math.min(1, (timeSec - b0[0]) / bdt));
      if (Math.hypot(b1[1] - b0[1], b1[2] - b0[2]) <= Math.max(12.0, 36.0 * bdt)) {
        bx = b0[1] + bu * (b1[1] - b0[1]);
        by = b0[2] + bu * (b1[2] - b0[2]);
        const z0 = b0.length >= 4 ? (b0[3] || 0) : 0;
        const z1 = b1.length >= 4 ? (b1[3] || 0) : 0;
        bz = z0 + bu * (z1 - z0);
      }
    }
    if (!inGap && !b2d.activeDeadBall && Math.abs(timeSec - b0[0]) <= 1.5) {
      pawns.push({
        id: 'ball',
        team: 'ball',
        num: 0,
        label: '',
        x: bx,
        y: by,
        z: bz,
        origX: bx,
        origY: by,
        hex: '#FACC15',
        isGk: false,
        isBall: true,
        isRef: false,
        moved: false,
      });
      for (let k = blo; k >= 0; k--) {
        if (timeSec - bh[k][0] > 1.2) break;
        ballTrail.push([bh[k][1], bh[k][2]]);
        if (ballTrail.length >= 16) break;
      }
      ballTrail.reverse();
      ballTrail.push([bx, by]);
    }
  } else {
    addSingle(f0.b, f1.b, 'ball', 'ball', 0, '#FACC15', { isBall: true });
    for (let k = lo; k >= 0; k--) {
      const fk = frames[k];
      if (fk.seg !== f0.seg || timeSec - fk.t > 1.4) break;
      if (fk.b) ballTrail.push([fk.b[0], fk.b[1]]);
      if (ballTrail.length >= 10) break;
    }
    ballTrail.reverse();
    const curBall = pawns.find((p) => p.isBall);
    if (curBall) ballTrail.push([curBall.x, curBall.y]);
  }
  b2d.ballTrail = ballTrail;

  return { pawns, frameInfo: f0 };
}

// =========================================================================
// LIVE WHAT-IF UNDEFENDABLE SPACES ENGINE (REAL-TIME IN JS < 1ms!)
// Updates LIVE as the coach drags any player pawn on the frozen board!
// =========================================================================
function computeLiveWhatIfHeatmap(pawns, defTeamKey) {
  const defPts = pawns.filter((p) => p.team === defTeamKey && !p.isGk && !p.isBall && !p.isRef);
  const attPts = pawns.filter((p) => p.team !== defTeamKey && p.team !== 'referee' && p.team !== 'ball' && !p.isGk);
  if (defPts.length < 4) return null;

  // Determine which goal the defending team is defending (closest goal to median defender x)
  const xs = defPts.map((p) => p.x).sort((a, b) => a - b);
  const medX = xs[xs.length >> 1];
  const defIsRight = medX >= PITCH_L * 0.5;
  const backX = defIsRight ? xs[Math.min(xs.length - 1, Math.floor(xs.length * 0.85))] : xs[Math.max(0, Math.floor(xs.length * 0.15))];
  const frontX = defIsRight ? xs[Math.max(0, Math.floor(xs.length * 0.15))] : xs[Math.min(xs.length - 1, Math.floor(xs.length * 0.85))];
  const midX = 0.5 * (backX + frontX);

  // Pinning count per defender (attackers within 9.5m)
  const pin = defPts.map((d) => {
    let s = 0;
    for (const a of attPts) {
      const dist = Math.hypot(a.x - d.x, a.y - d.y);
      if (dist < 10.0) s += (1 - dist / 10.0);
    }
    return Math.min(2.0, s);
  });

  const nx = 30, ny = 19;
  const grid = new Array(ny);
  for (let r = 0; r < ny; r++) {
    const row = new Float32Array(nx);
    const gy = 1.8 + (r / (ny - 1)) * (PITCH_W - 3.6);
    const isHS = (gy >= 13.84 && gy <= 24.84) || (gy >= 43.16 && gy <= 54.16);
    const laneW = isHS ? 1.14 : (gy > 24.84 && gy < 43.16 ? 1.02 : 0.88);
    for (let c = 0; c < nx; c++) {
      const gx = 1.8 + (c / (nx - 1)) * (PITCH_L - 3.6);
      // Only score spaces in the progressive zone ahead of front pressing line toward defending goal
      const progDist = defIsRight ? (gx - (frontX - 6)) : ((frontX + 6) - gx);
      if (progDist < -4) {
        row[c] = 0;
        continue;
      }
      let d1 = 999, d2 = 999, i1 = 0;
      for (let k = 0; k < defPts.length; k++) {
        const dist = Math.hypot(gx - defPts[k].x, gy - defPts[k].y);
        if (dist < d1) {
          d2 = d1;
          d1 = dist;
          i1 = k;
        } else if (dist < d2) {
          d2 = dist;
        }
      }
      const R = 1 / (1 + Math.exp(-(d1 - 5.3) / 1.85));
      const coverGap = Math.max(0, Math.min(1, (d2 - 7.5) / 8.5));
      const pinDil = Math.min(1, pin[i1] * 0.55);
      const between = defIsRight ? (gx >= midX - 2 && gx <= backX + 2) : (gx <= midX + 2 && gx >= backX - 2);
      const behind = defIsRight ? (gx > backX + 2 && gx < Math.min(103, backX + 14)) : (gx < backX - 2 && gx > Math.max(2, backX - 14));
      const lineBonus = between ? 1.0 : (behind ? 0.88 : 0.32);
      const D = 0.42 * coverGap + 0.30 * pinDil + 0.28 * lineBonus;
      const xProg = 1 / (1 + Math.exp(-progDist / 5.5));
      const goalX = defIsRight ? PITCH_L : 0;
      const goalD = Math.hypot(goalX - gx, PITCH_W * 0.5 - gy);
      const prox = 0.65 + 0.40 * Math.exp(-((goalD / 36) ** 2));
      row[c] = Math.max(0, Math.min(1, R * (0.4 + 0.6 * D) * xProg * laneW * prox));
    }
    grid[r] = row;
  }
  return { grid, nx, ny, backX, midX, frontX, defIsRight };
}

function heatRGBA(val) {
  if (val < 0.22) return 'rgba(0,0,0,0)';
  const t = (val - 0.22) / 0.78;
  const r = 255;
  const g = Math.round(215 - 175 * t);
  const b = Math.round(45 * (1 - t));
  const a = 0.16 + 0.52 * t;
  return `rgba(${r},${g},${b},${a.toFixed(3)})`;
}

// =========================================================================
// MAIN 2D TACTICAL BOARD RENDERER
// =========================================================================
function renderBoard2D() {
  const canvas = document.getElementById('b2dCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const m = getPitchMetrics(canvas);
  const { pw, ph, toX, toY } = m;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#08101c';
  ctx.fillRect(0, 0, W, H);

  // 1. FIFA Mowed Grass Stripes
  const nStripes = 18;
  const sw = pw / nStripes;
  for (let i = 0; i < nStripes; i++) {
    ctx.fillStyle = i % 2 === 0 ? '#163f28' : '#133622';
    ctx.fillRect(b2d.padL + i * sw, b2d.padT, sw + 0.6, ph);
  }

  // 2. Live What-If Undefendable Spaces Heatmap!
  const frameInfo = b2d._lastFrameInfo;
  const defTeamKey = frameInfo?.def_team || 'team_right';
  let liveStruct = null;
  if (b2d.showWhatIfHeat && b2d.livePawns.length >= 8) {
    liveStruct = computeLiveWhatIfHeatmap(b2d.livePawns, defTeamKey);
    if (liveStruct) {
      const off = document.createElement('canvas');
      off.width = liveStruct.nx;
      off.height = liveStruct.ny;
      const octx = off.getContext('2d');
      for (let r = 0; r < liveStruct.ny; r++) {
        for (let c = 0; c < liveStruct.nx; c++) {
          octx.fillStyle = heatRGBA(liveStruct.grid[r][c]);
          octx.fillRect(c, r, 1, 1);
        }
      }
      ctx.save();
      ctx.filter = 'blur(8px)';
      ctx.drawImage(off, b2d.padL, b2d.padT, pw, ph);
      ctx.restore();
    }
  }

  // 3. Guardiola 5 Positional Corridors
  if (b2d.showCorridors) {
    ctx.save();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
    ctx.setLineDash([5, 5]);
    ctx.lineWidth = 1;
    for (const ly of [13.84, 24.84, 43.16, 54.16]) {
      ctx.beginPath();
      ctx.moveTo(b2d.padL, toY(ly));
      ctx.lineTo(b2d.padL + pw, toY(ly));
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.font = '600 9.5px -apple-system, sans-serif';
    ctx.fillStyle = 'rgba(226, 232, 240, 0.36)';
    for (const [y, lbl] of [[6.9, 'FL'], [19.3, 'HSL'], [34, 'CENTRO'], [48.7, 'HSR'], [61.1, 'FR']]) {
      ctx.fillText(lbl, b2d.padL + 6, toY(y) + 3);
    }
    ctx.restore();
  }

  // 4. FIFA Pitch Lines
  ctx.save();
  ctx.strokeStyle = 'rgba(241, 245, 249, 0.84)';
  ctx.lineWidth = 1.6;
  ctx.strokeRect(b2d.padL, b2d.padT, pw, ph);
  ctx.beginPath();
  ctx.moveTo(toX(52.5), b2d.padT);
  ctx.lineTo(toX(52.5), b2d.padT + ph);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(toX(52.5), toY(34), (9.15 / PITCH_L) * pw, 0, Math.PI * 2);
  ctx.stroke();
  const paY1 = toY(34 - 20.16), paH = (40.32 / PITCH_W) * ph, paW = (16.5 / PITCH_L) * pw;
  const gaY1 = toY(34 - 9.16), gaH = (18.32 / PITCH_W) * ph, gaW = (5.5 / PITCH_L) * pw;
  ctx.strokeRect(b2d.padL, paY1, paW, paH);
  ctx.strokeRect(b2d.padL + pw - paW, paY1, paW, paH);
  ctx.strokeRect(b2d.padL, gaY1, gaW, gaH);
  ctx.strokeRect(b2d.padL + pw - gaW, gaY1, gaW, gaH);
  const gY1 = toY(34 - 3.66), gH = (7.32 / PITCH_W) * ph;
  ctx.strokeRect(b2d.padL - 8, gY1, 8, gH);
  ctx.strokeRect(b2d.padL + pw, gY1, 8, gH);
  ctx.restore();

  // 5. Dynamic Defensive & Midfield Line Guides (automatically move when pawns are dragged!)
  if (b2d.showLines && (liveStruct || frameInfo)) {
    const bx = liveStruct ? liveStruct.backX : frameInfo?.back_x;
    const mx = liveStruct ? liveStruct.midX : frameInfo?.mid_x;
    const drawGuide = (xm, col, lbl, dy) => {
      if (xm == null) return;
      ctx.save();
      ctx.strokeStyle = col;
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(toX(xm), b2d.padT);
      ctx.lineTo(toX(xm), b2d.padT + ph);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = col;
      ctx.font = '700 10px -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(lbl, toX(xm), b2d.padT + ph + dy);
      ctx.restore();
    };
    drawGuide(bx, 'rgba(248, 113, 113, 0.92)', `Difesa (${bx.toFixed(1)}m)`, 15);
    drawGuide(mx, 'rgba(251, 191, 36, 0.85)', `Centrocampo (${mx.toFixed(1)}m)`, -6);
  }

  // 5b. Subtle Camera Viewport FOV Polygon (shows exact pitch region visible in camera vs off-screen ghost area!)
  const fovPoly = b2d._lastFrameInfo?.fov;
  if (fovPoly && fovPoly.length >= 3) {
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(toX(fovPoly[0][0]), toY(fovPoly[0][1]));
    for (let k = 1; k < fovPoly.length; k++) {
      ctx.lineTo(toX(fovPoly[k][0]), toY(fovPoly[k][1]));
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(255, 255, 255, 0.045)';
    ctx.fill();
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.34)';
    ctx.lineWidth = 1.3;
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();
  }

  // 6. Coach Drawings (Zones first so pawns remain crisp on top!)
  const allDrawings = b2d.draftDrawing ? [...b2d.drawings, b2d.draftDrawing] : b2d.drawings;
  for (const d of allDrawings) {
    if (d.type === 'zone') drawAnnotation(ctx, d, toX, toY);
  }
  for (const d of allDrawings) {
    if (d.type !== 'zone') drawAnnotation(ctx, d, toX, toY);
  }

  // 7. Ghost Original Positions & Dashed Displacement Arrows for Moved Pawns!
  for (const p of b2d.livePawns) {
    if (!p.moved) continue;
    const ox = toX(p.origX), oy = toY(p.origY);
    const nx = toX(p.x), ny = toY(p.y);
    ctx.save();
    ctx.strokeStyle = 'rgba(250, 204, 21, 0.72)';
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(ox, oy);
    ctx.lineTo(nx, ny);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(ox, oy, p.isBall ? 5 : 9, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.45)';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();
  }

  // 7b. Set-Piece Highlight Target Zone (when jumping to a Corner / Free Kick / Goal Kick / Throw-In!)
  if (b2d.activeSetPieceHighlight) {
    const hz = b2d.activeSetPieceHighlight;
    const hcx = toX(hz.x), hcy = toY(hz.y);
    const hrx = Math.max(24, (hz.rx / PITCH_L) * pw);
    const hry = Math.max(20, (hz.ry / PITCH_W) * ph);
    ctx.save();
    ctx.beginPath();
    ctx.ellipse(hcx, hcy, hrx, hry, 0, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(250, 204, 21, 0.16)';
    ctx.fill();
    ctx.setLineDash([7, 4]);
    ctx.strokeStyle = '#fde047';
    ctx.lineWidth = 2.4;
    ctx.stroke();
    ctx.setLineDash([]);
    if (hz.label) {
      ctx.font = '800 11px Inter, system-ui, sans-serif';
      const lw = ctx.measureText(hz.label).width;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.90)';
      ctx.fillRect(hcx - lw / 2 - 7, hcy - hry - 22, lw + 14, 18);
      ctx.strokeStyle = '#fde047';
      ctx.lineWidth = 1.2;
      ctx.strokeRect(hcx - lw / 2 - 7, hcy - hry - 22, lw + 14, 18);
      ctx.fillStyle = '#fde047';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(hz.label, hcx, hcy - hry - 13);
    }
    ctx.restore();
  }

  // 7c. Smooth Ball Comet Trail (last ~1.4s of pass/dribble motion, hidden if coach moved ball)
  if (b2d.ballTrail && b2d.ballTrail.length >= 2 && !b2d.pawnsModified) {
    ctx.save();
    for (let k = 1; k < b2d.ballTrail.length; k++) {
      const a = b2d.ballTrail[k - 1];
      const b = b2d.ballTrail[k];
      if (Math.hypot(b[0] - a[0], b[1] - a[1]) > 22.0) continue;
      const frac = k / (b2d.ballTrail.length - 1);
      ctx.strokeStyle = `rgba(250, 204, 21, ${(0.12 + 0.58 * frac).toFixed(2)})`;
      ctx.lineWidth = 1.5 + 2.8 * frac;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(toX(a[0]), toY(a[1]));
      ctx.lineTo(toX(b[0]), toY(b[1]));
      ctx.stroke();
    }
    ctx.restore();
  }

  // 8. Draw Player Pawns, Goalkeepers, Referee, and Football!
  // Crisp proportionally-scaled pawns (1200x780 canvas -> ~10.8 px/m; M=10.5px = ~0.97m radius,
  // S=8.2px = ~0.75m ultra-compact anti-overlap, L=13.5px presentation mode!)
  const pScale = b2d.pawnSize === 'S' ? 0.78 : b2d.pawnSize === 'L' ? 1.28 : 1.0;
  const basePlayerR = 10.5 * pScale;
  const baseRefR = 8.0 * pScale;
  const baseBallR = 6.2 * pScale;
  const numFontPx = Math.max(8, Math.round(9.5 * pScale));
  const lblFontPx = Math.max(8.5, Math.round(9.5 * pScale));

  // Track placed pawn circles + label boxes to prevent overlapping player names!
  const pawnBoxes = b2d.livePawns
    .filter((p) => !p.isBall)
    .map((p) => ({ x: toX(p.x), y: toY(p.y), r: (p.isRef ? baseRefR : basePlayerR) + 2 }));
  const placedLabels = [];

  for (const p of b2d.livePawns) {
    const px = toX(p.x), py = toY(p.y);
    ctx.save();
    if (p.isBall) {
      const bz = p.z || 0;
      const liftPx = bz > 0.4 ? Math.min(22, bz * 2.6) : 0;
      const ballR = baseBallR + (bz > 0.4 ? Math.min(4.2, bz * 0.45) : 0);
      // Ground shadow when ball is in 3D aerial flight!
      if (bz > 0.4) {
        ctx.beginPath();
        ctx.ellipse(px, py + 2, Math.max(3.5, baseBallR - bz * 0.22), Math.max(2.2, 3.6 - bz * 0.10), 0, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(0, 0, 0, 0.44)';
        ctx.fill();
      }
      // Glowing football (lifted subtly when aerial)
      ctx.shadowColor = bz > 0.8 ? '#38bdf8' : '#facc15';
      ctx.shadowBlur = 9;
      ctx.beginPath();
      ctx.arc(px, py - liftPx, ballR, 0, Math.PI * 2);
      ctx.fillStyle = '#fde047';
      ctx.fill();
      ctx.lineWidth = 1.8;
      ctx.strokeStyle = bz > 0.8 ? '#0284c7' : '#0f172a';
      ctx.stroke();
      if (bz >= 1.5) {
        ctx.shadowBlur = 0;
        ctx.font = '800 10px Inter, system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillStyle = '#38bdf8';
        ctx.fillText(`↑${bz.toFixed(0)}m`, px, py - liftPx - ballR - 5);
      }
      ctx.restore();
      continue;
    }

    const r = p.isRef ? baseRefR : basePlayerR;
    // Directional Body Orientation Cone & Blind-Side Threat Cone (when Pose data is present!)
    if (b2d.showPose && !p.isRef && p.yaw !== null && p.yaw !== undefined) {
      const radYaw = (p.yaw * Math.PI) / 180;
      // Blind-side rear threat wedge when an attacker is behind defender's shoulders!
      if (p.blindExposed) {
        const blindRad = radYaw + Math.PI;
        const coneR = r + 26 * pScale;
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.arc(px, py, coneR, blindRad - 0.85, blindRad + 0.85);
        ctx.closePath();
        ctx.fillStyle = 'rgba(239, 68, 68, 0.20)';
        ctx.fill();
        ctx.strokeStyle = 'rgba(248, 113, 113, 0.50)';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      // Forward body-facing direction chevron on pawn rim
      const tipX = px + Math.cos(radYaw) * (r + 5.5);
      const tipY = py + Math.sin(radYaw) * (r + 5.5);
      const b1X = px + Math.cos(radYaw + 0.42) * (r - 1);
      const b1Y = py + Math.sin(radYaw + 0.42) * (r - 1);
      const b2X = px + Math.cos(radYaw - 0.42) * (r - 1);
      const b2Y = py + Math.sin(radYaw - 0.42) * (r - 1);
      ctx.beginPath();
      ctx.moveTo(tipX, tipY);
      ctx.lineTo(b1X, b1Y);
      ctx.lineTo(b2X, b2Y);
      ctx.closePath();
      ctx.fillStyle = p.postureIdx === 2 ? '#38bdf8' : '#fde047';
      ctx.fill();
    }

    // Highlight halo if moved or currently dragged
    if (p.id === b2d.draggingPawnId) {
      ctx.beginPath();
      ctx.arc(px, py, r + 4.5, 0, Math.PI * 2);
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2.2;
      ctx.stroke();
    } else if (p.moved) {
      ctx.beginPath();
      ctx.arc(px, py, r + 2.8, 0, Math.PI * 2);
      ctx.strokeStyle = '#facc15';
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }

    if (p.isGhost && !p.moved) {
      ctx.globalAlpha = 0.48;
    }
    ctx.shadowColor = 'rgba(0,0,0,0.42)';
    ctx.shadowBlur = p.isGhost ? 0 : 4;
    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.fillStyle = p.hex;
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.lineWidth = p.isGhost ? 1.8 : 1.6;
    if (p.isGhost) ctx.setLineDash([3, 2]);
    ctx.strokeStyle = p.isGhost ? '#e2e8f0' : (p.isGk ? '#fde047' : '#0f172a');
    ctx.stroke();
    if (p.isGhost) ctx.setLineDash([]);

    // Jersey number inside pawn
    ctx.fillStyle = contrastText(p.hex);
    ctx.font = `800 ${numFontPx}px -apple-system, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(p.isRef ? 'R' : String(p.num), px, py + 0.5);
    ctx.restore();
  }

  // 8b. Draw Player Labels in a second pass with smart anti-collision placement (below -> above -> right -> left)
  if (b2d.showLabels) {
    ctx.save();
    ctx.font = `700 ${lblFontPx}px -apple-system, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const lh = lblFontPx + 3.5;
    const overlaps = (bx, by, bw, bh, selfPx, selfPy) => {
      for (const pb of pawnBoxes) {
        if (Math.hypot(pb.x - selfPx, pb.y - selfPy) < 1.0) continue;
        const cx = Math.max(bx, Math.min(pb.x, bx + bw));
        const cy = Math.max(by, Math.min(pb.y, by + bh));
        if ((pb.x - cx) ** 2 + (pb.y - cy) ** 2 < pb.r * pb.r) return true;
      }
      for (const lb of placedLabels) {
        if (bx < lb.x + lb.w && bx + bw > lb.x && by < lb.y + lb.h && by + bh > lb.y) return true;
      }
      return false;
    };

    for (const p of b2d.livePawns) {
      if (p.isBall || p.isRef || !p.label || !isNaN(Number(p.label))) continue;
      const px = toX(p.x), py = toY(p.y);
      const r = basePlayerR;
      const tw = ctx.measureText(p.label).width;
      const bw = tw + 6;
      const candidates = [
        { x: px - bw / 2, y: py + r + 2 },             // below (default)
        { x: px - bw / 2, y: py - r - lh - 2 },        // above
        { x: px + r + 3,  y: py - lh / 2 },            // right
        { x: px - r - bw - 3, y: py - lh / 2 },        // left
      ];
      let chosen = candidates[0];
      for (const cand of candidates) {
        if (!overlaps(cand.x, cand.y, bw, lh, px, py)) {
          chosen = cand;
          break;
        }
      }
      placedLabels.push({ x: chosen.x, y: chosen.y, w: bw, h: lh });
      ctx.fillStyle = 'rgba(9, 17, 29, 0.78)';
      ctx.fillRect(chosen.x, chosen.y, bw, lh);
      ctx.fillStyle = '#f1f5f9';
      ctx.fillText(p.label, chosen.x + bw / 2, chosen.y + lh / 2 + 0.5);
    }
    ctx.restore();
  }

  // Top Header Overlay inside Canvas
  const meta = b2d.board?.meta || {};
  ctx.save();
  ctx.font = '700 13px -apple-system, sans-serif';
  ctx.fillStyle = '#e2e8f0';
  ctx.fillText(`${meta.team_left || 'Casa'} (SX) vs ${meta.team_right || 'Ospite'} (DX)  •  ⏱ ${fmtClock(b2d.currentTime)}`, b2d.padL, 20);
  if (b2d.activeDeadBall && !b2d.pawnsModified) {
    const pillTxt = `⏸ PALLA FUORI — ${(b2d.activeDeadBall.label_it || 'RIPRESA').toUpperCase()}`;
    ctx.font = '800 12px -apple-system, sans-serif';
    const pwTxt = ctx.measureText(pillTxt).width + 22;
    const rx = W / 2 - pwTxt / 2;
    ctx.fillStyle = 'rgba(245, 158, 11, 0.22)';
    ctx.strokeStyle = 'rgba(250, 204, 21, 0.78)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(rx, 4, pwTxt, 22, 11);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#fde047';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(pillTxt, W / 2, 15);
  }
  if (b2d.pawnsModified) {
    ctx.fillStyle = '#facc15';
    ctx.textAlign = 'right';
    ctx.fillText('⚡ SIMULAZIONE WHAT-IF ATTIVA (Pedine spostate)', W - b2d.padR, 20);
  }
  ctx.restore();
}

function drawAnnotation(ctx, d, toX, toY) {
  ctx.save();
  ctx.strokeStyle = d.color || '#FACC15';
  ctx.fillStyle = d.color || '#FACC15';
  ctx.lineWidth = d.type === 'pen' ? 3 : 3.2;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  if (d.type === 'arrow' || d.type === 'run') {
    const x1 = toX(d.x1), y1 = toY(d.y1), x2 = toX(d.x2), y2 = toY(d.y2);
    const ang = Math.atan2(y2 - y1, x2 - x1);
    if (d.type === 'run') ctx.setLineDash([7, 5]);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.setLineDash([]);
    const hl = 12;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - hl * Math.cos(ang - 0.42), y2 - hl * Math.sin(ang - 0.42));
    ctx.lineTo(x2 - hl * Math.cos(ang + 0.42), y2 - hl * Math.sin(ang + 0.42));
    ctx.closePath();
    ctx.fill();
  } else if (d.type === 'line') {
    ctx.beginPath();
    ctx.moveTo(toX(d.x1), toY(d.y1));
    ctx.lineTo(toX(d.x2), toY(d.y2));
    ctx.stroke();
  } else if (d.type === 'zone') {
    const cx = toX((d.x1 + d.x2) * 0.5);
    const cy = toY((d.y1 + d.y2) * 0.5);
    const rx = Math.max(8, Math.abs(toX(d.x2) - toX(d.x1)) * 0.5);
    const ry = Math.max(8, Math.abs(toY(d.y2) - toY(d.y1)) * 0.5);
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
    ctx.globalAlpha = 0.24;
    ctx.fill();
    ctx.globalAlpha = 0.92;
    ctx.setLineDash([6, 4]);
    ctx.lineWidth = 2.2;
    ctx.stroke();
    ctx.setLineDash([]);
  } else if (d.type === 'pen' && d.pts && d.pts.length >= 2) {
    ctx.beginPath();
    ctx.moveTo(toX(d.pts[0][0]), toY(d.pts[0][1]));
    for (let i = 1; i < d.pts.length; i++) {
      ctx.lineTo(toX(d.pts[i][0]), toY(d.pts[i][1]));
    }
    ctx.stroke();
  } else if (d.type === 'text' && d.text) {
    const tx = toX(d.x), ty = toY(d.y);
    ctx.font = '700 13px -apple-system, sans-serif';
    const w = ctx.measureText(d.text).width;
    ctx.fillStyle = 'rgba(9, 17, 29, 0.88)';
    ctx.fillRect(tx - w / 2 - 7, ty - 11, w + 14, 22);
    ctx.strokeStyle = d.color || '#FACC15';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(tx - w / 2 - 7, ty - 11, w + 14, 22);
    ctx.fillStyle = d.color || '#FACC15';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(d.text, tx, ty);
  }
  ctx.restore();
}

// =========================================================================
// PLAYBACK & SYNC LOOP (60fps Video <-> 2D Tactical Board)
// =========================================================================
function syncFromTime(t, forceRebuildPawns = false) {
  const win = getBoardTimeWindow();
  const tClamped = Math.max(win.tStart, Math.min(win.tEnd, t));
  b2d.currentTime = tClamped;
  const slider = document.getElementById('b2dSlider');
  const curEl = document.getElementById('b2dTimeCur');
  if (curEl) curEl.textContent = fmtClock(tClamped);
  if (slider && document.activeElement !== slider) {
    slider.value = String(Math.round(((tClamped - win.tStart) / win.span) * 1000));
  }

  if (forceRebuildPawns || !b2d.pawnsModified) {
    const { pawns, frameInfo } = buildPawnsAtTime(tClamped);
    b2d.livePawns = pawns;
    b2d._lastFrameInfo = frameInfo;
    if (forceRebuildPawns) b2d.pawnsModified = false;
    updateFormationBadge(frameInfo);
  }
  updateLiveTacticalPanel(tClamped);
  renderBoard2D();
}

function updateFormationBadge(fi) {
  const el = document.getElementById('b2dFormBadge');
  if (!el || !fi) return;
  const meta = b2d.board?.meta || {};
  const dName = fi.def_team === 'team_left' ? meta.team_left : meta.team_right;
  el.textContent = `🛡️ ${dName}: ${fi.def_form} (${fi.block_h}) • Gap Dif-Cen ${fi.gap_dm}m`;
}

function updateModeStatusPill() {
  const pill = document.getElementById('b2dStatusPill');
  const playBtn = document.getElementById('b2dPlayBtn');
  if (b2d.isPaused) {
    if (pill) {
      pill.className = 'b2d-status paused';
      pill.textContent = '🟡 IN PAUSA — Trascina le pedine o disegna sulla lavagna!';
    }
    if (playBtn) playBtn.textContent = '▶ Play';
  } else {
    if (pill) {
      pill.className = 'b2d-status playing';
      pill.textContent = '🟢 SYNC LIVE (Video ↔ Lavagna 2D)';
    }
    if (playBtn) playBtn.textContent = '⏸ Pausa';
  }
}

function b2dAnimLoop() {
  const video = document.getElementById('b2dVideo');
  const view = document.getElementById('board2dView');
  if (view && view.style.display !== 'none' && video && !video.paused && !video.ended) {
    const win = getBoardTimeWindow();
    if (win.isClip && video.currentTime >= win.tEnd - 0.05) {
      video.pause();
      video.currentTime = win.tEnd;
      b2d.isPaused = true;
      updateModeStatusPill();
      syncFromTime(win.tEnd, true);
    } else {
      syncFromTime(video.currentTime, true);
    }
  }
  b2d.rafId = requestAnimationFrame(b2dAnimLoop);
}

function togglePlayPause() {
  const video = document.getElementById('b2dVideo');
  if (!video) return;
  if (video.paused) {
    // Resuming play clears temporary dragged offsets & set-piece highlight so live sync is exact
    b2d.pawnsModified = false;
    b2d.activeSetPieceHighlight = null;
    b2d.isPaused = false;
    video.play().catch(() => {});
  } else {
    video.pause();
    b2d.isPaused = true;
    syncFromTime(video.currentTime, false);
  }
  updateModeStatusPill();
}

function pauseForEditing() {
  const video = document.getElementById('b2dVideo');
  if (video && !video.paused) {
    video.pause();
  }
  b2d.isPaused = true;
  updateModeStatusPill();
}

function pushUndoSnapshot() {
  b2d.undoStack.push({
    pawns: b2d.livePawns.map((p) => ({ ...p })),
    drawings: JSON.parse(JSON.stringify(b2d.drawings)),
    pawnsModified: b2d.pawnsModified,
  });
  if (b2d.undoStack.length > 40) b2d.undoStack.shift();
}

// =========================================================================
// OPEN MATCH IN SYNCED 2D BOARD VIEW
// =========================================================================
export async function openBoard2DMatch(matchId, seekSec = null, fromBundleName = null, bookmarkId = null) {
  document.body.classList.remove('mode-studio');
  document.body.classList.add('mode-home');
  document.getElementById('homeView').style.display = 'none';
  document.getElementById('studioView').style.display = 'none';
  document.getElementById('tacticalView').style.display = 'none';
  document.getElementById('board2dView').style.display = 'block';
  window.scrollTo({ top: 0, behavior: 'instant' });

  const url = fromBundleName
    ? `/api/tactical/board-from-bundle/${encodeURIComponent(fromBundleName)}`
    : `/api/tactical/board/${encodeURIComponent(matchId)}`;

  const res = await fetch(url);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    alert(err.detail || 'Impossibile aprire la Lavagna 2D per questa partita.');
    return;
  }
  const data = await res.json();
  b2d.board = data;
  b2d.matchId = data.match_id;
  b2d.drawings = [];
  b2d.undoStack = [];
  b2d.pawnsModified = false;
  b2d.activeSetPieceHighlight = null;
  b2d.activeSpFilter = 'ALL';
  b2d._lastCueIdx = -1;
  b2d.isPaused = true;

  const meta = data.meta || {};
  const win = getBoardTimeWindow();
  const clipTag = win.isClip ? ` · Clip ${fmtClock(win.tStart)}–${fmtClock(win.tEnd)}` : '';
  document.getElementById('b2dMatchTitle').textContent = (meta.match_title || meta.video_name || 'Lavagna Tattica 2D') + clipTag;
  document.getElementById('b2dTimeTot').textContent = fmtClock(win.tEnd);

  // Load real match video synced via HTTP Range streaming!
  const video = document.getElementById('b2dVideo');
  const bmObj = bookmarkId ? (data.bookmarks || []).find((b) => b.bookmark_id === bookmarkId) : null;
  const startT = bmObj ? bmObj.time_sec : (seekSec != null ? seekSec : (data.frames?.[0]?.t ?? win.tStart));
  const vUrl = `/api/video-stream?path=${encodeURIComponent(meta.video_path || '')}`;
  const onMeta = () => {
    try { video.currentTime = startT; } catch (_) {}
    if (!bmObj) syncFromTime(startT, true);
  };
  video.addEventListener('loadedmetadata', onMeta, { once: true });
  video.src = vUrl;
  video.load();
  video.pause();

  syncFromTime(startT, true);
  if (bmObj) {
    b2d.currentTime = bmObj.time_sec;
    b2d.livePawns = bmObj.pawns.map((p) => ({ ...p }));
    b2d.drawings = JSON.parse(JSON.stringify(bmObj.drawings || []));
    b2d.pawnsModified = b2d.livePawns.some((p) => p.moved);
    renderBoard2D();
  }
  updateModeStatusPill();
  renderBoardTimelineMarkers();
  renderMatchSummaryBox();
  renderSetPiecesPanel('ALL');
  updateLiveTacticalPanel(startT, true);
  renderBoardEpisodesList();
  renderBoardBookmarksList();
  populateBoardMatchDropdown();

  if (!b2d.rafId) b2d.rafId = requestAnimationFrame(b2dAnimLoop);
}

async function populateBoardMatchDropdown() {
  const sel = document.getElementById('b2dMatchSelect');
  if (!sel) return;
  try {
    const res = await fetch('/api/tactical/matches?limit=150');
    const data = await res.json();
    const withBoards = (data.matches || []).filter((m) => m.status === 'done' && m.board_path);
    sel.innerHTML = withBoards
      .map((m) => `<option value="${m.match_id}" ${m.match_id === b2d.matchId ? 'selected' : ''}>${m.match_title} (${m.fps}fps)</option>`)
      .join('');
  } catch (_) {}
}

function renderBoardTimelineMarkers() {
  const wrap = document.getElementById('b2dMarkers');
  if (!wrap || !b2d.board) return;
  const win = getBoardTimeWindow();
  const dots = [];
  for (const ep of b2d.board.episodes || []) {
    const pct = Math.max(0, Math.min(100, ((ep.t_start - win.tStart) / win.span) * 100));
    dots.push(`<span class="b2d-dot ep" style="left:${pct}%" title="⚡ ${fmtClock(ep.t_start)} — ${ep.zone_name}"></span>`);
  }
  for (const sp of b2d.board.insights?.set_pieces || []) {
    const pct = Math.max(0, Math.min(100, ((sp.t_kick - win.tStart) / win.span) * 100));
    dots.push(`<span class="b2d-dot sp" style="left:${pct}%;background:#fde047;box-shadow:0 0 6px #facc15;" title="${sp.icon} ${fmtClock(sp.t_kick)} — ${sp.label_it}"></span>`);
  }
  for (const bm of b2d.board.bookmarks || []) {
    const pct = Math.max(0, Math.min(100, ((bm.time_sec - win.tStart) / win.span) * 100));
    dots.push(`<span class="b2d-dot bm" style="left:${pct}%" title="🔖 ${fmtClock(bm.time_sec)} — ${bm.title}"></span>`);
  }
  wrap.innerHTML = dots.join('');
}

// =========================================================================
// LIVE TACTICAL SUGGESTIONS & FOCUS PALLE INATTIVE (SET-PIECES) PANELS
// =========================================================================
function updateLiveTacticalPanel(tSec, force = false) {
  const cues = b2d.board?.insights?.live_cues || [];
  if (!cues.length) return;
  let idx = cues.findIndex((c) => tSec >= c.t0 && tSec <= c.t1);
  if (idx < 0) {
    idx = cues.reduce((best, c, i) => (Math.abs(c.t0 - tSec) < Math.abs(cues[best].t0 - tSec) ? i : best), 0);
  }
  if (!force && idx === b2d._lastCueIdx) return;
  b2d._lastCueIdx = idx;
  const c = cues[idx];

  const badge = document.getElementById('b2dLivePhaseBadge');
  if (badge) {
    badge.textContent = `${c.phase} · ${fmtClock(tSec)}`;
    badge.style.background = c.phase_kind === 'set_piece' ? 'rgba(250,204,21,0.22)' : (c.phase_kind === 'attack' ? 'rgba(239,68,68,0.22)' : 'rgba(14,165,233,0.22)');
    badge.style.color = c.phase_kind === 'set_piece' ? '#fde047' : (c.phase_kind === 'attack' ? '#fca5a5' : '#7dd3fc');
  }

  const mRow = document.getElementById('b2dLiveMetricsRow');
  if (mRow && c.metrics) {
    const pills = [];
    if (c.metrics.def_form) pills.push(`🛡️ ${c.metrics.def_form}`);
    if (c.metrics.block_h) pills.push(c.metrics.block_h);
    if (c.metrics.gap_dm) pills.push(`Gap Dif–Cen: ${c.metrics.gap_dm}m`);
    if (c.metrics.block_width) pills.push(`Ampiezza: ${c.metrics.block_width}m`);
    if (c.metrics.depth_behind) pills.push(`Profondità: ${c.metrics.depth_behind}m`);
    if (c.metrics.overload) pills.push(`Zona Palla: ${c.metrics.overload}`);
    mRow.innerHTML = pills
      .map((p) => `<span style="padding:3px 8px;border-radius:999px;font-size:11.5px;background:rgba(30,41,59,0.9);border:1px solid rgba(148,163,184,0.24);color:#cbd5e1;">${p}</span>`)
      .join('');
  }

  const hl = document.getElementById('b2dLiveHeadline');
  if (hl) hl.textContent = c.headline || '—';

  const ul = document.getElementById('b2dLiveBullets');
  if (ul) {
    ul.innerHTML = (c.bullets || []).map((b) => `<li>${b}</li>`).join('');
  }
}

function renderMatchSummaryBox() {
  const box = document.getElementById('b2dMatchSummaryBox');
  if (!box) return;
  const summ = b2d.board?.insights?.summary;
  if (!summ) {
    box.style.display = 'none';
    return;
  }
  box.style.display = 'block';
  const vulns = (summ.top_vulnerabilities || []).map((v) => `<strong>${v.label}</strong> (${v.windows} fasi)`).join(' · ');
  const forms = (summ.dominant_structures || []).map((f) => f.label).join(' · ');
  box.innerHTML = `
    <div style="margin-bottom:4px;"><strong style="color:#38bdf8;">📌 Sintesi Partita — Principali Spazi Ricorrenti:</strong> ${vulns || 'In analisi'}</div>
    <div><strong style="color:#cbd5e1;">🧱 Strutture più frequenti:</strong> ${forms || '—'}</div>
  `;
}

function renderSetPiecesPanel(filterType = 'ALL') {
  b2d.activeSpFilter = filterType;
  const listEl = document.getElementById('b2dSetPiecesList');
  const cntEl = document.getElementById('b2dSpCountBadge');
  const allSp = b2d.board?.insights?.set_pieces || [];

  if (cntEl) cntEl.textContent = `${allSp.length} rilevate`;
  document.querySelectorAll('.b2d-sp-filter').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.sp === filterType);
  });

  if (!listEl) return;
  const filtered = filterType === 'ALL' ? allSp : allSp.filter((sp) => sp.type === filterType);
  if (!filtered.length) {
    listEl.innerHTML = `<div class="empty-note">${allSp.length ? 'Nessuna palla inattiva di questo tipo in questa clip.' : 'Nessuna palla inattiva rilevata (usa il Ball Tracking 25 Hz Pro per il rilevamento automatico di Corner, Punizioni e Rimesse!).'}</div>`;
    return;
  }

  listEl.innerHTML = filtered
    .map(
      (sp) => `
      <div class="ep-card b2d-sp-jump" data-spid="${sp.id}" style="border-left:3px solid #fde047;">
        <div class="ep-hdr">
          <span class="ep-time">${sp.icon} ${fmtClock(sp.t_kick)}</span>
          <span class="ep-badge" style="background:rgba(250,204,21,0.16);color:#fde047;">${sp.label_it}</span>
          <span style="margin-left:auto;font-size:11px;color:#94a3b8;">${sp.marking_style || ''}</span>
        </div>
        <div style="font-weight:700;font-size:12.5px;color:#f8fafc;margin:4px 0;">${sp.headline}</div>
        <div class="ep-desc" style="color:#cbd5e1;">${(sp.advice || []).join('<br/>')}</div>
      </div>
    `
    )
    .join('');

  listEl.querySelectorAll('.b2d-sp-jump').forEach((card) => {
    card.addEventListener('click', () => {
      const sp = allSp.find((x) => x.id === card.dataset.spid);
      if (!sp) return;
      const video = document.getElementById('b2dVideo');
      video.pause();
      b2d.isPaused = true;
      video.currentTime = sp.t_jump;
      b2d.drawings = [];
      b2d.activeSetPieceHighlight = sp.highlight_zone || null;
      syncFromTime(sp.t_jump, true);
      updateModeStatusPill();
    });
  });
}

function renderBoardEpisodesList() {
  const el = document.getElementById('b2dEpisodesList');
  if (!el) return;
  const eps = b2d.board?.episodes || [];
  if (!eps.length) {
    el.innerHTML = '<div class="empty-note">Nessun episodio di rottura registrato per questa partita.</div>';
    return;
  }
  el.innerHTML = eps
    .slice(0, 20)
    .map(
      (ep) => `
      <div class="ep-card b2d-ep-jump" data-t="${ep.t_start}">
        <div class="ep-hdr">
          <span class="ep-time">⏱ ${fmtClock(ep.t_start)}</span>
          <span class="ep-badge">${ep.def_formation} (${ep.block_height})</span>
          <span class="ep-sev">Sev ${(ep.severity * 100).toFixed(0)}%</span>
        </div>
        <div class="ep-desc">${ep.description}</div>
      </div>
    `
    )
    .join('');

  el.querySelectorAll('.b2d-ep-jump').forEach((card) => {
    card.addEventListener('click', () => {
      const t = Number(card.dataset.t);
      const video = document.getElementById('b2dVideo');
      video.pause();
      b2d.isPaused = true;
      video.currentTime = t;
      b2d.drawings = [];
      syncFromTime(t, true);
      updateModeStatusPill();
    });
  });
}

function renderBoardBookmarksList() {
  const el = document.getElementById('b2dBookmarksList');
  if (!el) return;
  const bms = b2d.board?.bookmarks || [];
  if (!bms.length) {
    el.innerHTML = '<div class="empty-note">Metti in pausa, sposta le pedine o disegna, poi clicca <strong>🔖 Salva Situazione</strong> per creare le tue tavole tattiche!</div>';
    return;
  }
  el.innerHTML = bms
    .map(
      (bm, idx) => `
      <div class="ep-card b2d-bm-item" data-idx="${idx}">
        <div class="ep-hdr">
          <span class="ep-time">🔖 ${fmtClock(bm.time_sec)}</span>
          <strong style="color:#f8fafc;">${bm.title}</strong>
          <button class="icon-btn b2d-bm-del" data-bid="${bm.bookmark_id}" title="Elimina" style="margin-left:auto;padding:2px 6px;">✕</button>
        </div>
        <div class="ep-desc">${bm.notes || `${bm.drawings.length} disegni • ${bm.pawns.filter((p) => p.moved).length} pedine spostate`}</div>
      </div>
    `
    )
    .join('');

  el.querySelectorAll('.b2d-bm-item').forEach((card) => {
    card.addEventListener('click', (e) => {
      if (e.target.classList.contains('b2d-bm-del')) return;
      const bm = bms[Number(card.dataset.idx)];
      const video = document.getElementById('b2dVideo');
      video.pause();
      b2d.isPaused = true;
      video.currentTime = bm.time_sec;
      b2d.currentTime = bm.time_sec;
      b2d.livePawns = bm.pawns.map((p) => ({ ...p }));
      b2d.drawings = JSON.parse(JSON.stringify(bm.drawings || []));
      b2d.pawnsModified = b2d.livePawns.some((p) => p.moved);
      updateModeStatusPill();
      renderBoard2D();
    });
  });

  el.querySelectorAll('.b2d-bm-del').forEach((btn) => {
    btn.addEventListener('click', async (e) => {
      e.stopPropagation();
      await fetch(`/api/tactical/bookmarks/${btn.dataset.bid}`, { method: 'DELETE' });
      b2d.board.bookmarks = b2d.board.bookmarks.filter((b) => b.bookmark_id !== btn.dataset.bid);
      renderBoardBookmarksList();
      renderBoardTimelineMarkers();
    });
  });
}

// =========================================================================
// EXPORT COMBINED SPLIT-SCREEN PNG (Real Video Frame + Annotated 2D Board!)
// =========================================================================
function exportSplitScreenPng() {
  const video = document.getElementById('b2dVideo');
  const boardCanvas = document.getElementById('b2dCanvas');
  const out = document.createElement('canvas');
  const hasVid = video && video.readyState >= 2 && video.videoWidth > 0;
  const bw = boardCanvas.width, bh = boardCanvas.height;
  const vw = hasVid ? Math.round((video.videoWidth / video.videoHeight) * bh) : 0;

  out.width = hasVid ? vw + bw + 24 : bw;
  out.height = bh + 20;
  const octx = out.getContext('2d');
  octx.fillStyle = '#070d17';
  octx.fillRect(0, 0, out.width, out.height);

  if (hasVid) {
    octx.drawImage(video, 8, 10, vw, bh);
    octx.drawImage(boardCanvas, vw + 16, 10, bw, bh);
  } else {
    octx.drawImage(boardCanvas, 0, 10, bw, bh);
  }

  const a = document.createElement('a');
  const stem = (b2d.board?.meta?.match_title || 'lavagna_tattica').replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 40);
  a.download = `${stem}_${fmtClock(b2d.currentTime).replace(':', 'm')}s.png`;
  a.href = out.toDataURL('image/png');
  a.click();
}

// =========================================================================
// INTERACTIVE MOUSE / POINTER HANDLERS ON THE 2D TACTICAL BOARD
// =========================================================================
function bindCanvasInteractions() {
  const canvas = document.getElementById('b2dCanvas');
  if (!canvas) return;

  canvas.addEventListener('pointerdown', (e) => {
    if (!b2d.board) return;
    // Automatically freeze video & board the moment coach touches a pawn or starts drawing!
    pauseForEditing();
    const pos = canvasClientToPitch(canvas, e.clientX, e.clientY);

    if (b2d.activeTool === 'move') {
      // Hit-test pawns (nearest within 3.2m pitch radius)
      let hit = null, bestD = 3.6;
      for (const p of b2d.livePawns) {
        const d = Math.hypot(p.x - pos.x, p.y - pos.y);
        if (d < bestD) {
          bestD = d;
          hit = p;
        }
      }
      if (hit) {
        pushUndoSnapshot();
        b2d.draggingPawnId = hit.id;
        canvas.setPointerCapture(e.pointerId);
        renderBoard2D();
      }
    } else if (b2d.activeTool === 'text') {
      const txt = prompt('Inserisci nota tattica sulla lavagna (es. "2v1 lato debole", "Fissa il centrale"):');
      if (txt && txt.trim()) {
        pushUndoSnapshot();
        b2d.drawings.push({ type: 'text', x: pos.x, y: pos.y, text: txt.trim(), color: b2d.activeColor });
        renderBoard2D();
      }
    } else if (b2d.activeTool === 'pen') {
      pushUndoSnapshot();
      b2d.draftDrawing = { type: 'pen', color: b2d.activeColor, pts: [[pos.x, pos.y]] };
      canvas.setPointerCapture(e.pointerId);
      renderBoard2D();
    } else {
      // arrow | run | zone | line
      pushUndoSnapshot();
      b2d.draftDrawing = {
        type: b2d.activeTool,
        color: b2d.activeColor,
        x1: pos.x,
        y1: pos.y,
        x2: pos.x,
        y2: pos.y,
      };
      canvas.setPointerCapture(e.pointerId);
      renderBoard2D();
    }
  });

  canvas.addEventListener('pointermove', (e) => {
    if (!b2d.draggingPawnId && !b2d.draftDrawing) return;
    const pos = canvasClientToPitch(canvas, e.clientX, e.clientY);
    if (b2d.draggingPawnId) {
      const p = b2d.livePawns.find((x) => x.id === b2d.draggingPawnId);
      if (p) {
        p.x = Math.round(pos.x * 10) / 10;
        p.y = Math.round(pos.y * 10) / 10;
        p.moved = Math.hypot(p.x - p.origX, p.y - p.origY) > 0.5;
        b2d.pawnsModified = b2d.livePawns.some((x) => x.moved);
        renderBoard2D();
      }
    } else if (b2d.draftDrawing) {
      if (b2d.draftDrawing.type === 'pen') {
        const last = b2d.draftDrawing.pts[b2d.draftDrawing.pts.length - 1];
        if (Math.hypot(pos.x - last[0], pos.y - last[1]) > 0.6) {
          b2d.draftDrawing.pts.push([pos.x, pos.y]);
        }
      } else {
        b2d.draftDrawing.x2 = pos.x;
        b2d.draftDrawing.y2 = pos.y;
      }
      renderBoard2D();
    }
  });

  const finishPointer = () => {
    if (b2d.draggingPawnId) {
      b2d.draggingPawnId = null;
      renderBoard2D();
    }
    if (b2d.draftDrawing) {
      const d = b2d.draftDrawing;
      const valid = d.type === 'pen' ? d.pts.length >= 2 : Math.hypot(d.x2 - d.x1, d.y2 - d.y1) >= 1.5;
      if (valid) b2d.drawings.push(d);
      b2d.draftDrawing = null;
      renderBoard2D();
    }
  };
  canvas.addEventListener('pointerup', finishPointer);
  canvas.addEventListener('pointercancel', finishPointer);
}

// =========================================================================
// INITIALIZATION
// =========================================================================
export function initBoard2DUI() {
  bindCanvasInteractions();

  const video = document.getElementById('b2dVideo');
  video?.addEventListener('click', togglePlayPause);
  video?.addEventListener('play', () => {
    b2d.pawnsModified = false;
    b2d.isPaused = false;
    updateModeStatusPill();
  });
  video?.addEventListener('pause', () => {
    b2d.isPaused = true;
    updateModeStatusPill();
  });
  video?.addEventListener('seeked', () => {
    if (video.paused && !b2d.pawnsModified) {
      syncFromTime(video.currentTime, true);
    }
  });

  document.getElementById('b2dPlayBtn')?.addEventListener('click', togglePlayPause);
  document.getElementById('b2dBack5')?.addEventListener('click', () => {
    if (!video) return;
    const win = getBoardTimeWindow();
    video.currentTime = Math.max(win.tStart, video.currentTime - 5);
    syncFromTime(video.currentTime, true);
  });
  document.getElementById('b2dBackStep')?.addEventListener('click', () => {
    if (!video) return;
    const win = getBoardTimeWindow();
    pauseForEditing();
    video.currentTime = Math.max(win.tStart, video.currentTime - 0.5);
    syncFromTime(video.currentTime, true);
  });
  document.getElementById('b2dFwdStep')?.addEventListener('click', () => {
    if (!video) return;
    const win = getBoardTimeWindow();
    pauseForEditing();
    video.currentTime = Math.min(win.tEnd, video.currentTime + 0.5);
    syncFromTime(video.currentTime, true);
  });
  document.getElementById('b2dFwd5')?.addEventListener('click', () => {
    if (!video) return;
    const win = getBoardTimeWindow();
    video.currentTime = Math.min(win.tEnd, video.currentTime + 5);
    syncFromTime(video.currentTime, true);
  });
  document.getElementById('b2dSpeed')?.addEventListener('change', (e) => {
    if (video) video.playbackRate = Number(e.target.value);
  });
  document.getElementById('b2dSlider')?.addEventListener('input', (e) => {
    if (!video || !b2d.board) return;
    const win = getBoardTimeWindow();
    const t = win.tStart + (Number(e.target.value) / 1000) * win.span;
    video.currentTime = t;
    syncFromTime(t, true);
  });

  // Match dropdown switcher
  document.getElementById('b2dMatchSelect')?.addEventListener('change', (e) => {
    if (e.target.value) openBoard2DMatch(e.target.value);
  });

  // Drawing Tool Buttons
  document.querySelectorAll('.b2d-tool').forEach((btn) => {
    btn.addEventListener('click', () => {
      b2d.activeTool = btn.dataset.tool;
      document.querySelectorAll('.b2d-tool').forEach((b) => b.classList.toggle('active', b === btn));
    });
  });

  // Color Swatches
  document.querySelectorAll('.b2d-color').forEach((btn) => {
    btn.addEventListener('click', () => {
      b2d.activeColor = btn.dataset.color;
      document.querySelectorAll('.b2d-color').forEach((b) => b.classList.toggle('active', b === btn));
    });
  });

  // Overlays toggles
  document.getElementById('b2dChkHeat')?.addEventListener('change', (e) => { b2d.showWhatIfHeat = e.target.checked; renderBoard2D(); });
  document.getElementById('b2dChkCorridors')?.addEventListener('change', (e) => { b2d.showCorridors = e.target.checked; renderBoard2D(); });
  document.getElementById('b2dChkLines')?.addEventListener('change', (e) => { b2d.showLines = e.target.checked; renderBoard2D(); });
  document.getElementById('b2dChkPose')?.addEventListener('change', (e) => { b2d.showPose = e.target.checked; renderBoard2D(); });
  document.getElementById('b2dChkLabels')?.addEventListener('change', (e) => { b2d.showLabels = e.target.checked; renderBoard2D(); });

  // Layout switcher (50/50 | Lavagna Grande 40/60 | Solo Lavagna Full-Screen)
  document.querySelectorAll('.b2d-layout-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const grid = document.getElementById('b2dSplitGrid');
      if (!grid) return;
      grid.classList.remove('layout-equal', 'layout-wide', 'layout-focus');
      grid.classList.add(`layout-${btn.dataset.layout}`);
      document.querySelectorAll('.b2d-layout-btn').forEach((b) => b.classList.toggle('active', b === btn));
      renderBoard2D();
    });
  });

  // Live Pawn Size switcher (S = compact anti-overlap | M = Pro default | L = presentation)
  document.querySelectorAll('.b2d-size-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      b2d.pawnSize = btn.dataset.size || 'M';
      document.querySelectorAll('.b2d-size-btn').forEach((b) => b.classList.toggle('active', b === btn));
      renderBoard2D();
    });
  });

  // Undo / Reset Pawns / Clear Drawings / Export PNG / Save Bookmark
  document.getElementById('b2dUndoBtn')?.addEventListener('click', () => {
    const prev = b2d.undoStack.pop();
    if (!prev) return;
    b2d.livePawns = prev.pawns;
    b2d.drawings = prev.drawings;
    b2d.pawnsModified = prev.pawnsModified;
    renderBoard2D();
  });
  document.getElementById('b2dResetPawnsBtn')?.addEventListener('click', () => {
    pushUndoSnapshot();
    syncFromTime(b2d.currentTime, true);
  });
  document.getElementById('b2dClearDrawBtn')?.addEventListener('click', () => {
    pushUndoSnapshot();
    b2d.drawings = [];
    b2d.activeSetPieceHighlight = null;
    renderBoard2D();
  });

  // Set-Piece filter pills
  document.querySelectorAll('.b2d-sp-filter').forEach((btn) => {
    btn.addEventListener('click', () => renderSetPiecesPanel(btn.dataset.sp || 'ALL'));
  });
  document.getElementById('b2dExportPngBtn')?.addEventListener('click', exportSplitScreenPng);

  document.getElementById('b2dSaveBmBtn')?.addEventListener('click', async () => {
    if (!b2d.matchId) return;
    pauseForEditing();
    const title = prompt('Titolo situazione tattica (es. "Attacco 4-4-2 sul mezzo spazio DX"):', `Situazione ${fmtClock(b2d.currentTime)}`);
    if (title === null) return;
    const notes = prompt('Note opzionali per la squadra (opzionale):', '') || '';
    const res = await fetch(`/api/tactical/board/${encodeURIComponent(b2d.matchId)}/bookmarks`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        time_sec: b2d.currentTime,
        title,
        notes,
        pawns: b2d.livePawns,
        drawings: b2d.drawings,
      }),
    });
    if (res.ok) {
      const bm = await res.json();
      b2d.board.bookmarks = b2d.board.bookmarks || [];
      b2d.board.bookmarks.push(bm);
      renderBoardBookmarksList();
      renderBoardTimelineMarkers();
    }
  });

  // Back buttons
  document.getElementById('btnB2dBackTac')?.addEventListener('click', () => {
    video?.pause();
    document.getElementById('board2dView').style.display = 'none';
    document.getElementById('btnGoTacticalHome')?.click();
  });
  document.getElementById('btnB2dBackHome')?.addEventListener('click', () => {
    video?.pause();
    document.getElementById('board2dView').style.display = 'none';
    document.getElementById('homeView').style.display = 'block';
  });

  // Spacebar toggles Play/Pause when Board 2D is active!
  window.addEventListener('keydown', (e) => {
    const view = document.getElementById('board2dView');
    if (!view || view.style.display === 'none') return;
    if (e.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
    if (e.code === 'Space') {
      e.preventDefault();
      togglePlayPause();
    }
  });
}
