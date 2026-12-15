/**
 * Match3D Studio — Tactical Intelligence & 'Zone Indifendibili' UI Controller (100% Local, Zero API)
 * Powers:
 *   1. Playbook Moduli (4-4-2, 5-4-1, 5-3-2, 4-3-3, etc.) with interactive Undefendable Spaces Canvas Pitch
 *   2. Scouting Nuovo Avversario (Upload / Local Video -> Opponent Undefendable Spaces + DB Matched Blueprints)
 *   3. Database & Batch Resumable Indexer (tracks exact match index, saves after every match, pause/resume)
 */

import { openBoard2DMatch } from '/static/board2d_ui.js';

const PITCH_L = 105.0;
const PITCH_W = 68.0;
const GRID_NX = 35;
const GRID_NY = 22;

const BT_LABELS = {
  rifinitura_mezzo_spazio: 'Rifinitura tra le Linee',
  rottura_linea: 'Rottura di Linea',
  cambio_lato_2v1: 'Cambio Lato 2v1',
  ingresso_area: 'Ingresso in Area',
};

const tState = {
  summary: null,
  selectedFormation: null,
  selectedBlockHeight: 'ALL',
  heatmapMode: 'abs', // 'abs' | 'rel'
  playbook: null,
  activeBatchJobId: null,
  activeScoutJobId: null,
  batchPollTimer: null,
  scoutPollTimer: null,
  scoutDossier: null,
  scoutSelectedTeam: null,
  scoutFile: null,
  scoutSourceMode: 'local', // 'local' | 'upload'
};

// DOM References
const tacticalView = document.getElementById('tacticalView');
const homeView = document.getElementById('homeView');
const studioView = document.getElementById('studioView');

function fmtTime(sec) {
  const s = Math.max(0, Math.round(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

function heatColorRGBA(val) {
  // Thermal palette: transparent dark -> emerald -> amber -> crimson/gold peak
  const v = Math.max(0, Math.min(1, val));
  if (v < 0.14) return `rgba(0,0,0,0)`;
  const t = (v - 0.14) / 0.86;
  let r, g, b, a;
  if (t < 0.45) {
    const u = t / 0.45;
    r = Math.round(250 * u);
    g = Math.round(180 + 40 * u);
    b = Math.round(60 * (1 - u));
    a = 0.18 + 0.34 * u;
  } else if (t < 0.8) {
    const u = (t - 0.45) / 0.35;
    r = Math.round(250);
    g = Math.round(220 - 140 * u);
    b = Math.round(20 * (1 - u));
    a = 0.52 + 0.25 * u;
  } else {
    const u = (t - 0.8) / 0.2;
    r = 255;
    g = Math.round(80 - 55 * u);
    b = Math.round(45 + 65 * u);
    a = 0.77 + 0.15 * u;
  }
  return `rgba(${r},${g},${b},${a.toFixed(3)})`;
}

/**
 * Render an interactive FIFA 105x68m Positional Pitch with:
 *   - Mowed turf stripes & Guardiola 5 Vertical Corridors (FL | HSL | C | HSR | FR)
 *   - Thermal Undefendable Spaces Heatmap U(x, y)
 *   - Average Defensive Block Shape & Dashed Defensive/Midfield/Front Lines
 *   - Empirical Attacking Breakthrough Vectors (origin -> target)
 */
export function drawUndefendablePitch(canvas, opts = {}) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;
  const padL = 34, padR = 34, padT = 26, padB = 26;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const toX = (xm) => padL + (xm / PITCH_L) * pw;
  const toY = (ym) => padT + (ym / PITCH_W) * ph;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#09111d';
  ctx.fillRect(0, 0, W, H);

  // 1. Mowed pitch stripes
  const nStripes = 18;
  const sw = pw / nStripes;
  for (let i = 0; i < nStripes; i++) {
    ctx.fillStyle = i % 2 === 0 ? '#153b25' : '#123320';
    ctx.fillRect(padL + i * sw, padT, sw + 0.5, ph);
  }

  // 2. Thermal Undefendable Heatmap Overlay
  const grid = opts.grid;
  if (grid && grid.length > 0 && grid[0].length > 0) {
    const ny = grid.length;
    const nx = grid[0].length;
    // Soft upscale via offscreen canvas for silky smooth heatmap
    const off = document.createElement('canvas');
    off.width = nx;
    off.height = ny;
    const octx = off.getContext('2d');
    let maxV = 0.01;
    for (let r = 0; r < ny; r++) {
      for (let c = 0; c < nx; c++) {
        if (grid[r][c] > maxV) maxV = grid[r][c];
      }
    }
    const norm = Math.max(0.42, maxV);
    for (let r = 0; r < ny; r++) {
      for (let c = 0; c < nx; c++) {
        const nv = grid[r][c] / norm;
        octx.fillStyle = heatColorRGBA(nv);
        octx.fillRect(c, r, 1, 1);
      }
    }
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.filter = 'blur(7px)';
    ctx.drawImage(off, padL, padT, pw, ph);
    ctx.restore();
  }

  // 3. Guardiola / Bretones 5 Vertical Positional Corridors (dashed reference lines)
  const lanesY = [13.84, 24.84, 43.16, 54.16];
  const laneLabels = [
    { y: 6.9, txt: 'FL' },
    { y: 19.3, txt: 'HSL (Mezzo Spazio SX)' },
    { y: 34.0, txt: 'CENTRO' },
    { y: 48.7, txt: 'HSR (Mezzo Spazio DX)' },
    { y: 61.1, txt: 'FR' },
  ];
  ctx.save();
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
  ctx.setLineDash([5, 5]);
  ctx.lineWidth = 1;
  for (const ly of lanesY) {
    ctx.beginPath();
    ctx.moveTo(padL, toY(ly));
    ctx.lineTo(padL + pw, toY(ly));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.font = '600 10px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.fillStyle = 'rgba(226, 232, 240, 0.42)';
  for (const ll of laneLabels) {
    ctx.fillText(ll.txt, padL + 8, toY(ll.y) + 3);
  }
  ctx.restore();

  // 4. FIFA Pitch Markings
  ctx.save();
  ctx.strokeStyle = 'rgba(241, 245, 249, 0.82)';
  ctx.lineWidth = 1.6;
  ctx.strokeRect(padL, padT, pw, ph);
  // Halfway line & circle
  ctx.beginPath();
  ctx.moveTo(toX(52.5), padT);
  ctx.lineTo(toX(52.5), padT + ph);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(toX(52.5), toY(34), (9.15 / PITCH_L) * pw, 0, Math.PI * 2);
  ctx.stroke();
  // Penalty areas & 6-yard boxes
  const paY1 = toY(34 - 20.16), paH = (40.32 / PITCH_W) * ph, paW = (16.5 / PITCH_L) * pw;
  const gaY1 = toY(34 - 9.16), gaH = (18.32 / PITCH_W) * ph, gaW = (5.5 / PITCH_L) * pw;
  ctx.strokeRect(padL, paY1, paW, paH);
  ctx.strokeRect(padL + pw - paW, paY1, paW, paH);
  ctx.strokeRect(padL, gaY1, gaW, gaH);
  ctx.strokeRect(padL + pw - gaW, gaY1, gaW, gaH);
  // Goals
  const gY1 = toY(34 - 3.66), gH = (7.32 / PITCH_W) * ph;
  ctx.strokeRect(padL - 8, gY1, 8, gH);
  ctx.strokeRect(padL + pw, gY1, 8, gH);
  ctx.restore();

  // Direction Banner at top
  ctx.save();
  ctx.font = '700 11px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.fillStyle = '#38bdf8';
  ctx.fillText('ATTACCO  ➔  verso porta destra (x = 105m)', padL, 16);
  ctx.fillStyle = '#fca5a5';
  ctx.textAlign = 'right';
  ctx.fillText('BLOCCO DIFENSIVO (difende porta destra)', padL + pw, 16);
  ctx.restore();

  // 5. Defensive & Midfield Horizontal Line Guides (when metrics provided)
  if (opts.metrics) {
    const drawVLine = (xm, col, lbl, yOffset = 15) => {
      if (!xm) return;
      ctx.save();
      ctx.strokeStyle = col;
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(toX(xm), padT);
      ctx.lineTo(toX(xm), padT + ph);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = col;
      ctx.font = '700 10px -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(lbl, toX(xm), padT + ph + yOffset);
      ctx.restore();
    };
    drawVLine(opts.metrics.frontline_x, 'rgba(251, 191, 36, 0.85)', `1ª Linea (${opts.metrics.frontline_x}m)`, 16);
    drawVLine(opts.metrics.midline_x, 'rgba(251, 146, 60, 0.90)', `Centrocampo (${opts.metrics.midline_x}m)`, -6);
    drawVLine(opts.metrics.backline_x, 'rgba(248, 113, 113, 0.95)', `Difesa (${opts.metrics.backline_x}m)`, 16);
  }

  // 6. Attacking Breakthrough Vectors (Blueprints or Snapshot Arrow)
  const vectors = opts.vectors || [];
  for (const vec of vectors) {
    const x1 = toX(vec.x1), y1 = toY(vec.y1);
    const x2 = toX(vec.x2), y2 = toY(vec.y2);
    const ang = Math.atan2(y2 - y1, x2 - x1);
    ctx.save();
    ctx.strokeStyle = vec.color || '#38bdf8';
    ctx.fillStyle = vec.color || '#38bdf8';
    ctx.lineWidth = vec.width || 2.8;
    ctx.shadowColor = 'rgba(56, 189, 248, 0.55)';
    ctx.shadowBlur = 6;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    // Arrowhead
    const hl = 10;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - hl * Math.cos(ang - 0.42), y2 - hl * Math.sin(ang - 0.42));
    ctx.lineTo(x2 - hl * Math.cos(ang + 0.42), y2 - hl * Math.sin(ang + 0.42));
    ctx.closePath();
    ctx.fill();
    // Target pulse ring
    ctx.shadowBlur = 0;
    ctx.strokeStyle = '#fde047';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x2, y2, 7.5, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  // 7. Average Defensive Shape (Red dots) & Optional Attacking Players (Sky-Blue dots)
  const drawPlayers = (pts, fill, stroke, radius = 7.5) => {
    if (!pts || !pts.length) return;
    ctx.save();
    for (const p of pts) {
      const px = toX(p[0]), py = toY(p[1]);
      ctx.beginPath();
      ctx.arc(px, py, radius, 0, Math.PI * 2);
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = stroke;
      ctx.stroke();
    }
    ctx.restore();
  };
  drawPlayers(opts.defPts, '#ef4444', '#ffffff', 7.5);
  drawPlayers(opts.attPts, '#38bdf8', '#0f172a', 7.0);
}

// =========================================================================
// NAVIGATION & VIEW SWITCHING
// =========================================================================
export function showTacticalView(subTab = 'playbook') {
  document.body.classList.remove('mode-studio');
  document.body.classList.add('mode-home');
  if (homeView) homeView.style.display = 'none';
  if (studioView) studioView.style.display = 'none';
  if (tacticalView) tacticalView.style.display = 'block';
  window.scrollTo({ top: 0, behavior: 'instant' });
  switchTacticalSubTab(subTab);
  refreshTacticalSummary();
}

function switchTacticalSubTab(tab) {
  document.querySelectorAll('.tac-subtab').forEach((b) => {
    b.classList.toggle('active', b.dataset.tab === tab);
  });
  const ex2dEl = document.getElementById('tacPanelExtract2d');
  if (ex2dEl) ex2dEl.style.display = tab === 'extract2d' ? 'block' : 'none';
  document.getElementById('tacPanelPlaybook').style.display = tab === 'playbook' ? 'block' : 'none';
  const coachEl = document.getElementById('tacPanelCoach');
  if (coachEl) coachEl.style.display = tab === 'coach' ? 'block' : 'none';
  document.getElementById('tacPanelScout').style.display = tab === 'scout' ? 'block' : 'none';
  const omniEl = document.getElementById('tacPanelOmnipitch');
  if (omniEl) omniEl.style.display = tab === 'omnipitch' ? 'block' : 'none';
  document.getElementById('tacPanelBatch').style.display = tab === 'batch' ? 'block' : 'none';
  if (tab === 'coach') {
    refreshCoachDashboard();
  } else if (tab === 'omnipitch') {
    refreshOmnipitchStatus();
  } else if (tab === 'extract2d') {
    updateExtract2DEta();
  } else if (tab === 'batch') {
    updateBatchEta();
  }
}

let _coachSelectedMatchId = null;

async function refreshCoachDashboard(matchId = null) {
  const qs = matchId ? `?match_id=${encodeURIComponent(matchId)}` : (_coachSelectedMatchId ? `?match_id=${encodeURIComponent(_coachSelectedMatchId)}` : '');
  try {
    const res = await fetch(`/api/tactical/coach-dashboard${qs}`);
    if (!res.ok) return;
    const data = await res.json();
    _coachSelectedMatchId = data.selected_match_id || null;

    // Populate match dropdown
    const sel = document.getElementById('coachMatchSelect');
    if (sel) {
      sel.innerHTML = (data.matches || [])
        .map((m) => `<option value="${m.match_id}" ${m.match_id === _coachSelectedMatchId ? 'selected' : ''}>${m.title}</option>`)
        .join('');
    }

    // 1. Posture & Body Orientation Team Cards
    const cardsEl = document.getElementById('coachPoseCards');
    const ps = data.pose_summary;
    if (cardsEl) {
      if (ps && ps.teams) {
        const tl = ps.teams.team_left || {};
        const tr = ps.teams.team_right || {};
        const dist = ps.posture_distribution_pct || {};
        cardsEl.innerHTML = `
          <div class="card-panel" style="padding:14px;">
            <div style="font-size:11px;font-weight:800;color:#38bdf8;letter-spacing:.05em;">ORIENTAMENTO CORPO — ${tl.team_name || 'Casa'}</div>
            <div style="display:flex;gap:18px;margin-top:8px;">
              <div><div style="font-size:22px;font-weight:800;color:#34d399;">${tl.open_reception_pct ?? 0}%</div><div style="font-size:11px;color:#94a3b8;">Ricezione Corpo Aperto</div></div>
              <div><div style="font-size:22px;font-weight:800;color:#f87171;">${tl.blind_side_exposure_pct ?? 0}%</div><div style="font-size:11px;color:#94a3b8;">Esposti Lato Cieco</div></div>
              <div><div style="font-size:22px;font-weight:800;color:#fde047;">${tl.defensive_readiness_pct ?? 0}%</div><div style="font-size:11px;color:#94a3b8;">Prontezza Dif.</div></div>
            </div>
          </div>
          <div class="card-panel" style="padding:14px;">
            <div style="font-size:11px;font-weight:800;color:#f59e0b;letter-spacing:.05em;">ORIENTAMENTO CORPO — ${tr.team_name || 'Ospite'}</div>
            <div style="display:flex;gap:18px;margin-top:8px;">
              <div><div style="font-size:22px;font-weight:800;color:#34d399;">${tr.open_reception_pct ?? 0}%</div><div style="font-size:11px;color:#94a3b8;">Ricezione Corpo Aperto</div></div>
              <div><div style="font-size:22px;font-weight:800;color:#f87171;">${tr.blind_side_exposure_pct ?? 0}%</div><div style="font-size:11px;color:#94a3b8;">Esposti Lato Cieco</div></div>
              <div><div style="font-size:22px;font-weight:800;color:#fde047;">${tr.defensive_readiness_pct ?? 0}%</div><div style="font-size:11px;color:#94a3b8;">Prontezza Dif.</div></div>
            </div>
          </div>
          <div class="card-panel" style="padding:14px;">
            <div style="font-size:11px;font-weight:800;color:#a78bfa;letter-spacing:.05em;">POSTURE ATLETICHE RILEVATE</div>
            <div style="display:flex;gap:14px;flex-wrap:wrap;margin-top:8px;font-size:12.5px;color:#e2e8f0;">
              <span>🛡️ Dif. Bassa: <strong>${dist.DEFENSIVE_STANCE ?? 0}%</strong></span>
              <span>⚡ Sprint: <strong>${dist.SPRINT_LEAN ?? 0}%</strong></span>
              <span>👁️ Eretta/Lettura: <strong>${dist.UPRIGHT_SCAN ?? 0}%</strong></span>
              <span>⚽ Duello/Calcio: <strong>${dist.DUEL_KICK ?? 0}%</strong></span>
            </div>
            <div style="font-size:10.5px;color:#64748b;margin-top:6px;">Motore: ${ps.engine || 'kinematic'} • Aggiornato in ${ps.elapsed_sec ?? 0}s</div>
          </div>`;
      } else {
        cardsEl.innerHTML = `<div class="card-panel" style="padding:14px;color:#94a3b8;">Seleziona una partita con Lavagna 2D per calcolare automaticamente orientamento corpo e coni ciechi.</div>`;
      }
    }

    // 2. Vulnerability Matrix
    const matBody = document.getElementById('coachMatrixBody');
    if (matBody) {
      const rows = data.vulnerability_matrix || [];
      matBody.innerHTML = rows.length
        ? rows.map((r) => `
          <tr>
            <td><strong>${r.structure}</strong></td>
            <td><strong>${r.episodes}</strong></td>
            <td style="color:${r.avg_severity >= 0.72 ? '#f87171' : '#fde047'};">${(r.avg_severity * 100).toFixed(0)}%</td>
            <td>${(r.top_zones || []).map((z) => `<span style="display:inline-block;background:rgba(56,189,248,0.14);border:1px solid rgba(56,189,248,0.35);border-radius:6px;padding:2px 6px;margin:2px 3px 2px 0;font-size:11px;">${z.zone} <strong>${z.pct}%</strong></span>`).join('')}</td>
          </tr>`).join('')
        : '<tr><td colspan="4" style="color:#94a3b8;">Nessun episodio ancora indicizzato.</td></tr>';
    }

    // 3. Per-player Posture & Blind-Side Ranking
    const plBody = document.getElementById('coachPlayersPoseBody');
    if (plBody) {
      const pls = (ps && ps.players) ? ps.players : [];
      plBody.innerHTML = pls.length
        ? pls.slice(0, 22).map((p) => {
          const teamDot = p.team === 'team_left' ? '#38bdf8' : '#f8fafc';
          const blindCol = p.blind_exposed_pct >= 30 ? '#f87171' : p.blind_exposed_pct >= 18 ? '#fbbf24' : '#34d399';
          return `
            <tr>
              <td><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${teamDot};margin-right:6px;"></span><strong>#${p.num} ${p.name}</strong></td>
              <td style="color:${blindCol};font-weight:700;">${p.blind_exposed_pct}%</td>
              <td style="color:#34d399;">${p.open_body_pct}%</td>
              <td>${p.def_ready_pct}%</td>
              <td style="color:#38bdf8;">${p.sprint_pct}%</td>
            </tr>`;
        }).join('')
        : '<tr><td colspan="5" style="color:#94a3b8;">Nessun dato postura disponibile per questa partita.</td></tr>';
    }
  } catch (err) {
    console.error('Coach Dashboard error:', err);
  }
}

// =========================================================================
// SUMMARY & PLAYBOOK RENDERING
// =========================================================================
export async function refreshTacticalSummary() {
  try {
    const res = await fetch('/api/tactical/summary');
    const data = await res.json();
    tState.summary = data;
    populateFpsSelects(data.fps_presets || []);
    populateQualitySelects(data.quality_presets || []);
    const folderInput = document.getElementById('batchFolderPath');
    if (folderInput && !folderInput.value.trim() && data.default_videos_dir) {
      folderInput.value = data.default_videos_dir;
    }
    const hwBadge = document.getElementById('tacHardwareBadge');
    if (hwBadge && data.hardware) {
      hwBadge.textContent = `⚡ ${data.hardware.label}`;
    }
    renderKpis(data);
    renderStructureList(data.structures || []);
    renderBatchHistory(data.batches || [], data.matches || []);

    // Populate scout local video dropdown
    const vRes = await fetch('/api/videos');
    const vids = await vRes.json();
    const sel = document.getElementById('scoutLocalSelect');
    const omniSel = document.getElementById('omniLocalSelect');
    const ex2dSel = document.getElementById('ex2dLocalSelect');
    if (vids.length) {
      const opts = vids.map((v) => `<option value="${v.path}">${v.rel} (${v.size_mb} MB)</option>`).join('');
      if (sel) sel.innerHTML = opts;
      if (omniSel) omniSel.innerHTML = opts;
      if (ex2dSel) ex2dSel.innerHTML = opts;
    }
    updateBatchEta();

    // Auto-select 4-4-2 or top structure if none selected yet
    if (!tState.selectedFormation && data.structures && data.structures.length) {
      const has442 = data.structures.find((s) => s.def_formation === '4-4-2');
      tState.selectedFormation = has442 ? '4-4-2' : data.structures[0].def_formation;
      tState.selectedBlockHeight = 'ALL';
      await loadPlaybook(tState.selectedFormation, tState.selectedBlockHeight);
    } else if (tState.selectedFormation) {
      await loadPlaybook(tState.selectedFormation, tState.selectedBlockHeight);
    }
  } catch (err) {
    console.error('Tactical summary error:', err);
  }
}

function populateFpsSelects(presets) {
  if (!presets.length) return;
  const html = presets
    .map((p) => `<option value="${p.fps}" ${p.fps === 2.0 ? 'selected' : ''}>${p.label}</option>`)
    .join('');
  for (const id of ['batchFpsSelect', 'scoutFpsSelect']) {
    const el = document.getElementById(id);
    if (el && el.options.length === 0) el.innerHTML = html;
  }
}

function populateQualitySelects(presets) {
  if (!presets.length) return;
  const bSel = document.getElementById('batchQualitySelect');
  if (bSel && bSel.options.length === 0) {
    bSel.innerHTML = presets
      .map((p) => `<option value="${p.id}" ${p.id === 'high' ? 'selected' : ''}>${p.label}</option>`)
      .join('');
  }
  const sSel = document.getElementById('scoutQualitySelect');
  if (sSel && sSel.options.length === 0) {
    sSel.innerHTML = presets
      .map((p) => `<option value="${p.id}" ${p.id === 'ultra' ? 'selected' : ''}>${p.label}</option>`)
      .join('');
  }
}

function renderKpis(data) {
  const el = document.getElementById('tacKpiRow');
  if (!el) return;
  el.innerHTML = `
    <div class="tac-kpi"><div class="tk-val">${data.n_matches}</div><div class="tk-lbl">Partite Indicizzate</div></div>
    <div class="tac-kpi"><div class="tk-val">${data.n_tactical_frames.toLocaleString()}</div><div class="tk-lbl">Frame Tattici Validi</div></div>
    <div class="tac-kpi"><div class="tk-val">${data.n_structures}</div><div class="tk-lbl">Strutture Difensive</div></div>
    <div class="tac-kpi"><div class="tk-val">${data.n_episodes}</div><div class="tk-lbl">Episodi di Rottura Salvati</div></div>
    <div class="tac-kpi"><div class="tk-val">${data.total_minutes_indexed} min</div><div class="tk-lbl">Minuti Analizzati nel DB</div></div>
  `;
}

function renderStructureList(structures) {
  const list = document.getElementById('tacFormationList');
  if (!list) return;
  if (!structures.length) {
    list.innerHTML = `<div class="empty-note">Database vuoto. Vai su <strong>Database & Batch</strong> e clicca <em>Importa Bundle 3D Esistenti</em> oppure indicizza una cartella di partite.</div>`;
    return;
  }
  // Group by formation
  const byForm = {};
  for (const s of structures) {
    if (!byForm[s.def_formation]) {
      byForm[s.def_formation] = { form: s.def_formation, frames: 0, episodes: 0, matches: 0 };
    }
    byForm[s.def_formation].frames += s.total_frames;
    byForm[s.def_formation].episodes += s.n_episodes;
    byForm[s.def_formation].matches = Math.max(byForm[s.def_formation].matches, s.n_matches);
  }
  const sorted = Object.values(byForm).sort((a, b) => b.frames - a.frames);
  list.innerHTML = sorted
    .map(
      (f) => `
      <button class="form-card ${f.form === tState.selectedFormation ? 'active' : ''}" data-form="${f.form}">
        <div class="fc-top">
          <span class="fc-name">${f.form}</span>
          <span class="fc-ep-badge">${f.episodes} episodi</span>
        </div>
        <div class="fc-meta">${f.frames} frame • ${f.matches} partite</div>
      </button>
    `
    )
    .join('');

  list.querySelectorAll('.form-card').forEach((btn) => {
    btn.addEventListener('click', () => {
      tState.selectedFormation = btn.dataset.form;
      list.querySelectorAll('.form-card').forEach((x) => x.classList.toggle('active', x === btn));
      loadPlaybook(tState.selectedFormation, tState.selectedBlockHeight);
    });
  });
}

async function loadPlaybook(formation, blockHeight = 'ALL') {
  if (!formation) return;
  const res = await fetch(`/api/tactical/playbook/${encodeURIComponent(formation)}?block_height=${encodeURIComponent(blockHeight)}`);
  const pb = await res.json();
  tState.playbook = pb;

  const titleEl = document.getElementById('pbTitle');
  const metaEl = document.getElementById('pbMeta');
  const canvas = document.getElementById('pbPitchCanvas');
  const zonesEl = document.getElementById('pbZonesList');
  const bpEl = document.getElementById('pbBlueprintsList');
  const epEl = document.getElementById('pbEpisodesList');

  if (!pb.found) {
    titleEl.textContent = `${formation} (${blockHeight})`;
    metaEl.textContent = 'Nessun frame trovato per questa combinazione di modulo e altezza blocco. Prova "Tutti i Blocchi".';
    drawUndefendablePitch(canvas, {});
    zonesEl.innerHTML = '';
    bpEl.innerHTML = '';
    epEl.innerHTML = '';
    return;
  }

  titleEl.textContent = `Struttura Difensiva ${pb.def_formation} — ${pb.block_height === 'ALL' ? 'Tutti i Blocchi' : pb.block_height}`;
  metaEl.textContent = `${pb.total_frames} frame da ${pb.n_matches} partite • Linea Difesa ${pb.metrics.backline_x}m • Gap Difesa-Centrocampo ${pb.metrics.gap_def_mid}m • Ampiezza ${pb.metrics.block_width}m`;

  const topVectors = (pb.attack_blueprints || []).slice(0, 4).map((b) => ({
    x1: b.avg_vector.x1,
    y1: b.avg_vector.y1,
    x2: b.avg_vector.x2,
    y2: b.avg_vector.y2,
    color: '#38bdf8',
  }));

  drawUndefendablePitch(canvas, {
    grid: tState.heatmapMode === 'rel' ? pb.rel_undefendable_grid : pb.undefendable_grid,
    metrics: tState.heatmapMode === 'abs' ? pb.metrics : null,
    defPts: tState.heatmapMode === 'abs' ? pb.avg_def_shape : [],
    vectors: tState.heatmapMode === 'abs' ? topVectors : [],
  });

  // Ranked Undefendable Zones
  zonesEl.innerHTML = (pb.ranked_zones || [])
    .slice(0, 6)
    .map(
      (z, idx) => `
      <div class="zone-bar-item">
        <div class="zb-top">
          <span><strong>#${idx + 1}</strong> ${z.zone_name}</span>
          <span class="zb-score">${z.undefendability_index} / 100</span>
        </div>
        <div class="zb-track"><div class="zb-fill" style="width:${Math.min(100, z.undefendability_index)}%"></div></div>
        <div class="zb-sub">Dilemma geometrico ${(z.geometric_score * 100).toFixed(0)}% • ${z.empirical_episodes} rotture empiriche (${z.empirical_pct}%)</div>
      </div>
    `
    )
    .join('');

  // Empirical Attacking Blueprints
  bpEl.innerHTML = (pb.attack_blueprints || []).length
    ? pb.attack_blueprints
        .slice(0, 6)
        .map(
          (b) => `
        <div class="bp-card">
          <div class="bp-top">
            <span class="bp-pill">${b.att_formation}</span>
            <span class="bp-type">${BT_LABELS[b.breakthrough_type] || b.breakthrough_type}</span>
            <span class="bp-cnt">${b.count}×</span>
          </div>
          <div class="bp-zone">🎯 Target: <strong>${b.zone_name}</strong> • Severità ${(b.avg_severity * 100).toFixed(0)}%</div>
        </div>
      `
        )
        .join('')
    : '<div class="empty-note">Nessun pattern empirico registrato ancora per questo filtro.</div>';

  // Clickable Episodes List
  renderEpisodeCards(epEl, pb.episodes || []);
}

function renderEpisodeCards(container, episodes) {
  if (!episodes.length) {
    container.innerHTML = '<div class="empty-note">Nessuna clip di rottura tattica salvata per questo filtro.</div>';
    return;
  }
  container.innerHTML = episodes
    .slice(0, 12)
    .map(
      (ep, i) => `
      <div class="ep-card" data-idx="${i}">
        <div class="ep-hdr">
          <span class="ep-time">⏱ ${fmtTime(ep.t_start)}–${fmtTime(ep.t_end)}</span>
          <span class="ep-badge">${ep.att_formation} vs ${ep.def_formation}</span>
          <span class="ep-sev">Sev ${(ep.severity * 100).toFixed(0)}%</span>
        </div>
        <div class="ep-desc">${ep.description}</div>
        <div class="ep-foot">
          <span>🎬 ${ep.video_name || ep.match_title || ''}</span>
          <span class="ep-cta">▶ Guarda Clip & Lavagna</span>
        </div>
      </div>
    `
    )
    .join('');

  container.querySelectorAll('.ep-card').forEach((card) => {
    card.addEventListener('click', () => {
      const ep = episodes[Number(card.dataset.idx)];
      openEpisodeModal(ep);
    });
  });
}

// =========================================================================
// EPISODE INSPECTOR MODAL (2D Whiteboard + Exact Video Clip Player!)
// =========================================================================
function openEpisodeModal(ep) {
  const modal = document.getElementById('episodeModal');
  const title = document.getElementById('epModalTitle');
  const sub = document.getElementById('epModalSub');
  const canvas = document.getElementById('epModalCanvas');
  const video = document.getElementById('epModalVideo');

  title.textContent = `${ep.zone_name} — ${BT_LABELS[ep.breakthrough_type] || ep.breakthrough_type}`;
  sub.textContent = ep.description;
  modal.style.display = 'flex';

  const snap = ep.snapshot || {};
  drawUndefendablePitch(canvas, {
    defPts: snap.def_pts || [],
    attPts: snap.att_pts || [],
    metrics: {
      backline_x: snap.backline_x,
      midline_x: snap.midline_x,
      frontline_x: snap.frontline_x,
    },
    vectors: [
      {
        x1: ep.origin_x,
        y1: ep.origin_y,
        x2: ep.target_x,
        y2: ep.target_y,
        color: '#38bdf8',
        width: 3.5,
      },
    ],
  });

  const openB2dBtn = document.getElementById('btnEpOpenBoard2d');
  if (openB2dBtn) {
    openB2dBtn.onclick = () => {
      modal.style.display = 'none';
      if (video) video.pause();
      if (ep.match_id) openBoard2DMatch(ep.match_id, ep.t_start || 0);
    };
  }

  if (ep.video_path) {
    const srcUrl = `/api/video-stream?path=${encodeURIComponent(ep.video_path)}`;
    if (video.dataset.loadedPath !== ep.video_path) {
      video.src = srcUrl;
      video.dataset.loadedPath = ep.video_path;
    }
    const seekTo = Math.max(0, (ep.t_start || 0) - 1.5);
    const doSeek = () => {
      try {
        video.currentTime = seekTo;
        video.play().catch(() => {});
      } catch (_) {}
    };
    if (video.readyState >= 1) doSeek();
    else video.addEventListener('loadedmetadata', doSeek, { once: true });
  }
}

// =========================================================================
// RESUMABLE BATCH INDEXER & DATABASE TAB
// =========================================================================
function renderBatchHistory(batches, matches) {
  const bWrap = document.getElementById('batchCursorsList');
  if (bWrap) {
    if (!batches.length) {
      bWrap.innerHTML = '<div class="empty-note">Nessuna sessione batch ancora avviata. Inserisci il percorso della tua cartella di partite qui sopra.</div>';
    } else {
      bWrap.innerHTML = batches
        .map(
          (b) => `
          <div class="batch-row">
            <div class="br-left">
              <div class="br-path">📁 ${b.folder_path}</div>
              <div class="br-meta">
                Cursore: <strong>Partita ${b.current_index} / ${b.total_videos}</strong> •
                Completate: ${b.completed_count} • Errori: ${b.failed_count} •
                ${b.fps} fps • Stato: <span class="st-pill st-${b.status}">${b.status.toUpperCase()}</span>
              </div>
              <div class="br-msg">${b.last_message || ''}</div>
            </div>
            ${
              b.status !== 'done'
                ? `<button class="btn btn-primary btn-sm btn-resume-batch" data-bid="${b.batch_id}" data-folder="${b.folder_path}" data-fps="${b.fps}">▶ Riprendi da #${Math.min(b.total_videos, b.current_index + 1)}</button>`
                : `<span class="done-tag">✅ Completato</span>`
            }
          </div>
        `
        )
        .join('');

      bWrap.querySelectorAll('.btn-resume-batch').forEach((btn) => {
        btn.addEventListener('click', () => {
          const q = document.getElementById('batchQualitySelect')?.value || 'high';
          const limVal = document.getElementById('batchMaxMatches')?.value;
          const lim = limVal && Number(limVal) > 0 ? Number(limVal) : null;
          startBatchJob(btn.dataset.folder, Number(btn.dataset.fps), q, lim, false, btn.dataset.bid);
        });
      });
    }
  }

  renderMatchesTable(matches);
}

function renderMatchesTable(matches, totalCount = null) {
  const mBody = document.getElementById('indexedMatchesBody');
  const cntLbl = document.getElementById('matchesCountLabel');
  if (cntLbl && totalCount !== null) {
    cntLbl.innerHTML = `Mostrate <strong>${matches.length}</strong> di <strong>${totalCount}</strong> partite nel database. Clicca <strong>📋 Lavagna 2D</strong> per aprirla affiancata al video.`;
  }
  if (!mBody) return;
  if (!matches.length) {
    mBody.innerHTML = '<tr><td colspan="8" class="empty-note">Nessuna partita trovata nel database tattico.</td></tr>';
    return;
  }
  mBody.innerHTML = matches
    .map(
      (m) => `
      <tr>
        <td><strong>${m.match_title}</strong><div class="td-sub">${m.video_name}</div></td>
        <td>${m.team_left} vs ${m.team_right}</td>
        <td>${m.fps} fps</td>
        <td>${m.valid_tactical_frames} / ${m.frames_sampled}</td>
        <td>${m.scene_cuts}</td>
        <td>${(m.processing_sec || 0).toFixed(1)}s</td>
        <td><span class="st-pill st-${m.status}">${m.status}</span></td>
        <td>
          ${
            m.status === 'done' && m.board_path
              ? `<button class="btn btn-accent btn-sm btn-open-b2d" data-mid="${m.match_id}">📋 Lavagna 2D</button>`
              : m.status === 'done' && m.video_path
              ? `<button class="btn btn-secondary btn-sm btn-prefill-ex2d" data-vpath="${m.video_path}" title="Estrai ora la Lavagna 2D completa (25Hz Palla + Palle Inattive) per questa partita">⚡ Estrai 2D</button>`
              : `<span class="td-sub">—</span>`
          }
        </td>
      </tr>
    `
    )
    .join('');

  mBody.querySelectorAll('.btn-open-b2d').forEach((btn) => {
    btn.addEventListener('click', () => openBoard2DMatch(btn.dataset.mid));
  });
  mBody.querySelectorAll('.btn-prefill-ex2d').forEach((btn) => {
    btn.addEventListener('click', () => {
      const inp = document.getElementById('ex2dCustomPath');
      if (inp) inp.value = btn.dataset.vpath || '';
      switchTacticalSubTab('extract2d');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  });
}

async function startBatchJob(folderOrFile, fps, quality = 'fast', maxMatches = null, recursive = true, resumeBatchId = null) {
  const progCard = document.getElementById('batchProgressCard');
  progCard.style.display = 'block';
  document.getElementById('bpMsg').textContent = 'Avvio indicizzazione batch resumable...';
  const zonesOnly = document.getElementById('batchZonesOnly') ? document.getElementById('batchZonesOnly').checked : true;

  const res = await fetch('/api/tactical/batch/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      folder_or_file: folderOrFile,
      fps: Number(fps),
      quality: quality || 'fast',
      max_matches: maxMatches && Number(maxMatches) > 0 ? Number(maxMatches) : null,
      recursive: Boolean(recursive),
      zones_only: Boolean(zonesOnly),
      resume_batch_id: resumeBatchId,
    }),
  });
  const job = await res.json();
  tState.activeBatchJobId = job.job_id;
  document.getElementById('btnPauseBatch').style.display = 'inline-flex';

  if (tState.batchPollTimer) clearInterval(tState.batchPollTimer);
  tState.batchPollTimer = setInterval(async () => {
    try {
      const jr = await fetch(`/api/tactical/jobs/${job.job_id}`);
      const j = await jr.json();
      document.getElementById('bpTitle').textContent = `Batch: Partita ${j.current_index || 0} / ${j.total || '?'} (${j.completed || 0} salvate)`;
      document.getElementById('bpPct').textContent = `${(j.overall_pct || 0).toFixed(1)}%`;
      document.getElementById('bpFill').style.width = `${j.overall_pct || 0}%`;
      document.getElementById('bpMatchFill').style.width = `${j.match_pct || 0}%`;
      document.getElementById('bpMsg').textContent = j.message || '';

      if (j.status === 'done' || j.status === 'paused' || j.status === 'error') {
        clearInterval(tState.batchPollTimer);
        tState.batchPollTimer = null;
        document.getElementById('btnPauseBatch').style.display = 'none';
        await refreshTacticalSummary();
      }
    } catch (e) {
      console.error(e);
    }
  }, 1500);
}

// =========================================================================
// OPPONENT SCOUTING TAB (Upload/Local Video -> Undefendable Zones Dossier!)
// =========================================================================
async function startOpponentScout() {
  const fps = Number(document.getElementById('scoutFpsSelect').value || 2.0);
  const quality = document.getElementById('scoutQualitySelect')?.value || 'ultra';
  const preset = document.getElementById('scoutPresetSelect').value || 'auto';
  const tl = document.getElementById('scoutTeamLeft').value.trim();
  const tr = document.getElementById('scoutTeamRight').value.trim();
  const saveToDb = document.getElementById('scoutSaveToDb').checked;

  const prog = document.getElementById('scoutProgressCard');
  const results = document.getElementById('scoutResultsWrap');
  prog.style.display = 'block';
  results.style.display = 'none';
  document.getElementById('spFill').style.width = '5%';
  document.getElementById('spMsg').textContent = `Avvio analisi tattica avversario (${quality.toUpperCase()} @ ${fps} fps)...`;

  let job;
  if (tState.scoutSourceMode === 'upload') {
    if (!tState.scoutFile) {
      alert('Seleziona prima un file video da caricare.');
      prog.style.display = 'none';
      return;
    }
    const fd = new FormData();
    fd.append('file', tState.scoutFile);
    fd.append('fps', String(fps));
    fd.append('quality', quality);
    fd.append('preset', preset);
    fd.append('team_left_name', tl);
    fd.append('team_right_name', tr);
    fd.append('save_to_db', String(saveToDb));
    const res = await fetch('/api/tactical/scout-upload', { method: 'POST', body: fd });
    job = await res.json();
  } else {
    const vpath = document.getElementById('scoutCustomPath').value.trim() || document.getElementById('scoutLocalSelect').value;
    if (!vpath) {
      alert('Seleziona un video locale o incolla il percorso del file.');
      prog.style.display = 'none';
      return;
    }
    const res = await fetch('/api/tactical/scout', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        video_path: vpath,
        fps,
        quality,
        preset,
        team_left_name: tl || null,
        team_right_name: tr || null,
        save_to_db: saveToDb,
      }),
    });
    job = await res.json();
  }

  tState.activeScoutJobId = job.job_id;
  if (tState.scoutPollTimer) clearInterval(tState.scoutPollTimer);
  tState.scoutPollTimer = setInterval(async () => {
    try {
      const jr = await fetch(`/api/tactical/jobs/${job.job_id}`);
      const j = await jr.json();
      document.getElementById('spPct').textContent = `${(j.overall_pct || 0).toFixed(1)}%`;
      document.getElementById('spFill').style.width = `${j.overall_pct || 0}%`;
      document.getElementById('spMsg').textContent = j.message || '';

      if (j.status === 'done') {
        clearInterval(tState.scoutPollTimer);
        tState.scoutDossier = j.result;
        renderScoutDossier(j.result);
        refreshTacticalSummary();
      } else if (j.status === 'error') {
        clearInterval(tState.scoutPollTimer);
        document.getElementById('spMsg').textContent = `❌ ${j.error || 'Errore scouting'}`;
      }
    } catch (e) {
      console.error(e);
    }
  }, 1200);
}

function renderScoutDossier(dossier) {
  const wrap = document.getElementById('scoutResultsWrap');
  wrap.style.display = 'block';
  const teamKeys = Object.keys(dossier.teams || {});
  if (!teamKeys.length) {
    wrap.innerHTML = '<div class="empty-note">Nessuna fase difensiva valida rilevata in questo video.</div>';
    return;
  }
  tState.scoutSelectedTeam = teamKeys[0];

  const tabsEl = document.getElementById('scoutTeamTabs');
  tabsEl.innerHTML = teamKeys
    .map(
      (tk) => `
      <button class="stab ${tk === tState.scoutSelectedTeam ? 'active' : ''}" data-tk="${tk}">
        🛡️ ${dossier.teams[tk].team_name} (${dossier.teams[tk].primary_formation})
      </button>
    `
    )
    .join('');

  tabsEl.querySelectorAll('.stab').forEach((btn) => {
    btn.addEventListener('click', () => {
      tState.scoutSelectedTeam = btn.dataset.tk;
      tabsEl.querySelectorAll('.stab').forEach((b) => b.classList.toggle('active', b === btn));
      renderScoutTeamPanel(dossier.teams[tState.scoutSelectedTeam]);
    });
  });

  renderScoutTeamPanel(dossier.teams[tState.scoutSelectedTeam]);
}

function renderScoutTeamPanel(tr) {
  if (!tr) return;
  document.getElementById('scoutDnaHeader').innerHTML = `
    <div>
      <h3>Report Zone Indifendibili — ${tr.team_name}</h3>
      <p class="panel-sub">Struttura Difensiva Principale: <strong>${tr.primary_formation} (${tr.primary_block})</strong> • ${tr.total_defending_frames} frame difensivi analizzati</p>
    </div>
  `;

  const topStruct = tr.structures && tr.structures[0];
  const vectors = (tr.recommended_blueprints || []).slice(0, 4).map((b) => ({
    x1: b.avg_vector.x1,
    y1: b.avg_vector.y1,
    x2: b.avg_vector.x2,
    y2: b.avg_vector.y2,
    color: '#22d3ee',
  }));

  drawUndefendablePitch(document.getElementById('scoutPitchCanvas'), {
    grid: tr.overall_undefendable_grid,
    metrics: topStruct
      ? {
          backline_x: topStruct.avg_backline_x,
          midline_x: Math.round((topStruct.avg_backline_x - topStruct.avg_gap_def_mid) * 10) / 10,
          frontline_x: Math.round((topStruct.avg_backline_x - topStruct.avg_block_length) * 10) / 10,
        }
      : null,
    defPts: topStruct ? topStruct.avg_def_shape : [],
    vectors,
  });

  // Opponent's defensive structure breakdown
  document.getElementById('scoutStructuresList').innerHTML = (tr.structures || [])
    .slice(0, 5)
    .map(
      (s) => `
      <div class="scout-struct-card">
        <div class="ss-top">
          <strong>${s.def_formation} — ${s.block_height}</strong>
          <span class="ss-pct">${s.pct_of_defending}% del tempo</span>
        </div>
        <div class="ss-meta">Linea ${s.avg_backline_x}m • Gap Dif-Cen ${s.avg_gap_def_mid}m • Match nel DB: ${s.db_matches_backing} (${s.db_episodes_backing} episodi)</div>
        <div class="ss-zones">
          ${(s.vulnerable_zones || [])
            .slice(0, 3)
            .map((z) => `<span class="vuln-chip">🔥 ${z.zone_name} (${z.vulnerability_index})</span>`)
            .join('')}
        </div>
      </div>
    `
    )
    .join('');

  // Recommended Attack Blueprints matched from the DB
  document.getElementById('scoutBlueprintsList').innerHTML = (tr.recommended_blueprints || []).length
    ? tr.recommended_blueprints
        .slice(0, 6)
        .map(
          (b) => `
        <div class="bp-card">
          <div class="bp-top">
            <span class="bp-pill">${b.att_formation} vs ${b.against_formation}</span>
            <span class="bp-type">${BT_LABELS[b.breakthrough_type] || b.breakthrough_type}</span>
            <span class="bp-cnt">${b.count}× DB</span>
          </div>
          <div class="bp-zone">🎯 Attacca: <strong>${b.zone_name}</strong> (${b.against_block})</div>
        </div>
      `
        )
        .join('')
    : '<div class="empty-note">Indicizza più partite nel Database per arricchire i blueprint consigliati contro questo modulo.</div>';

  // Both opponent's own conceded clips AND DB reference clips!
  renderEpisodeCards(document.getElementById('scoutOppClips'), tr.opponent_conceded_episodes || []);
  renderEpisodeCards(document.getElementById('scoutDbClips'), tr.db_reference_episodes || []);
}

// =========================================================================
// WIRE EVENT LISTENERS
// =========================================================================
export function initTacticalUI() {
  // Top nav entry buttons
  document.getElementById('btnGoTacticalHome')?.addEventListener('click', () => showTacticalView('playbook'));
  document.getElementById('btnHeroOpenTactical')?.addEventListener('click', () => showTacticalView('playbook'));
  document.getElementById('btnGoTacticalStudio')?.addEventListener('click', () => showTacticalView('playbook'));
  document.getElementById('btnGoBoard2dHome')?.addEventListener('click', async () => {
    const res = await fetch('/api/tactical/matches?limit=20');
    const data = await res.json();
    const first = (data.matches || []).find((m) => m.status === 'done' && m.board_path);
    if (first) openBoard2DMatch(first.match_id);
    else showTacticalView('batch');
  });

  // Live paginated search across 1,500+ matches!
  let searchTimer = null;
  document.getElementById('tacMatchSearch')?.addEventListener('input', (e) => {
    clearTimeout(searchTimer);
    const q = e.target.value;
    searchTimer = setTimeout(async () => {
      const res = await fetch(`/api/tactical/matches?q=${encodeURIComponent(q)}&limit=100`);
      const data = await res.json();
      renderMatchesTable(data.matches || [], data.total || 0);
    }, 220);
  });

  document.getElementById('btnTacBackHome')?.addEventListener('click', () => {
    tacticalView.style.display = 'none';
    homeView.style.display = 'block';
  });
  document.getElementById('btnTacGoStudio')?.addEventListener('click', () => {
    tacticalView.style.display = 'none';
    document.getElementById('btnGoStudioNav')?.click();
  });

  // Sub-tabs
  document.querySelectorAll('.tac-subtab').forEach((btn) => {
    btn.addEventListener('click', () => switchTacticalSubTab(btn.dataset.tab));
  });

  // Coach Dashboard controls
  document.getElementById('coachMatchSelect')?.addEventListener('change', (e) => {
    refreshCoachDashboard(e.target.value);
  });
  document.getElementById('btnCoachOpenBoard2d')?.addEventListener('click', () => {
    if (_coachSelectedMatchId) openBoard2DMatch(_coachSelectedMatchId);
  });
  document.getElementById('btnCoachExportDataset')?.addEventListener('click', async (e) => {
    const btn = e.currentTarget;
    const st = document.getElementById('coachExportStatus');
    btn.disabled = true;
    btn.textContent = '⏳ Esportazione dataset...';
    try {
      const res = await fetch('/api/tactical/export-undefendable-dataset', { method: 'POST' });
      const d = await res.json();
      if (st) {
        st.style.display = 'block';
        st.innerHTML = `✅ Dataset esportato: <strong>${d.breakthrough_episodes} episodi</strong> da <strong>${d.matches_done} partite</strong> (train=${d.train_episodes}, val=${d.val_episodes}) → <code>${d.zip_path || 'colab_training/undefendable_dataset.zip'}</code> (${d.zip_mb || 0} MB)`;
      }
      btn.textContent = '✅ Dataset Esportato!';
      setTimeout(() => { btn.disabled = false; btn.textContent = '📦 Esporta Dataset Zone (.zip Colab)'; }, 3000);
    } catch (err) {
      btn.disabled = false;
      btn.textContent = '❌ Errore export';
    }
  });

  // Playbook filters
  document.getElementById('pbBlockFilter')?.addEventListener('change', (e) => {
    tState.selectedBlockHeight = e.target.value;
    loadPlaybook(tState.selectedFormation, tState.selectedBlockHeight);
  });
  document.getElementById('pbGridMode')?.addEventListener('change', (e) => {
    tState.heatmapMode = e.target.value;
    loadPlaybook(tState.selectedFormation, tState.selectedBlockHeight);
  });

  // Instant 3D bundle ingestion button
  document.getElementById('btnIngestBundles')?.addEventListener('click', async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    btn.textContent = '⏳ Importazione in corso...';
    try {
      const res = await fetch('/api/tactical/ingest-bundles', { method: 'POST' });
      const data = await res.json();
      btn.textContent = `✅ Importati ${data.ingested.length} bundle 3D!`;
      await refreshTacticalSummary();
      setTimeout(() => {
        btn.disabled = false;
        btn.textContent = '⚡ Importa Subito Bundle 3D Esistenti (<1s)';
      }, 2500);
    } catch (err) {
      btn.disabled = false;
      btn.textContent = '❌ Errore importazione';
    }
  });

  // Quick 1-click match limit chips (Test 1 / 3 / 5 / 10 / 50 / Tutte)
  const limInput = document.getElementById('batchMaxMatches');
  document.querySelectorAll('.limit-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      if (limInput) limInput.value = chip.dataset.limit || '';
      document.querySelectorAll('.limit-chip').forEach((c) => c.classList.toggle('active', c === chip));
    });
  });
  limInput?.addEventListener('input', () => {
    const v = limInput.value.trim();
    document.querySelectorAll('.limit-chip').forEach((c) => c.classList.toggle('active', (c.dataset.limit || '') === v));
  });

  // Folder Preview & Batch Start / Pause
  document.getElementById('btnPreviewFolder')?.addEventListener('click', async () => {
    const folder = document.getElementById('batchFolderPath').value.trim();
    const rec = document.getElementById('batchRecursive').checked;
    const limVal = document.getElementById('batchMaxMatches')?.value;
    const lim = limVal && Number(limVal) > 0 ? Number(limVal) : null;
    if (!folder) return;
    const res = await fetch(`/api/tactical/preview-folder?path=${encodeURIComponent(folder)}&recursive=${rec}`);
    const data = await res.json();
    const remaining = Math.max(0, data.total - data.already_done);
    const willRun = lim ? Math.min(remaining, lim) : remaining;
    const el = document.getElementById('batchFolderPreview');
    el.style.display = 'block';
    el.innerHTML = `<strong>${data.total} video trovati</strong> (${data.already_done} già nel DB, <strong>${remaining} nuovi</strong> • in questo avvio ne verranno analizzati <strong>${willRun}</strong>): ` +
      data.videos.slice(0, 6).map((v) => `${v.already_indexed ? '✅' : '🆕'} ${v.name}`).join(' • ') +
      (data.total > 6 ? ` ... (+${data.total - 6} altri)` : '');
  });

  document.getElementById('btnStartBatch')?.addEventListener('click', () => {
    const folder = document.getElementById('batchFolderPath').value.trim();
    const fps = Number(document.getElementById('batchFpsSelect').value || 2.0);
    const quality = document.getElementById('batchQualitySelect')?.value || 'high';
    const limVal = document.getElementById('batchMaxMatches')?.value;
    const maxMatches = limVal && Number(limVal) > 0 ? Number(limVal) : null;
    const rec = document.getElementById('batchRecursive').checked;
    if (!folder) {
      alert('Inserisci il percorso di una cartella o di un file video da indicizzare.');
      return;
    }
    startBatchJob(folder, fps, quality, maxMatches, rec, null);
  });

  document.getElementById('btnPauseBatch')?.addEventListener('click', async () => {
    if (!tState.activeBatchJobId) return;
    await fetch(`/api/tactical/batch/${tState.activeBatchJobId}/pause`, { method: 'POST' });
  });

  // Scout Source Tabs (Local vs Upload)
  document.getElementById('tabScoutLocal')?.addEventListener('click', () => {
    tState.scoutSourceMode = 'local';
    document.getElementById('tabScoutLocal').classList.add('active');
    document.getElementById('tabScoutUpload').classList.remove('active');
    document.getElementById('panelScoutLocal').style.display = 'block';
    document.getElementById('panelScoutUpload').style.display = 'none';
  });
  document.getElementById('tabScoutUpload')?.addEventListener('click', () => {
    tState.scoutSourceMode = 'upload';
    document.getElementById('tabScoutUpload').classList.add('active');
    document.getElementById('tabScoutLocal').classList.remove('active');
    document.getElementById('panelScoutUpload').style.display = 'block';
    document.getElementById('panelScoutLocal').style.display = 'none';
  });

  const sDrop = document.getElementById('scoutDropZone');
  const sInput = document.getElementById('scoutFileInput');
  sDrop?.addEventListener('click', () => sInput.click());
  sDrop?.addEventListener('dragover', (e) => { e.preventDefault(); sDrop.classList.add('dragover'); });
  sDrop?.addEventListener('dragleave', () => sDrop.classList.remove('dragover'));
  sDrop?.addEventListener('drop', (e) => {
    e.preventDefault();
    sDrop.classList.remove('dragover');
    if (e.dataTransfer.files[0]) {
      tState.scoutFile = e.dataTransfer.files[0];
      document.getElementById('scoutFileLabel').textContent = `🎞️ ${tState.scoutFile.name} (${(tState.scoutFile.size / 1e6).toFixed(1)} MB)`;
    }
  });
  sInput?.addEventListener('change', () => {
    if (sInput.files[0]) {
      tState.scoutFile = sInput.files[0];
      document.getElementById('scoutFileLabel').textContent = `🎞️ ${tState.scoutFile.name} (${(tState.scoutFile.size / 1e6).toFixed(1)} MB)`;
    }
  });

  document.getElementById('btnStartScout')?.addEventListener('click', startOpponentScout);

  // OmniPitch End-to-End Live Test Tab Wiring & Single-Match 2D Board Extractor
  initExtract2DTabWiring();
  initOmnipitchTabWiring();
  document.getElementById('batchQualitySelect')?.addEventListener('change', updateBatchEta);
  document.getElementById('batchFpsSelect')?.addEventListener('change', updateBatchEta);
  document.getElementById('batchMaxMatches')?.addEventListener('input', updateBatchEta);
  document.getElementById('batchZonesOnly')?.addEventListener('change', updateBatchEta);
  document.querySelectorAll('.limit-chip[data-limit]').forEach((b) => b.addEventListener('click', () => setTimeout(updateBatchEta, 10)));

  // Episode Modal Close
  document.getElementById('btnCloseEpModal')?.addEventListener('click', () => {
    document.getElementById('episodeModal').style.display = 'none';
    const v = document.getElementById('epModalVideo');
    if (v) v.pause();
  });
  document.getElementById('episodeModal')?.addEventListener('click', (e) => {
    if (e.target.id === 'episodeModal') {
      document.getElementById('episodeModal').style.display = 'none';
      const v = document.getElementById('epModalVideo');
      if (v) v.pause();
    }
  });
}

let _omniMode = 'local';
let _omniFile = null;
let _omniPoll = null;
let _omniJobId = null;

function _fmtDuration(mins) {
  if (mins < 1.0) return `${Math.max(10, Math.round(mins * 60))} sec`;
  if (mins < 60.0) return `${mins.toFixed(mins < 10 ? 1 : 0)} min`;
  const h = Math.floor(mins / 60);
  const m = Math.round(mins % 60);
  if (h >= 24) {
    const d = Math.floor(h / 24);
    const rh = h % 24;
    return `${d}g ${rh}h`;
  }
  return m > 0 ? `${h}h ${m}m` : `${h}h`;
}

function updateBatchEta() {
  const box = document.getElementById('batchEtaStrip');
  if (!box) return;
  const q = document.getElementById('batchQualitySelect')?.value || 'fast';
  const fps = parseFloat(document.getElementById('batchFpsSelect')?.value || '0.5');
  const limRaw = document.getElementById('batchMaxMatches')?.value;
  const lim = limRaw && Number(limRaw) > 0 ? Number(limRaw) : 1500;
  const zonesOnly = document.getElementById('batchZonesOnly')?.checked !== false;

  // Calibrated per-90min match time in minutes on NVIDIA RTX 3060/4070 CUDA vs Mac M1 vs CPU
  const qMult = { fast: 1.0, high: 1.55, patches: 2.35, ultra: 3.15 }[q] || 1.0;
  const baseRtx90 = 1.6 * fps * qMult * (zonesOnly ? 0.92 : 1.0);
  const baseCpu90 = baseRtx90 * 5.2;
  const diskGb1500 = zonesOnly ? '~0.8 GB (solo SQLite!)' : '~6.5 GB (SQLite + 1.500 lavagne)';
  box.innerHTML = `
    ⏱ <strong>Stima tempi Database (${q.toUpperCase()} @ ${fps} fps · ${zonesOnly ? 'Solo Zone Indifendibili' : 'Zone + Lavagne 2D'}):</strong>
    1 partita = <strong style="color:#34d399;">~${_fmtDuration(baseRtx90)}</strong> (Windows RTX) / ~${_fmtDuration(baseCpu90)} (CPU) ·
    <strong>${lim} partite</strong> = <strong style="color:#38bdf8;">~${_fmtDuration(baseRtx90 * lim)}</strong> (RTX) ·
    Spazio disco 1.500 partite: <strong>${diskGb1500}</strong>
  `;
}

function updateExtract2DEta() {
  const box = document.getElementById('ex2dEtaBox');
  if (!box) return;
  const q = document.getElementById('ex2dQuality')?.value || 'high';
  const fps = parseFloat(document.getElementById('ex2dFps')?.value || '2.0');
  const ball = document.getElementById('ex2dBallMode')?.value || '25hz';
  const durSec = parseFloat(document.getElementById('ex2dDurationPreset')?.value || '0');
  const durMin = durSec > 0 ? durSec / 60.0 : 90.0;
  const scale = durMin / 90.0;

  const qMult = { fast: 1.0, high: 1.55, patches: 2.35, ultra: 3.15 }[q] || 1.55;
  const plRtx90 = 1.65 * fps * qMult;
  const ballRtx90 = ball === '50hz' ? 14.5 : (ball === '25hz' ? 7.5 : 0.0);
  const totRtx = (plRtx90 + ballRtx90) * scale;
  const totMac = totRtx * 2.45;
  const totCpu = totRtx * 5.2;
  const labelDur = durSec > 0 ? `clip da ${Math.round(durMin)} min` : 'partita intera (90 min)';

  box.innerHTML = `
    ⏱ <strong>Tempo stimato (${labelDur} · ${q.toUpperCase()} @ ${fps} fps + Palla ${ball.toUpperCase()}, senza postura):</strong><br/>
    🟢 <strong>Windows GPU NVIDIA RTX:</strong> ~${_fmtDuration(totRtx)} &nbsp;|&nbsp;
    💻 <strong>Mac Apple Silicon:</strong> ~${_fmtDuration(totMac)} &nbsp;|&nbsp;
    ⚙️ <strong>Solo CPU Windows:</strong> ~${_fmtDuration(totCpu)}
  `;
}

let _ex2dMode = 'local';
let _ex2dFile = null;
let _ex2dPoll = null;
let _ex2dJobId = null;
let _ex2dDoneMatchId = null;

function initExtract2DTabWiring() {
  document.getElementById('btnHeroExtract2D')?.addEventListener('click', () => {
    showTacticalView('extract2d');
  });

  // Preset cards
  const PRESETS = {
    fast_base: { q: 'fast', fps: '1.5', ball: 'base' },
    pro_25hz: { q: 'high', fps: '2.0', ball: '25hz' },
    patches_25hz: { q: 'patches', fps: '2.5', ball: '25hz' },
    ultra_50hz: { q: 'ultra', fps: '3.0', ball: '50hz' },
  };
  document.querySelectorAll('.ex2d-preset-card').forEach((card) => {
    card.addEventListener('click', () => {
      const cfg = PRESETS[card.dataset.preset];
      if (!cfg) return;
      document.querySelectorAll('.ex2d-preset-card').forEach((c) => {
        c.classList.remove('active');
        c.style.border = '1px solid rgba(148,163,184,0.22)';
        c.style.background = 'rgba(15,23,42,0.7)';
      });
      card.classList.add('active');
      card.style.border = '2px solid #38bdf8';
      card.style.background = 'rgba(14,165,233,0.14)';
      document.getElementById('ex2dQuality').value = cfg.q;
      document.getElementById('ex2dFps').value = cfg.fps;
      document.getElementById('ex2dBallMode').value = cfg.ball;
      updateExtract2DEta();
    });
  });

  ['ex2dQuality', 'ex2dFps', 'ex2dBallMode', 'ex2dDurationPreset'].forEach((id) => {
    document.getElementById(id)?.addEventListener('change', updateExtract2DEta);
  });
  updateExtract2DEta();

  document.getElementById('tabEx2dLocal')?.addEventListener('click', () => {
    _ex2dMode = 'local';
    document.getElementById('tabEx2dLocal').classList.add('active');
    document.getElementById('tabEx2dUpload').classList.remove('active');
    document.getElementById('panelEx2dLocal').style.display = 'block';
    document.getElementById('panelEx2dUpload').style.display = 'none';
  });
  document.getElementById('tabEx2dUpload')?.addEventListener('click', () => {
    _ex2dMode = 'upload';
    document.getElementById('tabEx2dUpload').classList.add('active');
    document.getElementById('tabEx2dLocal').classList.remove('active');
    document.getElementById('panelEx2dUpload').style.display = 'block';
    document.getElementById('panelEx2dLocal').style.display = 'none';
  });

  const dZone = document.getElementById('ex2dDropZone');
  const dIn = document.getElementById('ex2dFileInput');
  dZone?.addEventListener('click', () => dIn.click());
  dZone?.addEventListener('dragover', (e) => { e.preventDefault(); dZone.classList.add('dragover'); });
  dZone?.addEventListener('dragleave', () => dZone.classList.remove('dragover'));
  dZone?.addEventListener('drop', (e) => {
    e.preventDefault();
    dZone.classList.remove('dragover');
    if (e.dataTransfer.files[0]) {
      _ex2dFile = e.dataTransfer.files[0];
      document.getElementById('ex2dFileLabel').textContent = `🎞️ ${_ex2dFile.name} (${(_ex2dFile.size / 1e6).toFixed(1)} MB)`;
    }
  });
  dIn?.addEventListener('change', () => {
    if (dIn.files[0]) {
      _ex2dFile = dIn.files[0];
      document.getElementById('ex2dFileLabel').textContent = `🎞️ ${_ex2dFile.name} (${(_ex2dFile.size / 1e6).toFixed(1)} MB)`;
    }
  });

  document.getElementById('btnStopEx2d')?.addEventListener('click', async () => {
    if (!_ex2dJobId) return;
    document.getElementById('btnStopEx2d').disabled = true;
    document.getElementById('ex2dMsg').textContent = '🛑 Arresto in corso...';
    try { await fetch(`/api/tactical/jobs/${_ex2dJobId}/cancel`, { method: 'POST' }); } catch (_) {}
  });

  document.getElementById('btnOpenExtractedBoard')?.addEventListener('click', () => {
    if (_ex2dDoneMatchId) openBoard2DMatch(_ex2dDoneMatchId);
  });

  document.getElementById('btnStartEx2d')?.addEventListener('click', async () => {
    const quality = document.getElementById('ex2dQuality')?.value || 'high';
    const fps = parseFloat(document.getElementById('ex2dFps')?.value || '2.0');
    const ballMode = document.getElementById('ex2dBallMode')?.value || '25hz';
    const durSec = parseFloat(document.getElementById('ex2dDurationPreset')?.value || '0');
    const startSec = parseFloat(document.getElementById('ex2dStartSec')?.value || '0');
    const preset = document.getElementById('ex2dPreset')?.value || 'auto';
    const tl = document.getElementById('ex2dTeamLeft')?.value.trim() || '';
    const tr = document.getElementById('ex2dTeamRight')?.value.trim() || '';

    const progCard = document.getElementById('ex2dProgressCard');
    const doneBanner = document.getElementById('ex2dDoneBanner');
    const stopBtn = document.getElementById('btnStopEx2d');
    if (stopBtn) stopBtn.disabled = false;
    progCard.style.display = 'block';
    doneBanner.style.display = 'none';
    document.getElementById('ex2dPct').textContent = '0%';
    document.getElementById('ex2dFill').style.width = '0%';
    document.getElementById('ex2dMsg').textContent = 'Avvio estrazione Lavagna 2D...';

    let job = null;
    try {
      if (_ex2dMode === 'upload') {
        if (!_ex2dFile) {
          alert('Seleziona o trascina un video prima di iniziare!');
          progCard.style.display = 'none';
          return;
        }
        const fd = new FormData();
        fd.append('file', _ex2dFile);
        fd.append('quality', quality);
        fd.append('fps', String(fps));
        fd.append('ball_mode', ballMode);
        fd.append('preset', preset);
        fd.append('start_sec', String(startSec));
        fd.append('duration_sec', String(durSec));
        fd.append('team_left_name', tl);
        fd.append('team_right_name', tr);
        document.getElementById('ex2dMsg').textContent = `Caricamento ${_ex2dFile.name} in locale...`;
        const r = await fetch('/api/tactical/extract-board2d-upload', { method: 'POST', body: fd });
        if (!r.ok) throw new Error(await r.text());
        job = await r.json();
      } else {
        const vpath = document.getElementById('ex2dCustomPath')?.value.trim() || document.getElementById('ex2dLocalSelect')?.value;
        if (!vpath) {
          alert('Incolla il percorso di un file video o selezionane uno dal menu!');
          progCard.style.display = 'none';
          return;
        }
        const r = await fetch('/api/tactical/extract-board2d', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            video_path: vpath,
            quality,
            fps,
            ball_mode: ballMode,
            preset,
            start_sec: startSec,
            duration_sec: durSec > 0 ? durSec : null,
            team_left_name: tl || null,
            team_right_name: tr || null,
          }),
        });
        if (!r.ok) throw new Error(await r.text());
        job = await r.json();
      }
    } catch (err) {
      document.getElementById('ex2dMsg').textContent = `❌ ${err.message || err}`;
      return;
    }

    if (_ex2dPoll) clearInterval(_ex2dPoll);
    _ex2dJobId = job.job_id;
    _ex2dPoll = setInterval(async () => {
      try {
        const pr = await fetch(`/api/tactical/jobs/${job.job_id}`);
        if (!pr.ok) return;
        const j = await pr.json();
        document.getElementById('ex2dPct').textContent = `${(j.overall_pct || 0).toFixed(1)}%`;
        document.getElementById('ex2dFill').style.width = `${j.overall_pct || 0}%`;
        document.getElementById('ex2dMsg').textContent = j.message || '';
        if (j.status === 'done' && j.result) {
          clearInterval(_ex2dPoll);
          _ex2dJobId = null;
          _ex2dDoneMatchId = j.result.match_id;
          doneBanner.style.display = 'flex';
          document.getElementById('ex2dDoneText').innerHTML = `
            ✅ <strong>Lavagna 2D pronta:</strong> ${j.result.match_title || j.result.match_id} ·
            <strong>${j.result.valid_frames}</strong> frame tattici ·
            <strong>${j.result.set_pieces_count}</strong> Palle Inattive rilevate ·
            <strong>${j.result.episodes}</strong> episodi di rottura!
          `;
          refreshTacticalSummary();
        } else if (j.status === 'cancelled') {
          clearInterval(_ex2dPoll);
          _ex2dJobId = null;
          document.getElementById('ex2dMsg').textContent = `🛑 ${j.message || 'Estrazione fermata.'}`;
        } else if (j.status === 'error') {
          clearInterval(_ex2dPoll);
          _ex2dJobId = null;
          document.getElementById('ex2dMsg').textContent = `❌ ${j.error || 'Errore estrazione Lavagna 2D'}`;
        }
      } catch (e) {
        console.error(e);
      }
    }, 1000);
  });
}

async function refreshOmnipitchStatus() {
  const badge = document.getElementById('omniModelBadge');
  if (!badge) return;
  try {
    const res = await fetch('/api/omnipitch/status');
    const st = await res.json();
    if (st.ready) {
      badge.textContent = `✅ Modello pronto: ${st.weights_name} (${st.weights_mb} MB)`;
      badge.style.borderColor = 'rgba(52,211,153,0.45)';
      badge.style.color = '#34d399';
    } else {
      badge.textContent = '⚠️ Copia omnipitch_yolo11_pose.pt in match3d/models/';
      badge.style.borderColor = 'rgba(251,191,36,0.45)';
      badge.style.color = '#fbbf24';
    }
  } catch (e) {
    badge.textContent = '⚠️ Stato modello non disponibile';
  }
}

function initOmnipitchTabWiring() {
  document.getElementById('btnHeroOmnipitch')?.addEventListener('click', () => {
    showTacticalView('omnipitch');
  });
  document.getElementById('tabOmniLocal')?.addEventListener('click', () => {
    _omniMode = 'local';
    document.getElementById('tabOmniLocal').classList.add('active');
    document.getElementById('tabOmniUpload').classList.remove('active');
    document.getElementById('panelOmniLocal').style.display = 'block';
    document.getElementById('panelOmniUpload').style.display = 'none';
  });
  document.getElementById('tabOmniUpload')?.addEventListener('click', () => {
    _omniMode = 'upload';
    document.getElementById('tabOmniUpload').classList.add('active');
    document.getElementById('tabOmniLocal').classList.remove('active');
    document.getElementById('panelOmniUpload').style.display = 'block';
    document.getElementById('panelOmniLocal').style.display = 'none';
  });

  const oDrop = document.getElementById('omniDropZone');
  const oIn = document.getElementById('omniFileInput');
  oDrop?.addEventListener('click', () => oIn.click());
  oDrop?.addEventListener('dragover', (e) => { e.preventDefault(); oDrop.classList.add('dragover'); });
  oDrop?.addEventListener('dragleave', () => oDrop.classList.remove('dragover'));
  oDrop?.addEventListener('drop', (e) => {
    e.preventDefault();
    oDrop.classList.remove('dragover');
    if (e.dataTransfer.files[0]) {
      _omniFile = e.dataTransfer.files[0];
      document.getElementById('omniFileLabel').textContent = `🎞️ ${_omniFile.name} (${(_omniFile.size / 1e6).toFixed(1)} MB)`;
    }
  });
  oIn?.addEventListener('change', () => {
    if (oIn.files[0]) {
      _omniFile = oIn.files[0];
      document.getElementById('omniFileLabel').textContent = `🎞️ ${_omniFile.name} (${(_omniFile.size / 1e6).toFixed(1)} MB)`;
    }
  });

  document.getElementById('btnStopOmniTest')?.addEventListener('click', async () => {
    if (!_omniJobId) return;
    const stopBtn = document.getElementById('btnStopOmniTest');
    if (stopBtn) stopBtn.disabled = true;
    document.getElementById('omniMsg').textContent = '🛑 Arresto immediato in corso...';
    try {
      await fetch(`/api/tactical/jobs/${_omniJobId}/cancel`, { method: 'POST' });
    } catch (e) {
      console.error(e);
    }
  });

  document.getElementById('btnStartOmniTest')?.addEventListener('click', async () => {
    const startSec = parseFloat(document.getElementById('omniStartSec')?.value || '60');
    const durSec = parseFloat(document.getElementById('omniDurationSec')?.value || '12');
    const fps = parseFloat(document.getElementById('omniFpsSelect')?.value || '25');
    const progCard = document.getElementById('omniProgressCard');
    const resWrap = document.getElementById('omniResultsWrap');
    const stopBtn = document.getElementById('btnStopOmniTest');
    if (stopBtn) stopBtn.disabled = false;
    progCard.style.display = 'block';
    resWrap.style.display = 'none';
    document.getElementById('omniPct').textContent = '0%';
    document.getElementById('omniFill').style.width = '0%';
    document.getElementById('omniMsg').textContent = 'Avvio job OmniPitch End-to-End...';

    let job = null;
    try {
      if (_omniMode === 'upload') {
        if (!_omniFile) {
          alert('Seleziona o trascina un file video prima di avviare il test!');
          progCard.style.display = 'none';
          return;
        }
        const fd = new FormData();
        fd.append('file', _omniFile);
        fd.append('start_sec', String(startSec));
        fd.append('duration_sec', String(durSec));
        fd.append('fps', String(fps));
        document.getElementById('omniMsg').textContent = `Caricamento ${_omniFile.name} in locale...`;
        const r = await fetch('/api/omnipitch/upload', { method: 'POST', body: fd });
        if (!r.ok) throw new Error(await r.text());
        job = await r.json();
      } else {
        const vpath = document.getElementById('omniCustomPath')?.value.trim() || document.getElementById('omniLocalSelect')?.value;
        if (!vpath) {
          alert('Inserisci il percorso di un video o selezionane uno dal workspace!');
          progCard.style.display = 'none';
          return;
        }
        const r = await fetch('/api/omnipitch/test', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ video_path: vpath, start_sec: startSec, duration_sec: durSec, fps }),
        });
        if (!r.ok) throw new Error(await r.text());
        job = await r.json();
      }
    } catch (err) {
      document.getElementById('omniMsg').textContent = `❌ ${err.message || err}`;
      return;
    }

    if (_omniPoll) clearInterval(_omniPoll);
    _omniJobId = job.job_id;
    _omniPoll = setInterval(async () => {
      try {
        const pr = await fetch(`/api/tactical/jobs/${job.job_id}`);
        if (!pr.ok) return;
        const j = await pr.json();
        document.getElementById('omniPct').textContent = `${(j.overall_pct || 0).toFixed(1)}%`;
        document.getElementById('omniFill').style.width = `${j.overall_pct || 0}%`;
        document.getElementById('omniMsg').textContent = j.message || '';
        if (j.status === 'done' && j.result) {
          clearInterval(_omniPoll);
          const r = j.result;
          resWrap.style.display = 'block';
          document.getElementById('omniResMeta').textContent =
            `${r.video} • ${r.frames_processed} frame elaborati in ${r.elapsed_sec}s (${r.throughput_fps} fps su Mac)`;
          document.getElementById('omniKpiRow').innerHTML = `
            <div class="tac-kpi"><div class="tk-val">${r.avg_players_per_frame}</div><div class="tk-lbl">Giocatori / Frame</div></div>
            <div class="tac-kpi"><div class="tk-val">${r.avg_17kpt_skeletons_per_frame} (${r.skeleton_coverage_pct}%)</div><div class="tk-lbl">Scheletri 17-kpt</div></div>
            <div class="tac-kpi"><div class="tk-val">${r.ball_lock_pct}%</div><div class="tk-lbl">Lock Palla (conf ${r.ball_avg_conf})</div></div>
            <div class="tac-kpi"><div class="tk-val">${Object.entries(r.posture_breakdown || {}).map(([k, v]) => `${k.split('_')[0]}:${v}`).join(' · ')}</div><div class="tk-lbl">Posture Rilevate</div></div>
          `;
          const vEl = document.getElementById('omniResultVideo');
          if (vEl && r.video_url) {
            vEl.src = `${r.video_url}?t=${Date.now()}`;
            vEl.load();
          }
          const gEl = document.getElementById('omniResultGrid');
          const gLk = document.getElementById('omniResultGridLink');
          if (gEl && r.grid_url) {
            const url = `${r.grid_url}?t=${Date.now()}`;
            gEl.src = url;
            if (gLk) gLk.href = url;
          }
        } else if (j.status === 'cancelled') {
          clearInterval(_omniPoll);
          _omniJobId = null;
          document.getElementById('omniMsg').textContent = `🛑 ${j.message || 'Analisi fermata.'}`;
        } else if (j.status === 'error') {
          clearInterval(_omniPoll);
          _omniJobId = null;
          document.getElementById('omniMsg').textContent = `❌ ${j.error || 'Errore test OmniPitch'}`;
        }
      } catch (e) {
        console.error(e);
      }
    }, 1000);
  });
}
