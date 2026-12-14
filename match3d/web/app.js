import * as THREE from '/static/vendor/three.module.min.js';
import { OrbitControls } from '/static/vendor/OrbitControls.js';
import { initTacticalUI, showTacticalView } from '/static/tactical_ui.js';
import { initBoard2DUI, openBoard2DMatch } from '/static/board2d_ui.js';

const PITCH_L = 105.0;
const PITCH_W = 68.0;
const HALF_L = PITCH_L / 2;
const HALF_W = PITCH_W / 2;

// Convert FIFA pitch meters (x in [0,105], y in [0,68], z >= 0) -> Three.js world (X, Y=up, Z)
const to3D = (xm, ym, zm = 0) => new THREE.Vector3(xm - HALF_L, zm, ym - HALF_W);

// DOM refs
const viewportEl = document.getElementById('viewport3d');
const bundleSelect = document.getElementById('bundleSelect');
const sbLeftColor = document.getElementById('sbLeftColor');
const sbRightColor = document.getElementById('sbRightColor');
const sbLeftName = document.getElementById('sbLeftName');
const sbRightName = document.getElementById('sbRightName');
const sbClock = document.getElementById('sbClock');
const sbHalf = document.getElementById('sbHalf');
const activeCamBadge = document.getElementById('activeCamBadge');
const camGrid = document.getElementById('camGrid');
const btnTripodMode = document.getElementById('btnTripodMode');
const tripodControls = document.getElementById('tripodControls');
const tripodHeight = document.getElementById('tripodHeight');
const tripodHVal = document.getElementById('tripodHVal');
const tripodTrackBall = document.getElementById('tripodTrackBall');
const povModeRow = document.getElementById('povModeRow');
const povPlayerLabel = document.getElementById('povPlayerLabel');
const btnPovFirst = document.getElementById('btnPovFirst');
const btnPovThird = document.getElementById('btnPovThird');
const btnPovExit = document.getElementById('btnPovExit');
const rosterList = document.getElementById('rosterList');
const rtabLeft = document.getElementById('rtabLeft');
const rtabRight = document.getElementById('rtabRight');
const hudBanner = document.getElementById('hudBanner');
const hintPill = document.getElementById('hintPill');
const btnPlay = document.getElementById('btnPlay');
const btnStepBack = document.getElementById('btnStepBack');
const btnStepFwd = document.getElementById('btnStepFwd');
const speedSelect = document.getElementById('speedSelect');
const timeSlider = document.getElementById('timeSlider');
const timeCurrent = document.getElementById('timeCurrent');
const timeTotal = document.getElementById('timeTotal');
const liveOwner = document.getElementById('liveOwner');
const eventMarkers = document.getElementById('eventMarkers');
const minimapCanvas = document.getElementById('minimapCanvas');
const minimapCtx = minimapCanvas.getContext('2d');
const minimapMeta = document.getElementById('minimapMeta');
const pipBox = document.getElementById('pipBox');
const pipVideo = document.getElementById('pipVideo');
const btnClosePip = document.getElementById('btnClosePip');

// Overlay checkboxes
const chkStadium = document.getElementById('chkStadium');
const chkLabels = document.getElementById('chkLabels');
const chkBallTrail = document.getElementById('chkBallTrail');
const chkPlayerTrails = document.getElementById('chkPlayerTrails');
const chkVoronoi = document.getElementById('chkVoronoi');
const chkOffside = document.getElementById('chkOffside');
const chkPassNet = document.getElementById('chkPassNet');
const chkPipVideo = document.getElementById('chkPipVideo');

// Views & Homepage DOM refs
const homeView = document.getElementById('homeView');
const studioView = document.getElementById('studioView');
const studioSubTitle = document.getElementById('studioSubTitle');
const statsModal = document.getElementById('statsModal');
const btnDownloadCsvModal = document.getElementById('btnDownloadCsvModal');

const tabUpload = document.getElementById('tabUpload');
const tabLocal = document.getElementById('tabLocal');
const panelUpload = document.getElementById('panelUpload');
const panelLocal = document.getElementById('panelLocal');
const dropZone = document.getElementById('dropZone');
const homeUploadInput = document.getElementById('homeUploadInput');
const selectedFileCard = document.getElementById('selectedFileCard');
const sfName = document.getElementById('sfName');
const sfMeta = document.getElementById('sfMeta');
const btnClearFile = document.getElementById('btnClearFile');
const homeLocalSelect = document.getElementById('homeLocalSelect');
const homeCustomPath = document.getElementById('homeCustomPath');
const homeMatchTitle = document.getElementById('homeMatchTitle');
const homePreset = document.getElementById('homePreset');
const homeFps = document.getElementById('homeFps');
const customTeamsRow = document.getElementById('customTeamsRow');
const homeTeamLeft = document.getElementById('homeTeamLeft');
const homeTeamRight = document.getElementById('homeTeamRight');
const btnHomeStartRecon = document.getElementById('btnHomeStartRecon');
const homeProgressCard = document.getElementById('homeProgressCard');
const hpTitle = document.getElementById('hpTitle');
const hpElapsed = document.getElementById('hpElapsed');
const hpPct = document.getElementById('hpPct');
const hpFill = document.getElementById('hpFill');
const hpMsg = document.getElementById('hpMsg');
const stageStepper = document.getElementById('stageStepper');
const hpDoneRow = document.getElementById('hpDoneRow');
const btnLaunchNewBundle = document.getElementById('btnLaunchNewBundle');
const libraryGrid = document.getElementById('libraryGrid');

// Global App State
const state = {
  activeView: 'home', // 'home' | 'studio'
  sourceTab: 'upload', // 'upload' | 'local'
  selectedFile: null,
  currentBundleName: null,
  latestBundleName: null,
  bundle: null,
  playing: true,
  playSpeed: 1.0,
  currentTime: 0.0,
  duration: 0.0,
  cameraMode: 'orbit',
  selectedPlayerIdx: -1,
  rosterTeam: 'team_left',
  placingTripod: false,
  tripodPos: new THREE.Vector3(0, 3.0, 28),
  camSmoothPos: new THREE.Vector3(0, 42, 62),
  camSmoothLook: new THREE.Vector3(0, 0, 0),
  flyKeys: new Set(),
  flyYaw: 0,
  flyPitch: -0.35,
  flyDragging: false,
  lastMouse: { x: 0, y: 0 },
  statsSortCol: 'distance_observed_m',
  statsSortAsc: false,
  activeJobId: null,
};

// ============================================================
// THREE.JS SCENE, RENDERER, LIGHTS & STADIUM BUILDER
// ============================================================
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x070d18);
scene.fog = new THREE.FogExp2(0x070d18, 0.0024);

const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.25, 650);
camera.position.set(0, 46, 68);

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.12;
viewportEl.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.492;
controls.minDistance = 4;
controls.maxDistance = 210;
controls.target.set(0, 0, 0);

// Stadium Lighting (4 corner floodlights + ambient hemisphere)
const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x163822, 0.85);
scene.add(hemiLight);

const mainSun = new THREE.DirectionalLight(0xffffff, 1.35);
mainSun.position.set(22, 68, 42);
mainSun.castShadow = true;
mainSun.shadow.mapSize.set(2048, 2048);
mainSun.shadow.camera.near = 10;
mainSun.shadow.camera.far = 210;
const dShadow = 74;
mainSun.shadow.camera.left = -dShadow;
mainSun.shadow.camera.right = dShadow;
mainSun.shadow.camera.top = dShadow;
mainSun.shadow.camera.bottom = -dShadow;
mainSun.shadow.bias = -0.0005;
scene.add(mainSun);

const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.48);
fillLight.position.set(-45, 52, -38);
scene.add(fillLight);

// Scene Groups
const pitchGroup = new THREE.Group();
const stadiumGroup = new THREE.Group();
const entitiesGroup = new THREE.Group();
const overlaysGroup = new THREE.Group();
scene.add(pitchGroup, stadiumGroup, entitiesGroup, overlaysGroup);

// Procedural High-Res FIFA 105x68m Pitch Canvas Texture
function createPitchTexture() {
  const cw = 2100, ch = 1360;
  const cvs = document.createElement('canvas');
  cvs.width = cw; cvs.height = ch;
  const ctx = cvs.getContext('2d');
  const sx = cw / PITCH_L, sy = ch / PITCH_W;

  // 18 alternating mowed grass stripes
  const nStripes = 18;
  const sw = cw / nStripes;
  for (let i = 0; i < nStripes; i++) {
    ctx.fillStyle = i % 2 === 0 ? '#2c7739' : '#246631';
    ctx.fillRect(i * sw, 0, sw + 1, ch);
  }
  // Subtle organic turf grain
  ctx.fillStyle = 'rgba(255,255,255,0.018)';
  for (let i = 0; i < 6000; i++) {
    ctx.fillRect(Math.random() * cw, Math.random() * ch, 3, 2);
  }

  // Crisp white FIFA markings
  ctx.strokeStyle = 'rgba(246, 250, 247, 0.94)';
  ctx.fillStyle = 'rgba(246, 250, 247, 0.94)';
  ctx.lineWidth = 4.2;

  const rectM = (x, y, w, h) => ctx.strokeRect(x * sx, y * sy, w * sx, h * sy);
  // Outer lines
  rectM(0.15, 0.15, PITCH_L - 0.3, PITCH_W - 0.3);
  // Halfway line
  ctx.beginPath(); ctx.moveTo(HALF_L * sx, 0); ctx.lineTo(HALF_L * sx, ch); ctx.stroke();
  // Center circle & spot
  ctx.beginPath(); ctx.arc(HALF_L * sx, HALF_W * sy, 9.15 * sx, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.arc(HALF_L * sx, HALF_W * sy, 0.4 * sx, 0, Math.PI * 2); ctx.fill();

  // Penalty boxes & 6-yard boxes
  const paY = HALF_W - 20.16, gaY = HALF_W - 9.16;
  rectM(0.15, paY, 16.5, 40.32);
  rectM(PITCH_L - 16.65, paY, 16.5, 40.32);
  rectM(0.15, gaY, 5.5, 18.32);
  rectM(PITCH_L - 5.65, gaY, 5.5, 18.32);

  // Penalty spots & arcs
  ctx.beginPath(); ctx.arc(11.0 * sx, HALF_W * sy, 0.35 * sx, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.arc((PITCH_L - 11.0) * sx, HALF_W * sy, 0.35 * sx, 0, Math.PI * 2); ctx.fill();
  const maxAng = Math.acos((16.5 - 11.0) / 9.15);
  ctx.beginPath(); ctx.arc(11.0 * sx, HALF_W * sy, 9.15 * sx, -maxAng, maxAng); ctx.stroke();
  ctx.beginPath(); ctx.arc((PITCH_L - 11.0) * sx, HALF_W * sy, 9.15 * sx, Math.PI - maxAng, Math.PI + maxAng); ctx.stroke();

  // Corner arcs
  const cr = 1.2 * sx;
  ctx.beginPath(); ctx.arc(0, 0, cr, 0, Math.PI / 2); ctx.stroke();
  ctx.beginPath(); ctx.arc(cw, 0, cr, Math.PI / 2, Math.PI); ctx.stroke();
  ctx.beginPath(); ctx.arc(cw, ch, cr, Math.PI, Math.PI * 1.5); ctx.stroke();
  ctx.beginPath(); ctx.arc(0, ch, cr, Math.PI * 1.5, Math.PI * 2); ctx.stroke();

  const tex = new THREE.CanvasTexture(cvs);
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function buildPitchAndStadium() {
  // Extended turf surround
  const apronMat = new THREE.MeshStandardMaterial({ color: 0x1e4c2a, roughness: 0.92 });
  const apron = new THREE.Mesh(new THREE.PlaneGeometry(PITCH_L + 12, PITCH_W + 10), apronMat);
  apron.rotation.x = -Math.PI / 2;
  apron.position.y = -0.02;
  apron.receiveShadow = true;
  pitchGroup.add(apron);

  // Stade de France blue athletic surround
  const trackMat = new THREE.MeshStandardMaterial({ color: 0x163159, roughness: 0.85 });
  const track = new THREE.Mesh(new THREE.PlaneGeometry(PITCH_L + 34, PITCH_W + 28), trackMat);
  track.rotation.x = -Math.PI / 2;
  track.position.y = -0.04;
  track.receiveShadow = true;
  pitchGroup.add(track);

  // Main playable 105x68m pitch mesh (raycastable for custom tripod placement!)
  const pitchMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(PITCH_L, PITCH_W),
    new THREE.MeshStandardMaterial({ map: createPitchTexture(), roughness: 0.88, metalness: 0.02 })
  );
  pitchMesh.rotation.x = -Math.PI / 2;
  pitchMesh.receiveShadow = true;
  pitchMesh.name = 'pitchSurface';
  pitchGroup.add(pitchMesh);

  // 3D Goals (Left at X=-52.5, Right at X=+52.5)
  const postMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, metalness: 0.35, roughness: 0.25 });
  const netMat = new THREE.MeshBasicMaterial({ color: 0xe2e8f0, wireframe: true, transparent: true, opacity: 0.32 });

  const makeGoal = (sideSign) => {
    const g = new THREE.Group();
    const gx = sideSign * HALF_L;
    const gw = 7.32, gh = 2.44, gd = 2.3;
    const postGeo = new THREE.CylinderGeometry(0.075, 0.075, gh, 12);
    const barGeo = new THREE.CylinderGeometry(0.075, 0.075, gw + 0.15, 12);

    const p1 = new THREE.Mesh(postGeo, postMat);
    p1.position.set(gx, gh / 2, -gw / 2);
    p1.castShadow = true;
    const p2 = new THREE.Mesh(postGeo, postMat);
    p2.position.set(gx, gh / 2, gw / 2);
    p2.castShadow = true;
    const bar = new THREE.Mesh(barGeo, postMat);
    bar.rotation.x = Math.PI / 2;
    bar.position.set(gx, gh, 0);
    bar.castShadow = true;

    // Woven net box
    const netGeo = new THREE.BoxGeometry(gd, gh, gw, 4, 5, 12);
    const net = new THREE.Mesh(netGeo, netMat);
    net.position.set(gx + sideSign * (gd / 2), gh / 2, 0);

    // Rear support stanchions
    const backBar = new THREE.Mesh(barGeo, postMat);
    backBar.rotation.x = Math.PI / 2;
    backBar.position.set(gx + sideSign * gd, 0.06, 0);

    g.add(p1, p2, bar, net, backBar);
    return g;
  };
  pitchGroup.add(makeGoal(-1), makeGoal(1));

  // Corner flags
  const flagPoleGeo = new THREE.CylinderGeometry(0.03, 0.03, 1.5, 8);
  const flagMat = new THREE.MeshStandardMaterial({ color: 0xfacc15, side: THREE.DoubleSide });
  for (const [cx, cz] of [[-HALF_L, -HALF_W], [HALF_L, -HALF_W], [HALF_L, HALF_W], [-HALF_L, HALF_W]]) {
    const pole = new THREE.Mesh(flagPoleGeo, postMat);
    pole.position.set(cx, 0.75, cz);
    const cloth = new THREE.Mesh(new THREE.PlaneGeometry(0.45, 0.3), flagMat);
    cloth.position.set(cx + 0.22, 1.35, cz);
    pitchGroup.add(pole, cloth);
  }

  // Advertising LED boards along far touchline & behind goals
  const ledMat = new THREE.MeshStandardMaterial({ color: 0x0f2557, emissive: 0x1d4ed8, emissiveIntensity: 0.45, roughness: 0.4 });
  const ledFar = new THREE.Mesh(new THREE.BoxGeometry(PITCH_L + 10, 0.95, 0.3), ledMat);
  ledFar.position.set(0, 0.48, -HALF_W - 4.2);
  const ledL = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.95, PITCH_W + 8), ledMat);
  ledL.position.set(-HALF_L - 5.2, 0.48, 0);
  const ledR = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.95, PITCH_W + 8), ledMat);
  ledR.position.set(HALF_L + 5.2, 0.48, 0);
  pitchGroup.add(ledFar, ledL, ledR);

  // Team Dugouts / Technical Areas on near touchline
  const dugoutMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.6, metalness: 0.2 });
  for (const dx of [-16, 16]) {
    const bench = new THREE.Mesh(new THREE.BoxGeometry(11, 2.0, 2.2), dugoutMat);
    bench.position.set(dx, 1.0, HALF_W + 5.5);
    pitchGroup.add(bench);
  }

  // Immersive Tiered Stadium Bowl (toggleable via Stadium checkbox)
  const buildStand = (w, depth, height, x, z, rotY, crowdHex) => {
    const group = new THREE.Group();
    const tiers = 5;
    for (let t = 0; t < tiers; t++) {
      const tw = w + t * 2.5;
      const th = height / tiers;
      const td = depth / tiers;
      const mat = new THREE.MeshStandardMaterial({
        color: t % 2 === 0 ? crowdHex : 0x1e293b,
        roughness: 0.92,
      });
      const step = new THREE.Mesh(new THREE.BoxGeometry(tw, th * (t + 1.2), td), mat);
      step.position.set(0, (th * (t + 1.2)) / 2, t * td);
      group.add(step);
    }
    // Roof overhang
    const roof = new THREE.Mesh(
      new THREE.BoxGeometry(w + 14, 0.9, depth * 0.95),
      new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.5, roughness: 0.4 })
    );
    roof.position.set(0, height + 7.5, depth * 0.42);
    group.add(roof);

    group.position.set(x, 0, z);
    group.rotation.y = rotY;
    return group;
  };

  // North (far), South (near), West (Real Madrid fans white/blue), East (Liverpool fans red)
  stadiumGroup.add(
    buildStand(PITCH_L + 16, 22, 16, 0, -HALF_W - 14, Math.PI, 0x334155),
    buildStand(PITCH_L + 16, 20, 14, 0, HALF_W + 14, 0, 0x1e293b),
    buildStand(PITCH_W + 14, 22, 16, -HALF_L - 16, 0, -Math.PI / 2, 0x64748b),
    buildStand(PITCH_W + 14, 22, 16, HALF_L + 16, 0, Math.PI / 2, 0x7f1d1d)
  );

  // 4 Floodlight Towers
  const towerMat = new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.6, roughness: 0.4 });
  const lampMat = new THREE.MeshBasicMaterial({ color: 0xfef9c3 });
  for (const [tx, tz] of [[-68, -48], [68, -48], [68, 48], [-68, 48]]) {
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.85, 42, 8), towerMat);
    mast.position.set(tx, 21, tz);
    const head = new THREE.Mesh(new THREE.BoxGeometry(6.5, 2.4, 1.2), lampMat);
    head.position.set(tx, 42, tz);
    head.lookAt(0, 0, 0);
    stadiumGroup.add(mast, head);
  }
}

buildPitchAndStadium();

// ============================================================
// 3D OVERLAYS: VORONOI PITCH CONTROL, OFFSIDE LINES, BALL ARC, PASS NETWORK, TRIPOD MARKER
// ============================================================
const voronoiCanvas = document.createElement('canvas');
voronoiCanvas.width = 105;
voronoiCanvas.height = 68;
const voronoiCtx = voronoiCanvas.getContext('2d');
const voronoiTex = new THREE.CanvasTexture(voronoiCanvas);
const voronoiPlane = new THREE.Mesh(
  new THREE.PlaneGeometry(PITCH_L, PITCH_W),
  new THREE.MeshBasicMaterial({ map: voronoiTex, transparent: true, opacity: 0.36, depthWrite: false })
);
voronoiPlane.rotation.x = -Math.PI / 2;
voronoiPlane.position.y = 0.04;
voronoiPlane.visible = false;
overlaysGroup.add(voronoiPlane);

// Dynamic Offside Lines (Left team & Right team defensive lines)
const makeOffsideLine = (hex) => {
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(0.28, PITCH_W),
    new THREE.MeshBasicMaterial({ color: hex, transparent: true, opacity: 0.78, side: THREE.DoubleSide })
  );
  mesh.rotation.x = -Math.PI / 2;
  mesh.position.y = 0.06;
  mesh.visible = false;
  overlaysGroup.add(mesh);
  return mesh;
};
const offsideLineLeft = makeOffsideLine(0x60a5fa);
const offsideLineRight = makeOffsideLine(0xf87171);

// 3D Ball Flight Trail
const BALL_TRAIL_LEN = 48;
const ballTrailPositions = new Float32Array(BALL_TRAIL_LEN * 3);
const ballTrailGeo = new THREE.BufferGeometry();
ballTrailGeo.setAttribute('position', new THREE.BufferAttribute(ballTrailPositions, 3));
const ballTrailLine = new THREE.Line(
  ballTrailGeo,
  new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.9 })
);
overlaysGroup.add(ballTrailLine);

// Pass Network 3D Arcs Group
const passNetGroup = new THREE.Group();
passNetGroup.visible = false;
overlaysGroup.add(passNetGroup);

// Custom Tripod Visual Marker
const tripodMarker = new THREE.Group();
const tripodHead = new THREE.Mesh(
  new THREE.ConeGeometry(0.45, 0.9, 8),
  new THREE.MeshBasicMaterial({ color: 0xfacc15 })
);
tripodHead.rotation.x = Math.PI;
tripodHead.position.y = 0.9;
const tripodRing = new THREE.Mesh(
  new THREE.RingGeometry(0.55, 0.85, 24),
  new THREE.MeshBasicMaterial({ color: 0xfacc15, side: THREE.DoubleSide })
);
tripodRing.rotation.x = -Math.PI / 2;
tripodRing.position.y = 0.05;
tripodMarker.add(tripodHead, tripodRing);
tripodMarker.visible = false;
overlaysGroup.add(tripodMarker);

// 3D Football + Shadow
const ballGroup = new THREE.Group();
const ballMesh = new THREE.Mesh(
  new THREE.IcosahedronGeometry(0.26, 2),
  new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.35, metalness: 0.05 })
);
ballMesh.castShadow = true;
// Black pentagon accents on ball
const ballWire = new THREE.Mesh(
  new THREE.IcosahedronGeometry(0.265, 1),
  new THREE.MeshBasicMaterial({ color: 0x111827, wireframe: true, transparent: true, opacity: 0.45 })
);
ballMesh.add(ballWire);
ballGroup.add(ballMesh);

const ballShadow = new THREE.Mesh(
  new THREE.CircleGeometry(0.36, 16),
  new THREE.MeshBasicMaterial({ color: 0x051408, transparent: true, opacity: 0.58, depthWrite: false })
);
ballShadow.rotation.x = -Math.PI / 2;
ballShadow.position.y = 0.03;

const ballGroundHalo = new THREE.Mesh(
  new THREE.RingGeometry(0.55, 0.82, 24),
  new THREE.MeshBasicMaterial({ color: 0xfacc15, side: THREE.DoubleSide, transparent: true, opacity: 0.72, depthWrite: false })
);
ballGroundHalo.rotation.x = -Math.PI / 2;
ballGroundHalo.position.y = 0.045;

// Vertical 3D altitude drop-line (visible when ball is airborne z > 0.55m)
const ballDropPos = new Float32Array(6);
const ballDropGeo = new THREE.BufferGeometry();
ballDropGeo.setAttribute('position', new THREE.BufferAttribute(ballDropPos, 3));
const ballDropLine = new THREE.Line(
  ballDropGeo,
  new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.75 })
);
ballDropLine.visible = false;

scene.add(ballGroup, ballShadow, ballGroundHalo, ballDropLine);

// ============================================================
// ARTICULATED 3D PLAYER MESH BUILDER
// ============================================================
let playerObjects = []; // [{ meta, root, leftLeg, rightLeg, leftArm, rightArm, ring, label, trailLine, trailPts, phase, yaw }]

function makeNameSprite(num, shortName, jerseyHex, teamKey) {
  const cvs = document.createElement('canvas');
  cvs.width = 256; cvs.height = 64;
  const ctx = cvs.getContext('2d');
  ctx.fillStyle = 'rgba(7, 13, 24, 0.78)';
  ctx.beginPath();
  ctx.roundRect(14, 10, 228, 44, 22);
  ctx.fill();
  ctx.strokeStyle = teamKey === 'team_right' ? 'rgba(239,68,68,0.75)' : (teamKey === 'referee' ? 'rgba(56,189,248,0.85)' : 'rgba(226,232,240,0.75)');
  ctx.lineWidth = 3;
  ctx.stroke();

  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 23px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  const txt = num > 0 ? `#${num} ${shortName}` : shortName;
  ctx.fillText(txt.slice(0, 18), 128, 33);

  const tex = new THREE.CanvasTexture(cvs);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sp = new THREE.Sprite(mat);
  sp.scale.set(4.2, 1.05, 1);
  sp.position.y = 2.55;
  sp.renderOrder = 10;
  return sp;
}

function createArticulatedPlayer(meta, entityIdx) {
  const root = new THREE.Group();
  root.userData = { entityIdx };

  const jerseyMat = new THREE.MeshStandardMaterial({ color: meta.jersey_hex, roughness: 0.65 });
  const shortsMat = new THREE.MeshStandardMaterial({ color: meta.shorts_hex, roughness: 0.75 });
  const skinMat = new THREE.MeshStandardMaterial({ color: 0xe0ac82, roughness: 0.75 });
  const hairMat = new THREE.MeshStandardMaterial({ color: 0x1e1b18, roughness: 0.9 });
  const bootMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.5 });

  // Torso
  const torso = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.56, 0.25), jerseyMat);
  torso.position.y = 1.18;
  torso.castShadow = true;
  torso.userData = { entityIdx };
  root.add(torso);

  // Pelvis / Shorts
  const pelvis = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.24, 0.24), shortsMat);
  pelvis.position.y = 0.80;
  pelvis.castShadow = true;
  pelvis.userData = { entityIdx };
  root.add(pelvis);

  // Head + Hair cap
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.145, 12, 12), skinMat);
  head.position.y = 1.63;
  head.castShadow = true;
  head.userData = { entityIdx };
  const hair = new THREE.Mesh(new THREE.SphereGeometry(0.15, 12, 8, 0, Math.PI * 2, 0, Math.PI * 0.55), hairMat);
  hair.position.y = 1.65;
  root.add(head, hair);

  // Articulated Arms (pivot at shoulder y=1.42)
  const makeArm = (side) => {
    const piv = new THREE.Group();
    piv.position.set(side * 0.30, 1.42, 0);
    const sleeve = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.055, 0.24, 8), jerseyMat);
    sleeve.position.y = -0.12;
    const fore = new THREE.Mesh(new THREE.CylinderGeometry(0.052, 0.045, 0.30, 8), skinMat);
    fore.position.y = -0.37;
    piv.add(sleeve, fore);
    return piv;
  };
  const leftArm = makeArm(-1);
  const rightArm = makeArm(1);
  root.add(leftArm, rightArm);

  // Articulated Legs (pivot at hip y=0.76)
  const makeLeg = (side) => {
    const piv = new THREE.Group();
    piv.position.set(side * 0.12, 0.76, 0);
    const thigh = new THREE.Mesh(new THREE.CylinderGeometry(0.085, 0.07, 0.32, 8), shortsMat);
    thigh.position.y = -0.16;
    const shin = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.055, 0.34, 8), jerseyMat);
    shin.position.y = -0.49;
    const boot = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.09, 0.23), bootMat);
    boot.position.set(0, -0.70, 0.04);
    piv.add(thigh, shin, boot);
    return piv;
  };
  const leftLeg = makeLeg(-1);
  const rightLeg = makeLeg(1);
  root.add(leftLeg, rightLeg);

  // Invisible hit cylinder for super easy 3D clicking!
  const hitCyl = new THREE.Mesh(
    new THREE.CylinderGeometry(0.85, 0.85, 2.2, 8),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  hitCyl.position.y = 1.1;
  hitCyl.userData = { entityIdx };
  root.add(hitCyl);

  // Ground shadow + selection/possession halo ring
  const shadow = new THREE.Mesh(
    new THREE.CircleGeometry(0.58, 16),
    new THREE.MeshBasicMaterial({ color: 0x051408, transparent: true, opacity: 0.45, depthWrite: false })
  );
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.025;
  root.add(shadow);

  const ring = new THREE.Mesh(
    new THREE.RingGeometry(0.68, 0.92, 24),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.9 })
  );
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.05;
  ring.visible = false;
  root.add(ring);

  const label = makeNameSprite(meta.num, meta.short, meta.jersey_hex, meta.team_key);
  root.add(label);

  // Player run trail ribbon (last 30 points)
  const TRAIL_N = 30;
  const trailPos = new Float32Array(TRAIL_N * 3);
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPos, 3));
  const trailCol = meta.team_key === 'team_right' ? 0xf87171 : (meta.team_key === 'referee' ? 0x38bdf8 : 0xe2e8f0);
  const trailLine = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: trailCol, transparent: true, opacity: 0.55 }));
  trailLine.visible = false;
  overlaysGroup.add(trailLine);

  entitiesGroup.add(root);
  return {
    meta, entityIdx, root, leftLeg, rightLeg, leftArm, rightArm, ring, label,
    trailLine, trailPos, trailHistory: [], phase: Math.random() * Math.PI * 2, yaw: 0,
  };
}

// ============================================================
// LOAD RECONSTRUCTION BUNDLE
// ============================================================
function clearEntities() {
  for (const p of playerObjects) {
    entitiesGroup.remove(p.root);
    overlaysGroup.remove(p.trailLine);
  }
  playerObjects = [];
  while (passNetGroup.children.length > 0) passNetGroup.remove(passNetGroup.children[0]);
}

function buildPassNetwork3D(bundle) {
  const pById = {};
  for (const p of bundle.analytics.players) pById[p.id] = p;
  const maxCnt = Math.max(1, ...bundle.analytics.pass_network.map(e => e.count));

  for (const edge of bundle.analytics.pass_network) {
    if (edge.count < 1) continue;
    const p1 = pById[edge.from], p2 = pById[edge.to];
    if (!p1 || !p2) continue;
    const v1 = to3D(p1.avg_x, p1.avg_y, 0.4);
    const v2 = to3D(p2.avg_x, p2.avg_y, 0.4);
    const mid = v1.clone().add(v2).multiplyScalar(0.5);
    mid.y = 1.4 + Math.min(4.5, v1.distanceTo(v2) * 0.1);
    const curve = new THREE.QuadraticBezierCurve3(v1, mid, v2);
    const pts = curve.getPoints(18);
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const col = edge.team === 'team_right' ? 0xf87171 : 0x93c5fd;
    const mat = new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.25 + 0.65 * (edge.count / maxCnt) });
    passNetGroup.add(new THREE.Line(geo, mat));
  }
}

function formatClock(sec) {
  const s = Math.max(0, Math.floor(sec));
  const mm = String(Math.floor(s / 60)).padStart(2, '0');
  const ss = String(s % 60).padStart(2, '0');
  return `${mm}:${ss}`;
}

function loadBundle(bundle) {
  clearEntities();
  state.bundle = bundle;
  const meta = bundle.meta;
  state.duration = Math.max(0.1, (meta.n_frames - 1) * meta.dt);
  state.currentTime = 0;
  state.selectedPlayerIdx = -1;
  povModeRow.style.display = 'none';

  // Header scoreboard
  sbLeftColor.style.background = meta.team_left.jersey_hex;
  sbRightColor.style.background = meta.team_right.jersey_hex;
  sbLeftName.textContent = meta.team_left.short;
  sbRightName.textContent = meta.team_right.short;
  rtabLeft.textContent = meta.team_left.short;
  rtabRight.textContent = meta.team_right.short;
  timeTotal.textContent = formatClock(state.duration);
  timeSlider.max = Math.max(100, Math.round(state.duration * 10));

  // Spawn 3D articulated players
  bundle.entities.forEach((ent, idx) => {
    playerObjects.push(createArticulatedPlayer(ent, idx));
  });

  // Build 3D passing network overlay
  buildPassNetwork3D(bundle);

  // Render event markers on timeline
  eventMarkers.innerHTML = '';
  for (const ev of bundle.analytics.events) {
    if (!['shot_saved', 'shot', 'box_entry', 'key_pass'].includes(ev.type)) continue;
    const dot = document.createElement('div');
    dot.className = 'ev-dot';
    const pct = (ev.time_sec / state.duration) * 100;
    dot.style.left = `${Math.max(0, Math.min(100, pct))}%`;
    dot.style.background = ev.type.includes('shot') ? '#facc15' : (ev.type === 'box_entry' ? '#38bdf8' : '#34d399');
    dot.title = `[${ev.clock}] ${ev.label}`;
    dot.addEventListener('click', () => {
      state.currentTime = Math.max(0, ev.time_sec - 1.5);
      syncPipVideo(true);
      showBanner(`[${ev.clock}] ${ev.label}`);
    });
    eventMarkers.appendChild(dot);
  }

  // Configure synced PiP video source
  if (meta.video_path) {
    pipVideo.src = `/api/video-stream?path=${encodeURIComponent(meta.video_path)}`;
    pipVideo.load();
  }

  renderRoster();
  renderStatsModal();
  setCameraMode('orbit');

  // Optional URL deep-link parameters (?t=328&cam=goal_left&player=11&voronoi=1&passnet=1)
  const qs = new URLSearchParams(window.location.search);
  if (qs.has('t')) state.currentTime = Math.max(0, Math.min(state.duration, parseFloat(qs.get('t')) || 0));
  if (qs.get('voronoi') === '1') { chkVoronoi.checked = true; }
  if (qs.get('passnet') === '1') { chkPassNet.checked = true; passNetGroup.visible = true; }
  if (qs.has('cam')) {
    const reqCam = qs.get('cam');
    if ((reqCam === 'player_first' || reqCam === 'player_third') && qs.has('player')) {
      const pIdx = parseInt(qs.get('player'), 10);
      if (!Number.isNaN(pIdx)) selectPlayerPOV(pIdx, reqCam);
    } else {
      setCameraMode(reqCam);
    }
  }
  updateSceneAtTime(state.currentTime, 0.5);
  // Snap camera immediately on initial deep-link render
  for (let s = 0; s < 12; s++) updateSceneAtTime(state.currentTime, 0.25);
}

let bannerTimer = null;
function showBanner(msg) {
  hudBanner.textContent = msg;
  hudBanner.style.display = 'block';
  clearTimeout(bannerTimer);
  bannerTimer = setTimeout(() => { hudBanner.style.display = 'none'; }, 3500);
}

// ============================================================
// ROSTER & STATS MODAL
// ============================================================
function renderRoster() {
  if (!state.bundle) return;
  const ents = state.bundle.entities
    .map((e, i) => ({ ...e, idx: i }))
    .filter(e => e.team_key === state.rosterTeam)
    .sort((a, b) => a.num - b.num);

  rosterList.innerHTML = '';
  for (const e of ents) {
    const item = document.createElement('div');
    item.className = 'roster-item' + (state.selectedPlayerIdx === e.idx ? ' selected' : '');
    const lum = parseInt(e.jersey_hex.slice(1, 3), 16) * 0.3 + parseInt(e.jersey_hex.slice(3, 5), 16) * 0.59 + parseInt(e.jersey_hex.slice(5, 7), 16) * 0.11;
    const tcol = lum > 145 ? '#0f172a' : '#f8fafc';
    item.innerHTML = `
      <div class="ri-left">
        <span class="ri-num" style="background:${e.jersey_hex};color:${tcol}">${e.num}</span>
        <span class="ri-name">${e.name}</span>
      </div>
      <span class="ri-role">${e.role}</span>
    `;
    item.addEventListener('click', () => selectPlayerPOV(e.idx, 'player_first'));
    rosterList.appendChild(item);
  }
}

function renderStatsModal() {
  if (!state.bundle) return;
  const an = state.bundle.analytics;
  const tl = an.teams.team_left, tr = an.teams.team_right;
  document.getElementById('statsModalTitle').textContent = `${state.bundle.meta.match_title} — Player & Team Stats`;

  const kpis = [
    ['Possession', `${tl.possession_pct}%`, `${tr.possession_pct}%`],
    ['Passes (Acc)', `${tl.passes_completed}/${tl.passes_attempted} (${tl.pass_accuracy_pct}%)`, `${tr.passes_completed}/${tr.passes_attempted} (${tr.pass_accuracy_pct}%)`],
    ['Tracked Dist', `${(tl.observed_distance_m / 1000).toFixed(2)} km`, `${(tr.observed_distance_m / 1000).toFixed(2)} km`],
    ['Recoveries / Sprints', `${tl.recoveries} / ${tl.sprints}`, `${tr.recoveries} / ${tr.sprints}`],
  ];
  document.getElementById('teamKpiRow').innerHTML = kpis.map(([t, l, r]) => `
    <div class="kpi-card">
      <div class="kpi-title">${t} (${tl.team_short} vs ${tr.team_short})</div>
      <div class="kpi-vals"><span class="kpi-l">${l}</span><span style="color:#64748b">•</span><span class="kpi-r">${r}</span></div>
    </div>
  `).join('');

  const rows = [...an.players].sort((a, b) => {
    const va = a[state.statsSortCol], vb = b[state.statsSortCol];
    if (typeof va === 'string') return state.statsSortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return state.statsSortAsc ? va - vb : vb - va;
  });

  const tbody = document.getElementById('statsTableBody');
  tbody.innerHTML = '';
  for (const p of rows) {
    const trEl = document.createElement('tr');
    const isRight = p.team_key === 'team_right';
    trEl.innerHTML = `
      <td style="font-weight:700;color:${isRight ? '#f87171' : '#e2e8f0'}">${p.team_short}</td>
      <td>${p.num}</td>
      <td style="font-weight:600">${p.name}</td>
      <td style="color:#94a3b8">${p.role}</td>
      <td>${p.observed_pct}%</td>
      <td><strong>${p.distance_observed_m}</strong></td>
      <td>${p.pace_m_per_min}</td>
      <td>${p.max_speed_kmh}</td>
      <td>${p.sprints}</td>
      <td>${p.touches}</td>
      <td>${p.passes_completed}/${p.passes_attempted}</td>
      <td>${p.pass_accuracy_pct}%</td>
      <td>${p.progressive_passes}</td>
      <td>${p.carries}</td>
      <td>${p.recoveries}</td>
      <td>${p.shots}</td>
      <td>${p.saves}</td>
    `;
    trEl.addEventListener('click', () => {
      const idx = state.bundle.entities.findIndex(e => e.id === p.id);
      if (idx >= 0) {
        statsModal.style.display = 'none';
        selectPlayerPOV(idx, 'player_first');
      }
    });
    tbody.appendChild(trEl);
  }
}

// ============================================================
// CAMERA & VISUAL POINT SYSTEM (ALL 13+ PERSPECTIVES!)
// ============================================================
function setCameraMode(mode) {
  state.cameraMode = mode;
  state.placingTripod = false;
  btnTripodMode.classList.remove('active');
  document.querySelectorAll('.cam-btn').forEach(b => b.classList.toggle('active', b.dataset.cam === mode));

  const isPlayerMode = mode === 'player_first' || mode === 'player_third' || mode === 'referee';
  controls.enabled = mode === 'orbit';
  tripodControls.style.display = mode === 'tripod' ? 'flex' : 'none';
  tripodMarker.visible = mode === 'tripod';

  if (mode === 'referee' && state.bundle) {
    const rIdx = state.bundle.entities.findIndex(e => e.team_key === 'referee');
    if (rIdx >= 0) {
      state.selectedPlayerIdx = rIdx;
      povModeRow.style.display = 'flex';
      povPlayerLabel.textContent = `🟦 ${state.bundle.entities[rIdx].name} (Referee POV)`;
    }
  } else if (!isPlayerMode) {
    povModeRow.style.display = 'none';
  }

  // Restore visibility of all players when leaving first-person POV
  for (const p of playerObjects) p.root.visible = true;

  const badgeNames = {
    orbit: 'FREE ORBIT', fly: 'FREE FLY', broadcast: 'BROADCAST', ball: 'BALL CAM',
    spider: 'SPIDERCAM', topdown: 'BIRD-EYE 2D', goal_left: 'GOAL LEFT', goal_right: 'GOAL RIGHT',
    corner_tl: 'CORNER FLAG', manager_l: 'BENCH L POV', manager_r: 'BENCH R POV',
    referee: 'REFEREE POV', player_first: 'PLAYER EYE POV', player_third: '3RD PERSON', tripod: 'CUSTOM TRIPOD',
  };
  activeCamBadge.textContent = badgeNames[mode] || mode.toUpperCase();

  if (mode === 'orbit') {
    camera.fov = 48; camera.updateProjectionMatrix();
    hintPill.textContent = 'Drag: Orbit • Right-Drag: Pan • Scroll: Zoom • Click Player: Eye POV • Shift+Click Pitch: Place Tripod';
  } else if (mode === 'fly') {
    camera.fov = 56; camera.updateProjectionMatrix();
    // Initialize fly yaw/pitch from current camera look direction
    const dir = new THREE.Vector3();
    camera.getWorldDirection(dir);
    state.flyYaw = Math.atan2(dir.x, dir.z);
    state.flyPitch = Math.asin(Math.max(-0.98, Math.min(0.98, dir.y)));
    hintPill.textContent = 'Free Fly: W/A/S/D Move • Q/E Down/Up • Drag Mouse to Look • Shift = Fast Boost';
  } else if (mode === 'player_first' || mode === 'referee') {
    camera.fov = 76; camera.updateProjectionMatrix();
    hintPill.textContent = 'First-Person Eye POV (1.72m) — Dynamically tracking ball & play • Click any other player to switch!';
  } else if (mode === 'tripod') {
    camera.fov = 52; camera.updateProjectionMatrix();
    hintPill.textContent = 'Custom Tripod Active — Adjust Height Slider or Shift+Click anywhere on the pitch to relocate!';
  } else {
    camera.fov = 50; camera.updateProjectionMatrix();
    hintPill.textContent = `Camera: ${badgeNames[mode]} • Switch cameras on left or click any player for Eye POV`;
  }
}

function selectPlayerPOV(entityIdx, mode = 'player_first') {
  if (!state.bundle || entityIdx < 0 || entityIdx >= state.bundle.entities.length) return;
  state.selectedPlayerIdx = entityIdx;
  const ent = state.bundle.entities[entityIdx];
  if (ent.team_key === 'team_left' || ent.team_key === 'team_right') {
    state.rosterTeam = ent.team_key;
    rtabLeft.classList.toggle('active', state.rosterTeam === 'team_left');
    rtabRight.classList.toggle('active', state.rosterTeam === 'team_right');
  }
  renderRoster();
  povModeRow.style.display = 'flex';
  povPlayerLabel.textContent = `${ent.team_short} #${ent.num} ${ent.name} (${ent.role})`;
  btnPovFirst.classList.toggle('active', mode === 'player_first');
  btnPovThird.classList.toggle('active', mode === 'player_third');
  setCameraMode(mode);
  showBanner(`Viewing from ${ent.name}'s ${mode === 'player_first' ? 'First-Person Eye POV' : '3rd-Person Chase Cam'}`);
}

// Raycaster for clicking players or Shift+Click custom tripod placement
const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
let mouseDownPos = { x: 0, y: 0 };

renderer.domElement.addEventListener('pointerdown', (e) => {
  mouseDownPos = { x: e.clientX, y: e.clientY };
  if (state.cameraMode === 'fly') {
    state.flyDragging = true;
    state.lastMouse = { x: e.clientX, y: e.clientY };
  }
});

window.addEventListener('pointermove', (e) => {
  if (state.cameraMode === 'fly' && state.flyDragging) {
    const dx = e.clientX - state.lastMouse.x;
    const dy = e.clientY - state.lastMouse.y;
    state.lastMouse = { x: e.clientX, y: e.clientY };
    state.flyYaw -= dx * 0.0045;
    state.flyPitch = Math.max(-1.45, Math.min(1.45, state.flyPitch - dy * 0.0045));
  }
});

window.addEventListener('pointerup', (e) => {
  state.flyDragging = false;
  const moveDist = Math.hypot(e.clientX - mouseDownPos.x, e.clientY - mouseDownPos.y);
  if (moveDist > 5) return; // Was a drag, not a click

  pointerNDC.x = (e.clientX / window.innerWidth) * 2 - 1;
  pointerNDC.y = -(e.clientY / window.innerHeight) * 2 + 1;
  raycaster.setFromCamera(pointerNDC, camera);

  // Place Custom Tripod on Shift+Click or active Tripod Placement Mode
  if (e.shiftKey || state.placingTripod) {
    const hits = raycaster.intersectObjects(pitchGroup.children, true);
    if (hits.length > 0) {
      const pt = hits[0].point;
      state.tripodPos.set(pt.x, parseFloat(tripodHeight.value), pt.z);
      tripodMarker.position.set(pt.x, 0, pt.z);
      setCameraMode('tripod');
      showBanner(`Custom Tripod placed at (${(pt.x + HALF_L).toFixed(1)}m, ${(pt.z + HALF_W).toFixed(1)}m, h=${state.tripodPos.y.toFixed(1)}m)`);
      return;
    }
  }

  // Click any 3D player -> Jump straight into their First-Person Eye POV!
  const pHits = raycaster.intersectObjects(entitiesGroup.children, true);
  if (pHits.length > 0) {
    let obj = pHits[0].object;
    while (obj && obj.userData.entityIdx === undefined) obj = obj.parent;
    if (obj && obj.userData.entityIdx !== undefined) {
      selectPlayerPOV(obj.userData.entityIdx, 'player_first');
    }
  }
});

// Keyboard shortcuts (Space = play/pause, WASD/QE for Free Fly, Escape = back to Orbit)
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  const k = e.key.toLowerCase();
  state.flyKeys.add(k);
  if (k === ' ') { e.preventDefault(); togglePlay(); }
  if (k === 'escape') setCameraMode('orbit');
});
window.addEventListener('keyup', (e) => state.flyKeys.delete(e.key.toLowerCase()));

// ============================================================
// FRAME INTERPOLATION & PER-FRAME SCENE UPDATE
// ============================================================
const ballTrailRing = [];

function updateSceneAtTime(tSec, realDt) {
  if (!state.bundle) return;
  const b = state.bundle;
  const meta = b.meta;
  const fr = b.frames;
  const dtSrc = meta.dt;
  const nFrames = meta.n_frames;

  const fFloat = Math.max(0, Math.min(nFrames - 1, tSec / dtSrc));
  const i0 = Math.floor(fFloat);
  const i1 = Math.min(nFrames - 1, i0 + 1);
  const u = fFloat - i0;
  const iPrev = Math.max(0, i0 - 1);

  // Interpolate 3D Ball
  const bx = fr.bx[i0] * (1 - u) + fr.bx[i1] * u;
  const by = fr.by[i0] * (1 - u) + fr.by[i1] * u;
  const bz = fr.bz[i0] * (1 - u) + fr.bz[i1] * u;
  const ballPos3D = to3D(bx, by, Math.max(0.26, bz));
  ballGroup.position.copy(ballPos3D);
  ballShadow.position.set(ballPos3D.x, 0.03, ballPos3D.z);
  ballGroundHalo.position.set(ballPos3D.x, 0.045, ballPos3D.z);
  const shadowScale = Math.max(0.45, 1.0 - bz * 0.045);
  ballShadow.scale.set(shadowScale, shadowScale, 1);
  // Subtle visibility scaling of the 3D ball when zoomed far out (stays realistic up close in Player Eye POV)
  const ballCamDist = camera.position.distanceTo(ballPos3D);
  const ballVisScale = Math.max(1.0, Math.min(2.1, ballCamDist / 48.0));
  ballGroup.scale.setScalar(ballVisScale);
  // Vertical 3D altitude drop-line whenever airborne
  if (bz > 0.55) {
    ballDropLine.visible = true;
    ballDropPos[0] = ballPos3D.x; ballDropPos[1] = 0.04; ballDropPos[2] = ballPos3D.z;
    ballDropPos[3] = ballPos3D.x; ballDropPos[4] = ballPos3D.y; ballDropPos[5] = ballPos3D.z;
    ballDropGeo.attributes.position.needsUpdate = true;
  } else {
    ballDropLine.visible = false;
  }

  // Spin ball realistically with ground speed
  const bvx = (fr.bx[i1] - fr.bx[iPrev]) / Math.max(dtSrc * Math.max(1, i1 - iPrev), 0.05);
  const bvy = (fr.by[i1] - fr.by[iPrev]) / Math.max(dtSrc * Math.max(1, i1 - iPrev), 0.05);
  ballMesh.rotation.z -= bvx * realDt * 1.4;
  ballMesh.rotation.x += bvy * realDt * 1.4;

  // Update 3D Ball Arc Ribbon
  if (ballTrailRing.length === 0 || ballPos3D.distanceTo(ballTrailRing[ballTrailRing.length - 1]) > 0.12) {
    ballTrailRing.push(ballPos3D.clone());
    if (ballTrailRing.length > BALL_TRAIL_LEN) ballTrailRing.shift();
  }
  const lastPt = ballTrailRing[ballTrailRing.length - 1] || ballPos3D;
  for (let k = 0; k < BALL_TRAIL_LEN; k++) {
    const pt = k < ballTrailRing.length ? ballTrailRing[k] : lastPt;
    ballTrailPositions[k * 3] = pt.x;
    ballTrailPositions[k * 3 + 1] = pt.y;
    ballTrailPositions[k * 3 + 2] = pt.z;
  }
  ballTrailGeo.attributes.position.needsUpdate = true;
  ballTrailLine.visible = chkBallTrail.checked;

  // Interpolate All 22 Players + Referee
  const ownIdx = fr.owner[i0];
  const leftXs = [], rightXs = [];
  const pCoords2D = [];

  for (let ei = 0; ei < playerObjects.length; ei++) {
    const po = playerObjects[ei];
    const px = fr.ex[ei][i0] * (1 - u) + fr.ex[ei][i1] * u;
    const py = fr.ey[ei][i0] * (1 - u) + fr.ey[ei][i1] * u;
    const p3 = to3D(px, py, 0);
    po.root.position.copy(p3);
    pCoords2D.push({ x: px, y: py, team: po.meta.team_key, hex: po.meta.jersey_hex, num: po.meta.num, idx: ei });

    if (po.meta.team_key === 'team_left') leftXs.push(px);
    if (po.meta.team_key === 'team_right') rightXs.push(px);

    // Instantaneous velocity for stride animation & facing yaw
    const vx = (fr.ex[ei][i1] - fr.ex[ei][iPrev]) / Math.max(dtSrc * Math.max(1, i1 - iPrev), 0.05);
    const vy = (fr.ey[ei][i1] - fr.ey[ei][iPrev]) / Math.max(dtSrc * Math.max(1, i1 - iPrev), 0.05);
    const spd = Math.hypot(vx, vy);

    // Face velocity direction when running, else turn smoothly toward the ball
    let targetYaw = po.yaw;
    if (spd > 1.0) {
      targetYaw = Math.atan2(vx, vy);
    } else {
      targetYaw = Math.atan2(bx - px, by - py);
    }
    let dyaw = targetYaw - po.yaw;
    while (dyaw > Math.PI) dyaw -= Math.PI * 2;
    while (dyaw < -Math.PI) dyaw += Math.PI * 2;
    po.yaw += dyaw * Math.min(1, realDt * 8.0);
    po.root.rotation.y = po.yaw;

    // Articulated limb stride cycle
    if (state.playing && spd > 0.35) {
      po.phase += realDt * (3.5 + Math.min(9.5, spd * 1.45)) * state.playSpeed;
    }
    const amp = Math.min(0.88, spd / 7.5);
    const sw = Math.sin(po.phase) * amp;
    po.leftLeg.rotation.x = sw;
    po.rightLeg.rotation.x = -sw;
    po.leftArm.rotation.x = -sw * 0.78;
    po.rightArm.rotation.x = sw * 0.78;

    // Ring & Label visibility
    const isSel = ei === state.selectedPlayerIdx;
    const isOwn = ei === ownIdx;
    po.ring.visible = isSel || isOwn;
    if (po.ring.visible) {
      po.ring.material.color.setHex(isSel ? 0xfacc15 : 0x38bdf8);
    }
    const hideSelf = (state.cameraMode === 'player_first' || state.cameraMode === 'referee') && isSel;
    po.root.visible = !hideSelf;
    po.label.visible = chkLabels.checked && !hideSelf;
    if (po.label.visible) {
      const camDist = camera.position.distanceTo(p3);
      const lScale = Math.max(1.35, Math.min(4.4, camDist * 0.072));
      po.label.scale.set(lScale, lScale * 0.25, 1);
      po.label.position.y = 2.05 + lScale * 0.14;
    }

    // Player movement trails
    po.trailLine.visible = chkPlayerTrails.checked && po.meta.team_key !== 'referee';
    if (po.trailLine.visible) {
      const th = po.trailHistory;
      if (th.length === 0 || p3.distanceTo(th[th.length - 1]) > 0.25) {
        th.push(new THREE.Vector3(p3.x, 0.14, p3.z));
        if (th.length > 30) th.shift();
      }
      const lp = th[th.length - 1] || p3;
      for (let k = 0; k < 30; k++) {
        const q = k < th.length ? th[k] : lp;
        po.trailPos[k * 3] = q.x; po.trailPos[k * 3 + 1] = q.y; po.trailPos[k * 3 + 2] = q.z;
      }
      po.trailLine.geometry.attributes.position.needsUpdate = true;
    }
  }

  // Offside Lines (2nd deepest defender of each team!)
  if (chkOffside.checked && leftXs.length >= 2 && rightXs.length >= 2) {
    leftXs.sort((a, b) => a - b);
    rightXs.sort((a, b) => b - a);
    offsideLineLeft.visible = true;
    offsideLineRight.visible = true;
    offsideLineLeft.position.x = leftXs[1] - HALF_L;
    offsideLineRight.position.x = rightXs[1] - HALF_L;
  } else {
    offsideLineLeft.visible = false;
    offsideLineRight.visible = false;
  }

  // Live Voronoi 3D Pitch Control Projection
  voronoiPlane.visible = chkVoronoi.checked;
  if (chkVoronoi.checked) {
    updateVoronoiTexture(pCoords2D);
  }

  // Update Camera for Active Visual Point!
  updateCamera(ballPos3D, fr.cam_lx[i0], fr.cam_ly[i0], realDt);

  // Update HUD Clock & Scrubber
  const matchSec = Math.max(0, (meta.video_start_sec + tSec) - meta.kickoff_video_sec);
  sbClock.textContent = formatClock(matchSec);
  const is2nd = meta.halftime_frame !== null && i0 >= meta.halftime_frame;
  sbHalf.textContent = is2nd ? '2ND HALF' : '1ST HALF';
  timeCurrent.textContent = formatClock(tSec);
  timeSlider.value = Math.round(tSec * 10);
  if (ownIdx >= 0 && b.entities[ownIdx]) {
    const oe = b.entities[ownIdx];
    liveOwner.textContent = `⚽ ${oe.team_short} #${oe.num} ${oe.name}`;
  } else {
    liveOwner.textContent = bz > 1.2 ? `⚽ Aerial Ball (z=${bz.toFixed(1)}m)` : '⚽ Ball in play';
  }
  minimapMeta.textContent = `Ball (${bx.toFixed(0)}m, ${by.toFixed(0)}m) z=${bz.toFixed(1)}m`;

  // Render 2D Tactical Radar Minimap
  renderMinimap(pCoords2D, bx, by, bz, ownIdx);
}

let voronoiThrottle = 0;
function updateVoronoiTexture(pCoords) {
  voronoiThrottle++;
  if (voronoiThrottle > 1 && voronoiThrottle % 3 !== 0) return;
  const img = voronoiCtx.createImageData(105, 68);
  const data = img.data;
  const leftP = pCoords.filter(p => p.team === 'team_left');
  const rightP = pCoords.filter(p => p.team === 'team_right');
  for (let y = 0; y < 68; y++) {
    for (let x = 0; x < 105; x++) {
      let dl = 1e9, dr = 1e9;
      for (let i = 0; i < leftP.length; i++) {
        const d = (x - leftP[i].x) ** 2 + (y - leftP[i].y) ** 2;
        if (d < dl) dl = d;
      }
      for (let i = 0; i < rightP.length; i++) {
        const d = (x - rightP[i].x) ** 2 + (y - rightP[i].y) ** 2;
        if (d < dr) dr = d;
      }
      const idx = (y * 105 + x) * 4;
      if (dl < dr) {
        data[idx] = 147; data[idx + 1] = 197; data[idx + 2] = 253; data[idx + 3] = 165;
      } else {
        data[idx] = 239; data[idx + 1] = 68; data[idx + 2] = 68; data[idx + 3] = 175;
      }
    }
  }
  voronoiCtx.putImageData(img, 0, 0);
  voronoiTex.needsUpdate = true;
}

function updateCamera(ballPos3D, camLx, camLy, realDt) {
  const mode = state.cameraMode;
  const alpha = Math.min(1, realDt * 6.5);

  if (mode === 'orbit') {
    controls.update();
    return;
  }

  if (mode === 'fly') {
    const moveSpd = (state.flyKeys.has('shift') ? 48 : 22) * realDt;
    const fwd = new THREE.Vector3(
      Math.sin(state.flyYaw) * Math.cos(state.flyPitch),
      Math.sin(state.flyPitch),
      Math.cos(state.flyYaw) * Math.cos(state.flyPitch)
    ).normalize();
    const right = new THREE.Vector3().crossVectors(fwd, new THREE.Vector3(0, 1, 0)).normalize();
    if (state.flyKeys.has('w')) camera.position.addScaledVector(fwd, moveSpd);
    if (state.flyKeys.has('s')) camera.position.addScaledVector(fwd, -moveSpd);
    if (state.flyKeys.has('d')) camera.position.addScaledVector(right, moveSpd);
    if (state.flyKeys.has('a')) camera.position.addScaledVector(right, -moveSpd);
    if (state.flyKeys.has('e')) camera.position.y += moveSpd;
    if (state.flyKeys.has('q')) camera.position.y = Math.max(0.6, camera.position.y - moveSpd);
    camera.lookAt(camera.position.clone().add(fwd));
    return;
  }

  let desPos = new THREE.Vector3();
  let desLook = ballPos3D.clone();

  if (mode === 'broadcast') {
    const cam3 = state.bundle.meta.camera_pos_3d || [52.5, 110, 32];
    desPos.set(
      Math.max(-18, Math.min(18, (camLx - HALF_L) * 0.35)),
      Math.max(24, Math.min(44, cam3[2] || 32)),
      HALF_W + 34
    );
    desLook.set(camLx - HALF_L, 0.8, camLy - HALF_W);
  } else if (mode === 'ball') {
    desPos.set(ballPos3D.x * 0.88, Math.max(8.5, ballPos3D.y + 7.5), ballPos3D.z + 18.5);
    desLook.copy(ballPos3D);
  } else if (mode === 'spider') {
    desPos.set(ballPos3D.x * 0.65 - 12, 23, ballPos3D.z * 0.55 - 16);
    desLook.set(ballPos3D.x, 1.0, ballPos3D.z);
  } else if (mode === 'topdown') {
    desPos.set(0, 108, 0.01);
    desLook.set(0, 0, 0);
  } else if (mode === 'goal_left') {
    desPos.set(-HALF_L - 7.5, 3.6, 0);
    desLook.set(Math.max(-HALF_L + 10, ballPos3D.x), 1.4, ballPos3D.z * 0.75);
  } else if (mode === 'goal_right') {
    desPos.set(HALF_L + 7.5, 3.6, 0);
    desLook.set(Math.min(HALF_L - 10, ballPos3D.x), 1.4, ballPos3D.z * 0.75);
  } else if (mode === 'corner_tl') {
    desPos.set(-HALF_L - 2.5, 2.2, -HALF_W - 2.5);
    desLook.copy(ballPos3D).setY(Math.max(1.2, ballPos3D.y));
  } else if (mode === 'manager_l') {
    desPos.set(-16, 1.82, HALF_W + 3.2);
    desLook.copy(ballPos3D).setY(Math.max(1.2, ballPos3D.y));
  } else if (mode === 'manager_r') {
    desPos.set(16, 1.82, HALF_W + 3.2);
    desLook.copy(ballPos3D).setY(Math.max(1.2, ballPos3D.y));
  } else if (mode === 'tripod') {
    desPos.set(state.tripodPos.x, parseFloat(tripodHeight.value), state.tripodPos.z);
    if (tripodTrackBall.checked) {
      desLook.copy(ballPos3D).setY(Math.max(1.0, ballPos3D.y));
    } else {
      desLook.set(0, 1.2, 0);
    }
  } else if ((mode === 'player_first' || mode === 'referee') && state.selectedPlayerIdx >= 0) {
    const po = playerObjects[state.selectedPlayerIdx];
    const pPos = po.root.position;
    // Exact player eye height = 1.72m!
    camera.position.set(pPos.x, 1.72, pPos.z);
    const toBall = ballPos3D.clone().sub(camera.position);
    if (toBall.length() < 0.8) {
      // Ball right at player's feet -> look forward along player's facing direction!
      desLook.set(pPos.x + Math.sin(po.yaw) * 18, 1.35, pPos.z + Math.cos(po.yaw) * 18);
    } else {
      desLook.copy(ballPos3D).setY(Math.max(0.85, ballPos3D.y));
    }
    state.camSmoothLook.lerp(desLook, Math.min(1, realDt * 7.5));
    camera.lookAt(state.camSmoothLook);
    return;
  } else if (mode === 'player_third' && state.selectedPlayerIdx >= 0) {
    const po = playerObjects[state.selectedPlayerIdx];
    const pPos = po.root.position;
    const dirToBall = ballPos3D.clone().sub(pPos).setY(0);
    if (dirToBall.length() < 0.5) dirToBall.set(Math.sin(po.yaw), 0, Math.cos(po.yaw));
    dirToBall.normalize();
    desPos.copy(pPos).addScaledVector(dirToBall, -6.5).setY(3.4);
    desLook.copy(pPos).addScaledVector(dirToBall, 10.0).setY(1.3);
  }

  state.camSmoothPos.lerp(desPos, alpha);
  state.camSmoothLook.lerp(desLook, alpha);
  camera.position.copy(state.camSmoothPos);
  camera.lookAt(state.camSmoothLook);
}

// ============================================================
// INTERACTIVE 2D TACTICAL RADAR MINIMAP
// ============================================================
let lastMinimapPlayers = [];
function renderMinimap(pCoords, bx, by, bz, ownIdx) {
  lastMinimapPlayers = pCoords;
  const ctx = minimapCtx;
  const cw = minimapCanvas.width, ch = minimapCanvas.height;
  const pad = 8;
  const pw = cw - 2 * pad, ph = ch - 2 * pad;
  const mx = (x) => pad + (x / PITCH_L) * pw;
  const my = (y) => pad + (y / PITCH_W) * ph;

  ctx.fillStyle = '#143a22';
  ctx.fillRect(0, 0, cw, ch);
  // Stripes
  for (let i = 0; i < 12; i++) {
    ctx.fillStyle = i % 2 === 0 ? '#1c4d2d' : '#163f24';
    ctx.fillRect(pad + (i / 12) * pw, pad, pw / 12 + 1, ph);
  }
  ctx.strokeStyle = 'rgba(235,245,238,0.65)';
  ctx.lineWidth = 1.1;
  ctx.strokeRect(pad, pad, pw, ph);
  ctx.beginPath(); ctx.moveTo(mx(HALF_L), pad); ctx.lineTo(mx(HALF_L), pad + ph); ctx.stroke();
  ctx.beginPath(); ctx.arc(mx(HALF_L), my(HALF_W), (9.15 / PITCH_L) * pw, 0, Math.PI * 2); ctx.stroke();
  ctx.strokeRect(pad, my(HALF_W - 20.16), (16.5 / PITCH_L) * pw, (40.32 / PITCH_W) * ph);
  ctx.strokeRect(mx(PITCH_L - 16.5), my(HALF_W - 20.16), (16.5 / PITCH_L) * pw, (40.32 / PITCH_W) * ph);

  // Camera position + viewing cone on 2D minimap!
  const camX = mx(Math.max(-6, Math.min(PITCH_L + 6, camera.position.x + HALF_L)));
  const camY = my(Math.max(-6, Math.min(PITCH_W + 6, camera.position.z + HALF_W)));
  const dir = new THREE.Vector3();
  camera.getWorldDirection(dir);
  const ang = Math.atan2(dir.z, dir.x);
  ctx.fillStyle = 'rgba(250, 204, 21, 0.22)';
  ctx.beginPath();
  ctx.moveTo(camX, camY);
  ctx.arc(camX, camY, 34, ang - 0.45, ang + 0.45);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = '#facc15';
  ctx.beginPath(); ctx.arc(camX, camY, 3.2, 0, Math.PI * 2); ctx.fill();

  // Players
  for (const p of pCoords) {
    const px = mx(p.x), py = my(p.y);
    const isSel = p.idx === state.selectedPlayerIdx;
    if (isSel || p.idx === ownIdx) {
      ctx.strokeStyle = isSel ? '#facc15' : '#38bdf8';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(px, py, 6.5, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.fillStyle = p.hex;
    ctx.beginPath(); ctx.arc(px, py, p.team === 'referee' ? 3.5 : 4.6, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#090d16'; ctx.lineWidth = 1; ctx.stroke();
  }

  // Ball
  ctx.fillStyle = '#ffffff';
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.arc(mx(bx), my(by), 3.6 + Math.min(2.5, bz * 0.2), 0, Math.PI * 2);
  ctx.fill(); ctx.stroke();
}

// Click on 2D minimap to jump into nearest player's Eye POV!
minimapCanvas.addEventListener('click', (e) => {
  const rect = minimapCanvas.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (minimapCanvas.width / rect.width);
  const cy = (e.clientY - rect.top) * (minimapCanvas.height / rect.height);
  const pad = 8, pw = minimapCanvas.width - 16, ph = minimapCanvas.height - 16;
  const xm = ((cx - pad) / pw) * PITCH_L;
  const ym = ((cy - pad) / ph) * PITCH_W;
  let bestIdx = -1, bestD = 7.5;
  for (const p of lastMinimapPlayers) {
    const d = Math.hypot(p.x - xm, p.y - ym);
    if (d < bestD) { bestD = d; bestIdx = p.idx; }
  }
  if (bestIdx >= 0) selectPlayerPOV(bestIdx, 'player_first');
});

// ============================================================
// PLAYBACK & SYNCED SOURCE VIDEO PIP
// ============================================================
function togglePlay() {
  state.playing = !state.playing;
  btnPlay.textContent = state.playing ? '❚❚' : '▶';
  syncPipVideo(false);
}

function syncPipVideo(forceSeek) {
  if (!chkPipVideo.checked || !pipVideo.src) return;
  pipVideo.playbackRate = state.playSpeed;
  if (forceSeek || Math.abs(pipVideo.currentTime - state.currentTime) > 0.45) {
    try { pipVideo.currentTime = state.currentTime; } catch {}
  }
  if (state.playing && pipVideo.paused) pipVideo.play().catch(() => {});
  if (!state.playing && !pipVideo.paused) pipVideo.pause();
}

// ============================================================
// UI EVENT WIRING
// ============================================================
camGrid.addEventListener('click', (e) => {
  const btn = e.target.closest('.cam-btn');
  if (!btn) return;
  setCameraMode(btn.dataset.cam);
});

btnTripodMode.addEventListener('click', () => {
  state.placingTripod = !state.placingTripod;
  btnTripodMode.classList.toggle('active', state.placingTripod);
  if (state.placingTripod) {
    showBanner('Click anywhere on the 3D pitch to place your custom camera tripod!');
  }
});
tripodHeight.addEventListener('input', () => {
  tripodHVal.textContent = `${parseFloat(tripodHeight.value).toFixed(1)}m`;
});

btnPovFirst.addEventListener('click', () => selectPlayerPOV(state.selectedPlayerIdx, 'player_first'));
btnPovThird.addEventListener('click', () => selectPlayerPOV(state.selectedPlayerIdx, 'player_third'));
btnPovExit.addEventListener('click', () => { state.selectedPlayerIdx = -1; renderRoster(); setCameraMode('orbit'); });

rtabLeft.addEventListener('click', () => { state.rosterTeam = 'team_left'; rtabLeft.classList.add('active'); rtabRight.classList.remove('active'); renderRoster(); });
rtabRight.addEventListener('click', () => { state.rosterTeam = 'team_right'; rtabRight.classList.add('active'); rtabLeft.classList.remove('active'); renderRoster(); });

chkStadium.addEventListener('change', () => { stadiumGroup.visible = chkStadium.checked; });
chkPassNet.addEventListener('change', () => { passNetGroup.visible = chkPassNet.checked; });
chkPipVideo.addEventListener('change', () => {
  pipBox.style.display = chkPipVideo.checked ? 'block' : 'none';
  if (chkPipVideo.checked) syncPipVideo(true); else pipVideo.pause();
});
btnClosePip.addEventListener('click', () => { chkPipVideo.checked = false; pipBox.style.display = 'none'; pipVideo.pause(); });

btnPlay.addEventListener('click', togglePlay);
btnStepBack.addEventListener('click', () => { state.currentTime = Math.max(0, state.currentTime - 5); ballTrailRing.length = 0; syncPipVideo(true); });
btnStepFwd.addEventListener('click', () => { state.currentTime = Math.min(state.duration, state.currentTime + 5); ballTrailRing.length = 0; syncPipVideo(true); });
speedSelect.addEventListener('change', () => { state.playSpeed = parseFloat(speedSelect.value); syncPipVideo(false); });
timeSlider.addEventListener('input', () => {
  state.currentTime = parseFloat(timeSlider.value) / 10.0;
  ballTrailRing.length = 0;
  syncPipVideo(true);
});

// Stats Modal
document.getElementById('btnStats').addEventListener('click', () => {
  renderStatsModal();
  if (state.currentBundleName) {
    btnDownloadCsvModal.href = `/api/reconstructions/${encodeURIComponent(state.currentBundleName)}/stats.csv`;
  }
  statsModal.style.display = 'flex';
});
document.getElementById('btnCloseStats').addEventListener('click', () => { statsModal.style.display = 'none'; });
document.querySelectorAll('#statsTable th[data-sort]').forEach(th => {
  th.addEventListener('click', () => {
    const col = th.dataset.sort;
    if (state.statsSortCol === col) state.statsSortAsc = !state.statsSortAsc;
    else { state.statsSortCol = col; state.statsSortAsc = false; }
    renderStatsModal();
  });
});

// ============================================================
// VIEW SWITCHER (HOMEPAGE HUB <-> 3D MATCH STUDIO)
// ============================================================
function showHomeView(scrollToId = null) {
  state.activeView = 'home';
  document.body.classList.remove('mode-studio');
  document.body.classList.add('mode-home');
  studioView.style.display = 'none';
  const tv = document.getElementById('tacticalView');
  if (tv) tv.style.display = 'none';
  const b2v = document.getElementById('board2dView');
  if (b2v) b2v.style.display = 'none';
  homeView.style.display = 'block';
  if (!pipVideo.paused) pipVideo.pause();
  loadHomeData();
  if (scrollToId) {
    const el = document.getElementById(scrollToId);
    if (el) setTimeout(() => el.scrollIntoView({ behavior: 'smooth' }), 60);
  }
}

async function showStudioView(bundleName = null) {
  state.activeView = 'studio';
  document.body.classList.remove('mode-home');
  document.body.classList.add('mode-studio');
  homeView.style.display = 'none';
  const tv = document.getElementById('tacticalView');
  if (tv) tv.style.display = 'none';
  const b2v = document.getElementById('board2dView');
  if (b2v) b2v.style.display = 'none';
  studioView.style.display = 'block';
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);

  const target = bundleName || state.currentBundleName || state.latestBundleName || bundleSelect.value;
  if (target && target !== state.currentBundleName) {
    bundleSelect.value = target;
    await fetchAndLoadBundle(target);
  } else if (!state.bundle && bundleSelect.value) {
    await fetchAndLoadBundle(bundleSelect.value);
  }
}

document.getElementById('btnBackHome').addEventListener('click', () => showHomeView());
document.getElementById('btnQuickUpload').addEventListener('click', () => showHomeView('uploadSection'));
document.getElementById('btnGoStudioNav').addEventListener('click', () => showStudioView());
document.getElementById('btnHeroOpenLatest').addEventListener('click', () => showStudioView());
document.getElementById('btnRefreshLibrary').addEventListener('click', () => loadHomeData());

// ============================================================
// HOMEPAGE: UPLOAD DROPZONE, LOCAL PICKER & 7-STAGE PROGRESS
// ============================================================
function setSourceTab(tab) {
  state.sourceTab = tab;
  tabUpload.classList.toggle('active', tab === 'upload');
  tabLocal.classList.toggle('active', tab === 'local');
  panelUpload.style.display = tab === 'upload' ? 'block' : 'none';
  panelLocal.style.display = tab === 'local' ? 'block' : 'none';
}
tabUpload.addEventListener('click', () => setSourceTab('upload'));
tabLocal.addEventListener('click', () => setSourceTab('local'));

function selectUploadedFile(file) {
  if (!file) return;
  state.selectedFile = file;
  const mb = (file.size / 1_000_000).toFixed(1);
  sfName.textContent = file.name;
  sfMeta.textContent = `${mb} MB • Ready for 100% local zero-API reconstruction`;
  selectedFileCard.style.display = 'flex';
  if (!homeMatchTitle.value.trim()) {
    homeMatchTitle.value = file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ');
  }
}

dropZone.addEventListener('click', () => homeUploadInput.click());
homeUploadInput.addEventListener('change', () => {
  if (homeUploadInput.files && homeUploadInput.files[0]) selectUploadedFile(homeUploadInput.files[0]);
});
dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer.files && e.dataTransfer.files[0]) selectUploadedFile(e.dataTransfer.files[0]);
});
btnClearFile.addEventListener('click', () => {
  state.selectedFile = null;
  homeUploadInput.value = '';
  selectedFileCard.style.display = 'none';
});

homePreset.addEventListener('change', () => {
  customTeamsRow.style.display = homePreset.value === 'auto' ? 'flex' : 'none';
});
customTeamsRow.style.display = homePreset.value === 'auto' ? 'flex' : 'none';

const STAGE_ORDER = ['upload', 'calibration', 'homography', 'background', 'detection', 'clustering', 'tracking', 'ball_tracking', 'analytics', 'export', 'done'];
function updateStageStepper(stage) {
  const mapStage = stage === 'tracking' ? 'clustering' : (stage === 'export' ? 'analytics' : stage);
  const idxCur = STAGE_ORDER.indexOf(mapStage);
  stageStepper.querySelectorAll('.step-pill').forEach(pill => {
    const st = pill.dataset.stage;
    const idxP = STAGE_ORDER.indexOf(st);
    pill.classList.remove('active', 'done');
    if (stage === 'done') {
      pill.classList.add('done');
    } else if (idxP >= 0 && idxCur >= 0) {
      if (idxP < idxCur) pill.classList.add('done');
      else if (idxP === idxCur) pill.classList.add('active');
    }
  });
}

let elapsedTimer = null;
let jobStartWall = 0;
function startElapsedClock() {
  clearInterval(elapsedTimer);
  jobStartWall = Date.now();
  elapsedTimer = setInterval(() => {
    const sec = Math.floor((Date.now() - jobStartWall) / 1000);
    hpElapsed.textContent = `${formatClock(sec)} elapsed`;
  }, 500);
}

function uploadWithProgress(formData) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/upload-and-reconstruct');
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) {
        const upPct = Math.round((ev.loaded / ev.total) * 100);
        hpPct.textContent = `${upPct}%`;
        hpFill.style.width = `${upPct}%`;
        hpMsg.textContent = `Uploading video locally to Match3D workspace (${(ev.loaded / 1e6).toFixed(1)} / ${(ev.total / 1e6).toFixed(1)} MB)...`;
        updateStageStepper('upload');
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try { resolve(JSON.parse(xhr.responseText)); } catch (e) { reject(e); }
      } else {
        reject(new Error(`Upload failed (${xhr.status}): ${xhr.responseText}`));
      }
    };
    xhr.onerror = () => reject(new Error('Network error while uploading video locally'));
    xhr.send(formData);
  });
}

let newlyFinishedBundle = null;
btnLaunchNewBundle.addEventListener('click', () => {
  if (newlyFinishedBundle) showStudioView(newlyFinishedBundle);
});

btnHomeStartRecon.addEventListener('click', async () => {
  if (state.sourceTab === 'upload' && !state.selectedFile) {
    alert('Please drag & drop or select a match video file first (or switch to "Pick Local File on Disk").');
    return;
  }
  const localPath = homeCustomPath.value.trim() || homeLocalSelect.value;
  if (state.sourceTab === 'local' && !localPath) {
    alert('Please select a local video or enter a valid local file path.');
    return;
  }

  btnHomeStartRecon.disabled = true;
  homeProgressCard.style.display = 'flex';
  hpDoneRow.style.display = 'none';
  newlyFinishedBundle = null;
  hpTitle.textContent = `Reconstructing: ${homeMatchTitle.value.trim() || (state.selectedFile ? state.selectedFile.name : localPath.split('/').pop())}`;
  hpPct.textContent = '0%';
  hpFill.style.width = '0%';
  hpMsg.textContent = 'Starting local zero-API reconstruction...';
  startElapsedClock();

  try {
    let job;
    if (state.sourceTab === 'upload') {
      const fd = new FormData();
      fd.append('file', state.selectedFile);
      fd.append('target_fps', homeFps.value);
      fd.append('preset', homePreset.value);
      fd.append('match_title', homeMatchTitle.value.trim());
      fd.append('team_left_name', homeTeamLeft.value.trim());
      fd.append('team_right_name', homeTeamRight.value.trim());
      job = await uploadWithProgress(fd);
    } else {
      updateStageStepper('calibration');
      const r = await fetch('/api/reconstruct', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          video_path: localPath,
          target_fps: parseFloat(homeFps.value),
          preset: homePreset.value,
          match_title: homeMatchTitle.value.trim() || null,
          team_left_name: homeTeamLeft.value.trim() || null,
          team_right_name: homeTeamRight.value.trim() || null,
        }),
      });
      if (!r.ok) throw new Error(await r.text());
      job = await r.json();
    }
    state.activeJobId = job.job_id;
    pollHomeJob(job.job_id);
  } catch (err) {
    clearInterval(elapsedTimer);
    hpMsg.textContent = `Error: ${err.message || err}`;
    btnHomeStartRecon.disabled = false;
  }
});

function pollHomeJob(jobId) {
  const tick = async () => {
    try {
      const r = await fetch(`/api/jobs/${jobId}`);
      const j = await r.json();
      hpPct.textContent = `${j.pct || 0}%`;
      hpFill.style.width = `${j.pct || 0}%`;
      hpMsg.textContent = j.message || '';
      updateStageStepper(j.stage || 'calibration');

      if (j.status === 'done') {
        clearInterval(elapsedTimer);
        btnHomeStartRecon.disabled = false;
        newlyFinishedBundle = j.bundle_name;
        hpDoneRow.style.display = 'flex';
        await loadHomeData();
      } else if (j.status === 'error') {
        clearInterval(elapsedTimer);
        btnHomeStartRecon.disabled = false;
      } else {
        setTimeout(tick, 900);
      }
    } catch {
      setTimeout(tick, 1500);
    }
  };
  tick();
}

// ============================================================
// LOAD LIBRARY CARDS, LOCAL VIDEOS & BUNDLE DROPDOWN
// ============================================================
async function loadHomeData() {
  try {
    const [bRes, vRes, jRes] = await Promise.all([
      fetch('/api/reconstructions'),
      fetch('/api/videos'),
      fetch('/api/jobs'),
    ]);
    const bundles = await bRes.json();
    const videos = await vRes.json();
    const jobs = await jRes.json();

    // Populate studio dropdown
    bundleSelect.innerHTML = '';
    if (bundles.length > 0) {
      state.latestBundleName = bundles[0].name;
      for (const item of bundles) {
        const opt = document.createElement('option');
        opt.value = item.name;
        opt.textContent = `${item.name.replace('.json', '')} (${formatClock(item.duration_sec)})`;
        bundleSelect.appendChild(opt);
      }
      if (state.currentBundleName) bundleSelect.value = state.currentBundleName;
    } else {
      bundleSelect.innerHTML = '<option value="">No reconstructions yet</option>';
    }

    // Populate local disk video picker
    homeLocalSelect.innerHTML = videos.map(v =>
      `<option value="${v.path}">${v.is_full_match ? '⭐ FULL MATCH: ' : ''}${v.rel} (${v.size_mb} MB)</option>`
    ).join('');

    // Render Homepage Match Library Cards
    if (bundles.length === 0) {
      libraryGrid.innerHTML = '<div class="tut-card"><p>No reconstructed 3D matches yet. Upload or pick a video above to build your first 3D match!</p></div>';
    } else {
      libraryGrid.innerHTML = bundles.map(item => `
        <div class="lib-card">
          <div class="lib-title">${item.title}</div>
          <div class="lib-teams">
            <span class="lib-team-chip"><span class="swatch" style="background:${item.team_left_hex}"></span>${item.team_left} (${item.poss_left}%)</span>
            <span class="lib-team-chip">${item.team_right} (${item.poss_right}%)<span class="swatch" style="background:${item.team_right_hex}"></span></span>
          </div>
          <div class="poss-bar"><div class="poss-fill" style="width:${item.poss_left}%"></div></div>
          <div class="lib-meta">
            <span class="lib-tag">⏱ ${formatClock(item.duration_sec)}</span>
            <span class="lib-tag">🎞 ${item.n_frames} frames @ ${item.eff_fps} fps</span>
            ${item.ball_coverage_pct != null ? `<span class="lib-tag">⚽ ${item.ball_coverage_pct}% ball lock • ${item.aerial_flights || 0} 3D arcs</span>` : ''}
            <span class="lib-tag">💾 ${item.size_mb} MB</span>
          </div>
          <div class="lib-actions">
            <button class="btn btn-primary btn-open-bundle" data-name="${item.name}">🏟️ Launch 3D Studio</button>
            <a class="btn btn-secondary" href="/api/reconstructions/${encodeURIComponent(item.name)}/stats.csv" download>📥 Stats CSV</a>
          </div>
        </div>
      `).join('');

      libraryGrid.querySelectorAll('.btn-open-bundle').forEach(btn => {
        btn.addEventListener('click', () => showStudioView(btn.dataset.name));
      });
    }

    // Resume monitoring any active running background job after page reload
    const running = jobs.find(j => j.status === 'running');
    if (running && state.activeJobId !== running.job_id) {
      state.activeJobId = running.job_id;
      homeProgressCard.style.display = 'flex';
      hpTitle.textContent = `Reconstructing: ${running.match_title || running.video_path}`;
      btnHomeStartRecon.disabled = true;
      startElapsedClock();
      pollHomeJob(running.job_id);
    }
  } catch (err) {
    console.error('Failed to load home data:', err);
  }
}

async function fetchAndLoadBundle(name) {
  if (!name) return;
  state.currentBundleName = name;
  showBanner(`Loading 3D Match: ${name}...`);
  const res = await fetch(`/api/reconstructions/${encodeURIComponent(name)}`);
  const data = await res.json();
  loadBundle(data);
  if (studioSubTitle) {
    studioSubTitle.textContent = `${data.meta.match_title} • Zero-API 3D Engine`;
  }
  btnPlay.textContent = state.playing ? '❚❚' : '▶';
}

bundleSelect.addEventListener('change', () => fetchAndLoadBundle(bundleSelect.value));

// Resize handler
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// ============================================================
// MAIN 60-FPS RENDER LOOP
// ============================================================
let lastTs = performance.now();
function animate(now) {
  requestAnimationFrame(animate);
  if (state.activeView !== 'studio') return;
  const realDt = Math.min(0.05, (now - lastTs) / 1000);
  lastTs = now;

  if (state.bundle) {
    if (state.playing) {
      state.currentTime += realDt * state.playSpeed;
      if (state.currentTime >= state.duration) {
        state.currentTime = 0;
        ballTrailRing.length = 0;
        syncPipVideo(true);
      }
    }
    updateSceneAtTime(state.currentTime, realDt);
    if (chkPipVideo.checked && state.playing && Math.random() < 0.04) syncPipVideo(false);
  } else {
    controls.update();
  }
  renderer.render(scene, camera);
}

// Initial Route: open Board 2D (?view=board2d), Tactical Hub (?view=tactical), 3D Studio (?view=studio, ?t=, ?cam=, ?bundle=), else Homepage Hub!
(async function initApp() {
  initTacticalUI();
  initBoard2DUI();
  await loadHomeData();
  const qs = new URLSearchParams(window.location.search);
  if (qs.get('view') === 'board2d') {
    const mid = qs.get('match_id');
    const bun = qs.get('bundle');
    const t0 = qs.has('t') ? Number(qs.get('t')) : null;
    const bm = qs.get('bm');
    if (mid || bun) {
      await openBoard2DMatch(mid, t0, bun, bm);
    } else {
      const mr = await fetch('/api/tactical/matches?limit=20');
      const md = await mr.json();
      const first = (md.matches || []).find((m) => m.status === 'done' && m.board_path);
      if (first) await openBoard2DMatch(first.match_id, t0);
      else showTacticalView('batch');
    }
  } else if (qs.get('view') === 'tactical') {
    showTacticalView(qs.get('tab') || 'playbook');
  } else if (qs.get('view') === 'studio' || qs.has('t') || qs.has('cam') || qs.has('bundle')) {
    await showStudioView(qs.get('bundle') || state.latestBundleName);
  } else {
    showHomeView();
  }
  requestAnimationFrame(animate);
})();
