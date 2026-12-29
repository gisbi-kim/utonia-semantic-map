import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const MODE_COLORBARS = {
  3: { css: "linear-gradient(90deg,#30123b,#28bbec,#a2fc3c,#fb8022,#7a0403)", min: "Low Agree", mid: "0.75", max: "High Agree" },
  4: { css: "linear-gradient(90deg,#0f172a,#3b82f6,#eab308,#ef4444)", min: "Same", mid: "Shifted", max: "Corrected" },
  5: { css: "linear-gradient(90deg,#440154,#31688e,#35b779,#fde725)", min: "Ground", mid: "6 m", max: "18+ m" },
  6: { css: "linear-gradient(90deg,#16243d,#2563eb,#22d3ee,#facc15,#ffffff)", min: "Low (0)", mid: "Mid", max: "Retrorefl" },
  7: { css: "linear-gradient(90deg,#1e1b4b,#0ea5e9,#22c55e,#facc15)", min: "1 view", mid: "5 views", max: "12+ views" },
  8: { css: "linear-gradient(90deg,#0f172a,#38bdf8,#eab308,#ef4444)", min: "Static", mid: "Uncertain", max: "Dynamic" },
};

const VERTEX_SHADER = `
  attribute float aSemClass;
  attribute float aCluster;
  attribute vec3 aPca;
  attribute vec4 aMeta1; // conf, shift, height, intensity (0..1)
  attribute float aViews; // normalized 0..1
  attribute float aDyn;   // dynamic score 0..1

  uniform int uMode;
  uniform int uMotionFilter; // 0=all, 1=static only, 2=moving only
  uniform float uKeepRoadCtx;
  uniform float uPointSize;
  uniform float uMaxHeight;
  uniform float uMaxHeightWorld;
  uniform float uClassMask[16];
  uniform vec3 uClassColors[16];
  uniform vec3 uClusterColors[32];
  uniform float uPixelRatio;
  uniform float uIntLo;
  uniform float uIntHi;

  varying vec3 vColor;
  varying float vDiscard;
  varying float vAlpha;

  vec3 turbo(float x) {
    x = clamp(x, 0.0, 1.0);
    const vec4 kRed = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    const vec4 kGreen = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    const vec4 kBlue = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    const vec2 kRed2 = vec2(-152.94239396, 59.28637943);
    const vec2 kGreen2 = vec2(4.27729857, 2.82956604);
    const vec2 kBlue2 = vec2(-89.90310912, 27.34824973);
    vec4 v4 = vec4(1.0, x, x*x, x*x*x);
    vec2 v2 = v4.zw * v4.z;
    return clamp(vec3(
      dot(v4, kRed) + dot(v2, kRed2),
      dot(v4, kGreen) + dot(v2, kGreen2),
      dot(v4, kBlue) + dot(v2, kBlue2)
    ), 0.0, 1.0);
  }

  vec3 viridis(float x) {
    x = clamp(x, 0.0, 1.0);
    const vec3 c0 = vec3(0.2777, 0.0054, 0.3340);
    const vec3 c1 = vec3(0.1050, 1.4046, 1.3845);
    const vec3 c2 = vec3(-0.3308, 0.2148, 0.0950);
    const vec3 c3 = vec3(-4.6342, -5.7991, -19.3324);
    const vec3 c4 = vec3(6.2282, 14.1799, 56.6905);
    const vec3 c5 = vec3(4.7763, -13.7451, -65.3530);
    const vec3 c6 = vec3(-5.4354, 4.6458, 26.3124);
    return clamp(c0+x*(c1+x*(c2+x*(c3+x*(c4+x*(c5+x*c6))))), 0.0, 1.0);
  }

  vec3 shiftRamp(float x) {
    x = clamp(x, 0.0, 1.0);
    if (x < 0.33) return mix(vec3(0.08, 0.14, 0.28), vec3(0.23, 0.51, 0.96), x / 0.33);
    if (x < 0.66) return mix(vec3(0.23, 0.51, 0.96), vec3(0.92, 0.70, 0.03), (x - 0.33) / 0.33);
    return mix(vec3(0.92, 0.70, 0.03), vec3(0.94, 0.27, 0.27), (x - 0.66) / 0.34);
  }

  vec3 viewRamp(float x) {
    x = clamp(x, 0.0, 1.0);
    if (x < 0.33) return mix(vec3(0.12, 0.11, 0.29), vec3(0.05, 0.65, 0.91), x / 0.33);
    if (x < 0.66) return mix(vec3(0.05, 0.65, 0.91), vec3(0.13, 0.77, 0.37), (x - 0.33) / 0.33);
    return mix(vec3(0.13, 0.77, 0.37), vec3(0.98, 0.80, 0.08), (x - 0.66) / 0.34);
  }

  vec3 dynRamp(float x) {
    x = clamp(x, 0.0, 1.0);
    if (x < 0.35) return mix(vec3(0.06, 0.10, 0.20), vec3(0.22, 0.74, 0.97), x / 0.35);
    if (x < 0.65) return mix(vec3(0.22, 0.74, 0.97), vec3(0.92, 0.70, 0.03), (x - 0.35) / 0.30);
    return mix(vec3(0.92, 0.70, 0.03), vec3(0.94, 0.27, 0.27), (x - 0.65) / 0.35);
  }

  vec3 intensityRamp(float rawNorm) {
    float lv = log(1.0 + rawNorm * 255.0);
    float x = clamp((lv - uIntLo) / max(uIntHi - uIntLo, 0.5), 0.0, 1.0);
    if (x < 0.28) return mix(vec3(0.086, 0.141, 0.239), vec3(0.145, 0.388, 0.922), x / 0.28);
    if (x < 0.58) return mix(vec3(0.145, 0.388, 0.922), vec3(0.133, 0.827, 0.933), (x - 0.28) / 0.30);
    if (x < 0.85) return mix(vec3(0.133, 0.827, 0.933), vec3(0.980, 0.800, 0.082), (x - 0.58) / 0.27);
    return mix(vec3(0.980, 0.800, 0.082), vec3(1.0, 1.0, 1.0), (x - 0.85) / 0.15);
  }

  void main() {
    int ci = int(aSemClass + 0.5);
    int ki = int(aCluster + 0.5);
    float hWorld = aMeta1.z * uMaxHeightWorld;
    bool isMoving = (ci == 6);
    bool isFaintCtx = false;

    if (uMotionFilter == 1 && isMoving) {
      vDiscard = 1.0; gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return;
    }
    if (uMotionFilter == 2 && !isMoving) {
      if (uKeepRoadCtx > 0.5 && (ci == 0 || ci == 1)) {
        isFaintCtx = true;
      } else {
        vDiscard = 1.0; gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return;
      }
    }

    if (!isFaintCtx && (uClassMask[ci] < 0.5 || hWorld > uMaxHeight)) {
      vDiscard = 1.0;
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }
    vDiscard = 0.0;
    vAlpha = isFaintCtx ? 0.35 : 1.0;

    if (isFaintCtx) {
      vColor = vec3(0.18, 0.23, 0.31);
    } else if (uMode == 0) {
      vColor = uClassColors[ci];
      float lv = clamp((log(1.0 + aMeta1.w * 255.0) - uIntLo) / max(uIntHi - uIntLo, 0.5), 0.0, 1.0);
      float shade = isMoving ? 1.08 : (0.80 + 0.16 * clamp(aMeta1.z, 0.0, 1.0) + 0.14 * (lv - 0.45));
      vColor = clamp(vColor * shade, 0.0, 1.0);
    } else if (uMode == 1) {
      vColor = uClusterColors[ki] * (0.85 + 0.18 * aMeta1.z);
    } else if (uMode == 2) {
      vColor = aPca;
    } else if (uMode == 3) {
      vColor = turbo(aMeta1.x);
    } else if (uMode == 4) {
      vColor = shiftRamp(aMeta1.y);
    } else if (uMode == 5) {
      vColor = viridis(aMeta1.z);
    } else if (uMode == 6) {
      vColor = intensityRamp(aMeta1.w);
    } else if (uMode == 7) {
      vColor = viewRamp(aViews);
    } else {
      vColor = dynRamp(aDyn);
    }

    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mvPos;
    float dist = max(1.0, -mvPos.z);
    float boost = (uMotionFilter == 2 && isMoving) ? 1.45 : (isFaintCtx ? 0.72 : 1.0);
    gl_PointSize = clamp(uPointSize * boost * uPixelRatio * (180.0 / dist), 1.4, 20.0);
  }
`;

const FRAGMENT_SHADER = `
  varying vec3 vColor;
  varying float vDiscard;
  varying float vAlpha;
  void main() {
    if (vDiscard > 0.5) discard;
    vec2 c = gl_PointCoord - 0.5;
    float r2 = dot(c, c);
    if (r2 > 0.25) discard;
    float rim = 1.0 - smoothstep(0.10, 0.25, r2) * 0.22;
    gl_FragColor = vec4(vColor * rim, vAlpha);
  }
`;

let manifest, scene, camera, renderer, controls, material, pointsObj, trajLine, gridHelper, markerMesh;
let rawArrays = {};
let activeMode = 0;
let activeDataset = "boreas";
let datasetsRegistry = [];
let eventsBound = false;
let flyTargetPos = null;
let flyTargetLook = null;
let loadToken = 0;
let extraPromise = null;
let extraLoaded = false;

const LOG256 = Math.log1p(255.0);
const INTEN_LOG_LUT = Uint8Array.from({ length: 32 }, (_, q) =>
  Math.min(255, Math.max(0, Math.round(Math.expm1((q / 31) * LOG256))))
);

async function fetchGzipBuffer(url, signal) {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`${url} HTTP ${res.status}`);
  const rawBuf = await res.arrayBuffer();
  const head = new Uint8Array(rawBuf, 0, Math.min(2, rawBuf.byteLength));
  // If server did not auto-decompress (raw gzip magic 0x1F 0x8B), decompress natively in browser
  if (head.length === 2 && head[0] === 0x1f && head[1] === 0x8b) {
    const ds = new DecompressionStream("gzip");
    return await new Response(new Blob([rawBuf]).stream().pipeThrough(ds)).arrayBuffer();
  }
  return rawBuf;
}

function decodeCoreUPC1(buf) {
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);
  const magic = String.fromCharCode(u8[0], u8[1], u8[2], u8[3]);
  if (magic !== "UPC1") throw new Error("Invalid core magic: " + magic);
  const N = dv.getUint32(8, true);
  const step = dv.getFloat32(12, true);
  const bx = dv.getFloat32(16, true);
  const by = dv.getFloat32(20, true);
  const bz = dv.getFloat32(24, true);

  let off = 32;
  const zxLo = u8.subarray(off, off + N); off += N;
  const zxHi = u8.subarray(off, off + N); off += N;
  const zyLo = u8.subarray(off, off + N); off += N;
  const zyHi = u8.subarray(off, off + N); off += N;
  const zzLo = u8.subarray(off, off + N); off += N;
  const zzHi = u8.subarray(off, off + N); off += N;
  const semClu = u8.subarray(off, off + N); off += N;
  const dh6 = u8.subarray(off, off + N); off += N;
  const di5 = u8.subarray(off, off + N);

  const xyz = new Float32Array(N * 3);
  const semClass = new Uint8Array(N);
  const cluster = new Uint8Array(N);
  const height = new Uint8Array(N);
  const intensity = new Uint8Array(N);

  let qx = 0, qy = 0, qz = 0, hAcc = 0, iAcc = 0;
  for (let i = 0; i < N; i++) {
    const zx = zxLo[i] | (zxHi[i] << 8);
    const zy = zyLo[i] | (zyHi[i] << 8);
    const zz = zzLo[i] | (zzHi[i] << 8);
    qx += (zx >>> 1) ^ -(zx & 1);
    qy += (zy >>> 1) ^ -(zy & 1);
    qz += (zz >>> 1) ^ -(zz & 1);
    xyz[i * 3] = bx + qx * step;
    xyz[i * 3 + 1] = by + qy * step;
    xyz[i * 3 + 2] = bz + qz * step;

    const sc = semClu[i];
    semClass[i] = sc & 7;
    cluster[i] = sc >>> 3;

    hAcc = (hAcc + dh6[i]) & 63;
    height[i] = (hAcc << 2) | (hAcc >>> 4);

    iAcc = (iAcc + di5[i]) & 31;
    intensity[i] = INTEN_LOG_LUT[iAcc];
  }

  return {
    N,
    xyz,
    semClass,
    cluster,
    height,
    intensity,
    pcaRgb: new Uint8Array(N * 3),
    conf: new Uint8Array(N),
    shift: new Uint8Array(N),
    views: new Uint8Array(N),
    dyn: new Uint8Array(N),
  };
}

function decodeExtraUPE1(buf, target) {
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);
  const magic = String.fromCharCode(u8[0], u8[1], u8[2], u8[3]);
  if (magic !== "UPE1") throw new Error("Invalid extra magic: " + magic);
  const N = dv.getUint32(8, true);
  const maxViewsCap = Math.max(1, dv.getUint32(12, true));

  let off = 16;
  const dpR = u8.subarray(off, off + N); off += N;
  const dpG = u8.subarray(off, off + N); off += N;
  const dpB = u8.subarray(off, off + N); off += N;
  const dConf = u8.subarray(off, off + N); off += N;
  const dShift = u8.subarray(off, off + N); off += N;
  const vInt = u8.subarray(off, off + N); off += N;
  const dyn5 = u8.subarray(off, off + N);

  const { pcaRgb, conf, shift, views, dyn } = target;
  let rA = 0, gA = 0, bA = 0, cA = 0, sA = 0;
  for (let i = 0; i < N; i++) {
    rA = (rA + dpR[i]) & 31;
    gA = (gA + dpG[i]) & 31;
    bA = (bA + dpB[i]) & 31;
    cA = (cA + dConf[i]) & 31;
    sA = (sA + dShift[i]) & 31;
    pcaRgb[i * 3] = (rA << 3) | (rA >>> 2);
    pcaRgb[i * 3 + 1] = (gA << 3) | (gA >>> 2);
    pcaRgb[i * 3 + 2] = (bA << 3) | (bA >>> 2);
    conf[i] = (cA << 3) | (cA >>> 2);
    shift[i] = (sA << 3) | (sA >>> 2);
    views[i] = Math.min(255, Math.round((vInt[i] / maxViewsCap) * 255));
    const dv5 = dyn5[i] & 31;
    dyn[i] = (dv5 << 3) | (dv5 >>> 2);
  }
}

async function loadExtraAttributes(dsId, token) {
  try {
    const buf = await fetchGzipBuffer(`data/${dsId}/map_extra.bin.gz`);
    if (token !== loadToken || !pointsObj) return;
    decodeExtraUPE1(buf, rawArrays);

    const geom = pointsObj.geometry;
    const aPcaAttr = geom.getAttribute("aPca");
    const aMeta1Attr = geom.getAttribute("aMeta1");
    const aViewsAttr = geom.getAttribute("aViews");
    const aDynAttr = geom.getAttribute("aDyn");

    const { N, pcaRgb, conf, shift, views, dyn } = rawArrays;
    const aPca = aPcaAttr.array;
    const aMeta1 = aMeta1Attr.array;
    const aV = aViewsAttr.array;
    const aD = aDynAttr.array;

    for (let i = 0; i < N; i++) {
      aPca[i * 3] = pcaRgb[i * 3] / 255;
      aPca[i * 3 + 1] = pcaRgb[i * 3 + 1] / 255;
      aPca[i * 3 + 2] = pcaRgb[i * 3 + 2] / 255;
      aMeta1[i * 4] = conf[i] / 255;
      aMeta1[i * 4 + 1] = shift[i] / 255;
      aV[i] = views[i] / 255;
      aD[i] = dyn[i] / 255;
    }

    aPcaAttr.needsUpdate = true;
    aMeta1Attr.needsUpdate = true;
    aViewsAttr.needsUpdate = true;
    aDynAttr.needsUpdate = true;
    extraLoaded = true;
  } catch (err) {
    if (token === loadToken) console.error("Failed to load auxiliary attributes:", err);
  }
}

function hexToVec3(hex) {
  const h = hex.replace("#", "");
  const r = parseInt(h.slice(0, 2), 16) / 255;
  const g = parseInt(h.slice(2, 4), 16) / 255;
  const b = parseInt(h.slice(4, 6), 16) / 255;
  return new THREE.Vector3(r, g, b);
}

function fmtNum(n) {
  if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
  return String(n);
}

async function init() {
  try {
    const r = await fetch("data/datasets.json");
    if (r.ok) datasetsRegistry = await r.json();
  } catch (_) {}

  const params = new URLSearchParams(window.location.search);
  const reqDs = params.get("ds");
  const VALID_DS = ["boreas", "mulran", "mulran_kaist02", "mulran_riverside03", "oxford_spires", "ntu_viral", "kitti_00", "kitti_01", "kitti_02", "kitti_05", "kitti_08", "aprl_e5_f2", "aprl_mag4d_11"];
  const initialDs = reqDs && VALID_DS.includes(reqDs) ? reqDs : "boreas";

  setupRenderer();
  bindEvents();
  await loadDataset(initialDs);
  animate();
}

function setupRenderer() {
  const wrap = document.getElementById("canvas-wrap");
  scene = new THREE.Scene();
  scene.background = new THREE.Color("#070b12");
  scene.fog = new THREE.FogExp2("#070b12", 0.0010);

  camera = new THREE.PerspectiveCamera(52, window.innerWidth / window.innerHeight, 0.2, 2400);
  camera.up.set(0, 0, 1);

  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  wrap.appendChild(renderer.domElement);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.zoomSpeed = 2.6;
  controls.zoomToCursor = true;
  controls.panSpeed = 1.4;
  controls.screenSpacePanning = true;
  controls.maxDistance = 1400;
  controls.minDistance = 1.5;
  controls.addEventListener("start", () => {
    flyTargetPos = null;
    flyTargetLook = null;
  });

  markerMesh = new THREE.Mesh(
    new THREE.SphereGeometry(0.65, 16, 16),
    new THREE.MeshBasicMaterial({ color: 0xffffff })
  );
  markerMesh.visible = false;
  scene.add(markerMesh);
}

function disposeSceneData() {
  if (pointsObj) {
    scene.remove(pointsObj);
    pointsObj.geometry.dispose();
    pointsObj.material.dispose();
    pointsObj = null;
    material = null;
  }
  if (trajLine) {
    scene.remove(trajLine);
    trajLine.geometry.dispose();
    trajLine.material.dispose();
    trajLine = null;
  }
  if (gridHelper) {
    scene.remove(gridHelper);
    gridHelper.geometry.dispose();
    if (Array.isArray(gridHelper.material)) gridHelper.material.forEach((m) => m.dispose());
    else gridHelper.material.dispose();
    gridHelper = null;
  }
  if (markerMesh) markerMesh.visible = false;
}

async function loadDataset(dsId) {
  const myToken = ++loadToken;
  extraLoaded = false;
  extraPromise = null;

  const loadEl = document.getElementById("loading");
  const loadSub = document.getElementById("loading-detail");
  loadEl.classList.remove("done");
  loadSub.textContent = `Fetching ${dsId} manifest…`;

  try {
    activeDataset = dsId;
    document.querySelectorAll(".ds-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.ds === dsId);
    });

    const mRes = await fetch(`data/${dsId}/manifest.json`);
    if (!mRes.ok) throw new Error(`manifest HTTP ${mRes.status}`);
    if (myToken !== loadToken) return;
    manifest = await mRes.json();

    const coreMB = ((manifest.core_bytes || manifest.binary_bytes) / 1e6).toFixed(1);
    loadSub.textContent = `Loading ${fmtNum(manifest.voxel_count)} voxels (${coreMB} MB compressed)…`;
    const coreBuf = await fetchGzipBuffer(`data/${dsId}/map_core.bin.gz`);
    if (myToken !== loadToken) return;

    rawArrays = decodeCoreUPC1(coreBuf);

    disposeSceneData();
    buildSceneObjects(manifest);
    populateUI(manifest);
    setMode(activeMode);
    setMotionFilter("all");
    document.getElementById("inspect-body").innerHTML =
      "Click on the 3D map to inspect coordinates, Utonia cluster, semantic class, view count, and multi-view consensus score.";

    const url = new URL(window.location.href);
    url.searchParams.set("ds", dsId);
    history.replaceState(null, "", url.pathname + url.search);

    setTimeout(() => {
      if (myToken === loadToken) loadEl.classList.add("done");
    }, 80);

    // Stream auxiliary channels (PCA RGB, Confidence, Shift, Views, Dynamic Score) in background
    extraPromise = loadExtraAttributes(dsId, myToken);
  } catch (err) {
    if (myToken === loadToken) {
      loadSub.textContent = "Failed to load dataset: " + err.message;
      console.error(err);
    }
  }
}

function buildSceneObjects(m) {

  const { N, xyz, semClass, cluster, pcaRgb, conf, shift, height, intensity, views, dyn } = rawArrays;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(xyz, 3));

  const aSem = new Float32Array(N);
  const aClu = new Float32Array(N);
  const aPca = new Float32Array(N * 3);
  const aMeta1 = new Float32Array(N * 4);
  const aV = new Float32Array(N);
  const aDyn = new Float32Array(N);

  for (let i = 0; i < N; i++) {
    aSem[i] = semClass[i];
    aClu[i] = cluster[i] % 32;
    aPca[i * 3] = pcaRgb[i * 3] / 255;
    aPca[i * 3 + 1] = pcaRgb[i * 3 + 1] / 255;
    aPca[i * 3 + 2] = pcaRgb[i * 3 + 2] / 255;
    aMeta1[i * 4] = conf[i] / 255;
    aMeta1[i * 4 + 1] = shift[i] / 255;
    aMeta1[i * 4 + 2] = height[i] / 255;
    aMeta1[i * 4 + 3] = intensity[i] / 255;
    aV[i] = views[i] / 255;
    aDyn[i] = dyn[i] / 255;
  }

  geom.setAttribute("aSemClass", new THREE.BufferAttribute(aSem, 1));
  geom.setAttribute("aCluster", new THREE.BufferAttribute(aClu, 1));
  geom.setAttribute("aPca", new THREE.BufferAttribute(aPca, 3));
  geom.setAttribute("aMeta1", new THREE.BufferAttribute(aMeta1, 4));
  geom.setAttribute("aViews", new THREE.BufferAttribute(aV, 1));
  geom.setAttribute("aDyn", new THREE.BufferAttribute(aDyn, 1));

  const classColors = Array.from({ length: 16 }, () => new THREE.Vector3(0.5, 0.5, 0.5));
  m.classes.forEach((c) => { classColors[c.id] = hexToVec3(c.color); });

  const clusterColors = Array.from({ length: 32 }, (_, i) => {
    const col = new THREE.Color().setHSL(((i * 0.61803398875) % 1.0), 0.72, 0.56);
    const srgb = { r: 0, g: 0, b: 0 };
    col.getRGB(srgb, THREE.SRGBColorSpace);
    return new THREE.Vector3(srgb.r, srgb.g, srgb.b);
  });

  const classMask = new Float32Array(16).fill(1.0);

  // Compute log1p intensity percentiles for vibrant auto-stretched reflectivity visualization
  const intSamples = [];
  const intStep = Math.max(1, Math.floor(N / 100000));
  for (let i = 0; i < N; i += intStep) intSamples.push(Math.log1p(intensity[i]));
  intSamples.sort((a, b) => a - b);
  const intLo = intSamples[Math.floor(intSamples.length * 0.02)] ?? 0.0;
  let intHi = intSamples[Math.floor(intSamples.length * 0.99)] ?? 3.7;
  if (intHi - intLo < 1.5) intHi = intLo + 1.5;

  material = new THREE.ShaderMaterial({
    vertexShader: VERTEX_SHADER,
    fragmentShader: FRAGMENT_SHADER,
    transparent: true,
    uniforms: {
      uMode: { value: 0 },
      uMotionFilter: { value: 0 },
      uKeepRoadCtx: { value: 1.0 },
      uPointSize: { value: 2.2 },
      uMaxHeight: { value: 100.0 },
      uMaxHeightWorld: { value: m.height_max_m || 20.0 },
      uClassMask: { value: classMask },
      uClassColors: { value: classColors },
      uClusterColors: { value: clusterColors },
      uPixelRatio: { value: renderer.getPixelRatio() },
      uIntLo: { value: intLo },
      uIntHi: { value: intHi },
    },
  });

  pointsObj = new THREE.Points(geom, material);
  pointsObj.frustumCulled = false;
  scene.add(pointsObj);

  // Subtle ground grid aligned with XY plane (Z-up)
  gridHelper = new THREE.GridHelper(600, 60, 0x1e3a5f, 0x0f172a);
  gridHelper.rotation.x = Math.PI / 2;
  gridHelper.position.set(m.center[0], m.center[1], m.ground_z - 0.15);
  scene.add(gridHelper);

  // Trajectory polyline
  if (m.trajectory && m.trajectory.length > 1) {
    const tPts = m.trajectory.map((p) => new THREE.Vector3(p[0], p[1], p[2] + 0.35));
    const tGeom = new THREE.BufferGeometry().setFromPoints(tPts);
    const tMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.9 });
    trajLine = new THREE.Line(tGeom, tMat);
    scene.add(trajLine);
  }

  // Click highlight marker already added in setupRenderer()

  const ptSlider = document.getElementById("pt-size");
  if (ptSlider) material.uniforms.uPointSize.value = Number(ptSlider.value);
  const trCb = document.getElementById("toggle-traj");
  if (trajLine && trCb) trajLine.visible = trCb.checked;
  const grCb = document.getElementById("toggle-grid");
  if (gridHelper && grCb) gridHelper.visible = grCb.checked;

  applyCameraPreset("overview");
}

function applyCameraPreset(name) {
  flyTargetPos = null;
  flyTargetLook = null;
  const preset = manifest.camera_presets[name] || manifest.camera_presets.overview;
  camera.position.set(...preset.pos);
  controls.target.set(...preset.target);
  controls.update();

  document.querySelectorAll("#preset-row .chip").forEach((b) => {
    b.classList.toggle("active", b.dataset.preset === name);
  });
}

function populateUI(m) {
  document.getElementById("map-title").textContent = m.title || "Urban Semantic Map";
  document.getElementById("map-subtitle").textContent = `${m.dataset} · ${m.voxel_size}m voxels · Utonia ${m.model_name}`;
  document.getElementById("stat-voxels").textContent = fmtNum(m.voxel_count);
  document.getElementById("stat-frames").textContent = String(m.keyframe_count);
  document.getElementById("stat-views").textContent = m.metrics.avg_views.toFixed(1) + "x";
  document.getElementById("stat-len").textContent = Math.round(m.route_length_m) + "m";

  const dCons = (m.metrics.ours_consistency - m.metrics.naive_consistency) * 100;
  const sign = dCons >= 0 ? "+" : "";
  document.getElementById("metric-cons").textContent =
    `${(m.metrics.ours_consistency * 100).toFixed(1)}% (${sign}${dCons.toFixed(2)}%)`;
  document.getElementById("metric-flip").textContent =
    `${(m.metrics.label_flip_rate * 100).toFixed(1)}%`;
  document.getElementById("metric-conf").textContent =
    m.metrics.mean_confidence.toFixed(3);
  const movVox = m.moving_voxel_count || 0;
  const movClu = m.moving_cluster_count || 0;
  document.getElementById("metric-moving").textContent =
    `${fmtNum(movVox)} (${movClu} tracks)`;

  const totalForPct = m.total_fused_voxels || m.voxel_count;
  const list = document.getElementById("legend-list");
  list.innerHTML = "";
  m.classes.forEach((c) => {
    if (c.count === 0) return;
    const pct = ((c.count / totalForPct) * 100).toFixed(1);
    const el = document.createElement("div");
    el.className = "legend-item";
    el.dataset.cid = c.id;
    el.innerHTML = `
      <span class="swatch" style="background:${c.color}"></span>
      <span class="legend-name">${c.name}</span>
      <span class="legend-pct">${pct}%</span>
    `;
    el.addEventListener("click", () => {
      const mask = material.uniforms.uClassMask.value;
      mask[c.id] = mask[c.id] > 0.5 ? 0.0 : 1.0;
      el.classList.toggle("off", mask[c.id] < 0.5);
    });
    list.appendChild(el);
  });

  // Update z-clip slider range
  const zClip = document.getElementById("z-clip");
  zClip.max = Math.max(15, Math.ceil(m.height_max_m + 5));
  zClip.value = zClip.max;
}

function setMode(mode) {
  activeMode = mode;
  material.uniforms.uMode.value = mode;
  document.querySelectorAll(".mode-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.mode) === mode);
  });
  const cbWrap = document.getElementById("colorbar-wrap");
  const legList = document.getElementById("legend-list");
  if (MODE_COLORBARS[mode]) {
    cbWrap.classList.remove("hidden");
    document.getElementById("colorbar").style.background = MODE_COLORBARS[mode].css;
    document.getElementById("cb-min").textContent = MODE_COLORBARS[mode].min;
    document.getElementById("cb-mid").textContent = MODE_COLORBARS[mode].mid;
    document.getElementById("cb-max").textContent = MODE_COLORBARS[mode].max;
    legList.style.opacity = mode === 0 ? "1" : "0.55";
  } else {
    cbWrap.classList.add("hidden");
    legList.style.opacity = "1";
  }
}

function pickPointAtPointer(ev) {
  const rect = renderer.domElement.getBoundingClientRect();
  const nx = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  const ny = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  const raycaster = new THREE.Raycaster();
  raycaster.setFromCamera(new THREE.Vector2(nx, ny), camera);

  // Fast strided closest-point-to-ray search (great for 1M-2M points!)
  const ro = raycaster.ray.origin;
  const rd = raycaster.ray.direction;
  const { N, xyz, semClass } = rawArrays;
  if (!N || !xyz || !material) return -1;
  const mask = material.uniforms.uClassMask.value;
  const mf = material.uniforms.uMotionFilter.value;
  const stride = Math.max(1, Math.floor(N / 120000));
  let bestIdx = -1;
  let bestScore = Infinity;

  for (let i = 0; i < N; i += stride) {
    if (mask[semClass[i]] < 0.5) continue;
    if (mf === 1 && semClass[i] === 6) continue;
    if (mf === 2 && semClass[i] !== 6) continue;
    const vx = xyz[i * 3] - ro.x;
    const vy = xyz[i * 3 + 1] - ro.y;
    const vz = xyz[i * 3 + 2] - ro.z;
    const t = vx * rd.x + vy * rd.y + vz * rd.z;
    if (t < 1.0) continue;
    const px = vx - rd.x * t;
    const py = vy - rd.y * t;
    const pz = vz - rd.z * t;
    const d2 = px * px + py * py + pz * pz;
    const thresh = Math.max(0.4, 0.015 * t);
    if (d2 < thresh * thresh) {
      const score = t * 0.25 + Math.sqrt(d2) * 3.0;
      if (score < bestScore) { bestScore = score; bestIdx = i; }
    }
  }
  return bestIdx;
}

async function inspectAtPointer(ev) {
  const bestIdx = pickPointAtPointer(ev);
  if (bestIdx < 0) return;
  if (!extraLoaded && extraPromise) await extraPromise;
  const { xyz, semClass, cluster, conf, shift, height, intensity, views, dyn } = rawArrays;
  const x = xyz[bestIdx * 3];
  const y = xyz[bestIdx * 3 + 1];
  const z = xyz[bestIdx * 3 + 2];
  markerMesh.position.set(x, y, z);
  markerMesh.visible = true;

  const cls = manifest.classes.find((c) => c.id === semClass[bestIdx]);
  const confVal = manifest.conf_min + (conf[bestIdx] / 255) * (manifest.conf_max - manifest.conf_min);
  const shiftVal = (shift[bestIdx] / 255) * (manifest.shift_max || 0.25);
  const hVal = (height[bestIdx] / 255) * (manifest.height_max_m || 20);
  const vVal = Math.round((views[bestIdx] / 255) * (manifest.max_views_cap || 12));

  document.getElementById("inspect-body").innerHTML = `
    <div class="inspect-grid">
      <span class="inspect-k">Semantic Class</span>
      <span class="inspect-v" style="color:${cls?.color || '#fff'}">${cls?.name || semClass[bestIdx]}</span>
      <span class="inspect-k">Utonia Cluster</span>
      <span class="inspect-v">#${cluster[bestIdx]}</span>
      <span class="inspect-k">Position (m)</span>
      <span class="inspect-v">${x.toFixed(1)}, ${y.toFixed(1)}, ${z.toFixed(1)}</span>
      <span class="inspect-k">Height Above Ground</span>
      <span class="inspect-v">${hVal.toFixed(2)} m</span>
      <span class="inspect-k">Multi-View Consensus</span>
      <span class="inspect-v">${confVal.toFixed(3)}</span>
      <span class="inspect-k">Shift vs Naive Mean</span>
      <span class="inspect-v">${shiftVal.toFixed(4)}</span>
      <span class="inspect-k">Dynamic Score</span>
      <span class="inspect-v" style="color:${semClass[bestIdx]===6 ? '#ef4444' : '#cbd5e1'}">${(dyn[bestIdx]/255).toFixed(3)}${semClass[bestIdx]===6 ? ' (MOVING)' : ''}</span>
      <span class="inspect-k">Keyframe Views</span>
      <span class="inspect-v">${vVal}${vVal >= (manifest.max_views_cap || 12) ? "+" : ""}</span>
      <span class="inspect-k">Intensity</span>
      <span class="inspect-v">${intensity[bestIdx]}</span>
    </div>
  `;
}

function setMotionFilter(val) {
  const modeInt = val === "static" ? 1 : (val === "moving" ? 2 : 0);
  material.uniforms.uMotionFilter.value = modeInt;
  document.querySelectorAll("#motion-row .chip").forEach((x) => {
    x.classList.toggle("active", x.dataset.motion === val);
  });
  document.getElementById("ctx-check-wrap").style.display = modeInt === 2 ? "flex" : "none";
}

function bindEvents() {
  if (eventsBound) return;
  eventsBound = true;

  document.querySelectorAll(".ds-btn").forEach((b) => {
    b.addEventListener("click", () => {
      if (b.dataset.ds !== activeDataset) loadDataset(b.dataset.ds);
    });
  });

  document.querySelectorAll(".mode-btn").forEach((b) => {
    b.addEventListener("click", () => setMode(Number(b.dataset.mode)));
  });

  document.querySelectorAll("#preset-row .chip").forEach((b) => {
    b.addEventListener("click", () => applyCameraPreset(b.dataset.preset));
  });

  document.querySelectorAll("#motion-row .chip").forEach((b) => {
    b.addEventListener("click", () => setMotionFilter(b.dataset.motion));
  });

  document.getElementById("toggle-road-ctx").addEventListener("change", (e) => {
    material.uniforms.uKeepRoadCtx.value = e.target.checked ? 1.0 : 0.0;
  });

  document.getElementById("pt-size").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    material.uniforms.uPointSize.value = v;
    document.getElementById("pt-size-val").textContent = v.toFixed(1);
  });

  document.getElementById("z-clip").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    const isMax = v >= Number(e.target.max) - 0.1;
    material.uniforms.uMaxHeight.value = isMax ? 200.0 : v;
    document.getElementById("z-clip-val").textContent = isMax ? "All" : v.toFixed(1) + " m";
  });

  document.getElementById("toggle-traj").addEventListener("change", (e) => {
    if (trajLine) trajLine.visible = e.target.checked;
  });

  document.getElementById("toggle-grid").addEventListener("change", (e) => {
    if (gridHelper) gridHelper.visible = e.target.checked;
  });

  document.getElementById("btn-all-classes").addEventListener("click", () => {
    material.uniforms.uClassMask.value.fill(1.0);
    document.querySelectorAll(".legend-item").forEach((el) => el.classList.remove("off"));
  });

  let downPos = null;
  renderer.domElement.addEventListener("pointerdown", (e) => { downPos = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener("pointerup", (e) => {
    if (!downPos) return;
    const dx = e.clientX - downPos[0];
    const dy = e.clientY - downPos[1];
    if (dx * dx + dy * dy < 16) inspectAtPointer(e);
  });

  renderer.domElement.addEventListener("dblclick", (e) => {
    const idx = pickPointAtPointer(e);
    if (idx < 0) return;
    const { xyz } = rawArrays;
    const look = new THREE.Vector3(xyz[idx * 3], xyz[idx * 3 + 1], xyz[idx * 3 + 2]);
    const dir = new THREE.Vector3().subVectors(camera.position, controls.target);
    const curDist = Math.max(dir.length(), 1.0);
    dir.normalize();
    const targetDist = Math.min(Math.max(curDist * 0.35, 18.0), 42.0);
    flyTargetLook = look;
    flyTargetPos = look.clone().addScaledVector(dir, targetDist);
    markerMesh.position.copy(look);
    markerMesh.visible = true;
  });

  window.addEventListener("keydown", (e) => {
    if (e.key >= "1" && e.key <= "9") setMode(Number(e.key) - 1);
    else if (e.key === "r" || e.key === "R") applyCameraPreset("overview");
    else if (e.key === "t" || e.key === "T") {
      const cb = document.getElementById("toggle-traj");
      cb.checked = !cb.checked;
      if (trajLine) trajLine.visible = cb.checked;
    }
  });

  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    material.uniforms.uPixelRatio.value = renderer.getPixelRatio();
  });
}

function animate() {
  requestAnimationFrame(animate);
  if (flyTargetPos && flyTargetLook) {
    camera.position.lerp(flyTargetPos, 0.16);
    controls.target.lerp(flyTargetLook, 0.16);
    if (camera.position.distanceTo(flyTargetPos) < 0.25 && controls.target.distanceTo(flyTargetLook) < 0.25) {
      camera.position.copy(flyTargetPos);
      controls.target.copy(flyTargetLook);
      flyTargetPos = null;
      flyTargetLook = null;
    }
  }
  controls.update();
  renderer.render(scene, camera);
}

init();
