#!/usr/bin/env python3
"""
Builds the self-contained RL Commander V3 browser bundle:
  survev_AI_RL/dist/rl_browser_bundle.js

Reuses the exact V3 patches from buildExtensionBrain.py on top of the untouched
survev_freefireaim_extension/survev_aim_assist.js, and embeds a zero-dependency
browser RL V3 inference + transition collector bridged via CDP Runtime.addBinding
(`window.__SURVEV_RL_BRIDGE__`) — zero CORS / zero Mixed-Content even on https://survev.io!
"""

import os
import sys

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from buildExtensionBrain import (
    EXT_ROOT,
    ROOT_DIR,
    patch_anti_jitter_module,
    patch_rl_v3_modules,
    strip_module_syntax,
)

BOT_CORE_DIR = os.path.abspath(os.path.join(ROOT_DIR, "..", "survev_bot_core"))
if BOT_CORE_DIR not in sys.path:
    sys.path.insert(0, BOT_CORE_DIR)
from brainCorePatches import (  # noqa: E402
    load_physics_contract_js,
    patch_shared_physics_and_actuators,
)

SRC_BUNDLE = os.path.join(EXT_ROOT, "survev_aim_assist.js")
OUT_DIR = os.path.join(ROOT_DIR, "dist")
OUT_PATH = os.path.join(OUT_DIR, "rl_browser_bundle.js")

RL_BROWSER_ENGINE_JS = r"""
// ==================== RL Commander V3 Browser Engine (CDP Bridge) ====================
const rlCommander = {
  active: false,
  cmd: 0,
  moveDx: 0,
  moveDy: 0,
  healMode: 0,
  targetEntityId: 0,
};

function setRlCommanderEnabled(enabled) {
  rlCommander.active = !!enabled;
  if (!rlCommander.active) {
    rlCommander.cmd = 0;
    rlCommander.moveDx = 0;
    rlCommander.moveDy = 0;
    rlCommander.healMode = 0;
    rlCommander.targetEntityId = 0;
  }
}

function applyRlV3Command(cmdObj) {
  if (!cmdObj || typeof cmdObj !== 'object') {
    setRlCommanderEnabled(false);
    return;
  }
  rlCommander.active = true;
  rlCommander.cmd = cmdObj.cmd | 0;
  rlCommander.moveDx = Number(cmdObj.moveDx) || 0;
  rlCommander.moveDy = Number(cmdObj.moveDy) || 0;
  rlCommander.healMode = cmdObj.healMode | 0;
  rlCommander.targetEntityId = cmdObj.targetEntityId | 0;
}

function getRlV3Candidates() {
  return state.lastV3Candidates || null;
}

const RL_BROWSER_OBS_DIM = 132;
const RL_BROWSER_CMD_DIM = 13;
const RL_BROWSER_MOVE_DIM = 2;
const RL_BROWSER_HEAL_DIM = 3;
const RL_BROWSER_CMD_NAMES = [
  'MOVE', 'LOOT_0', 'LOOT_1', 'LOOT_2', 'LOOT_3', 'LOOT_4', 'LOOT_5',
  'BREAK_0', 'BREAK_1', 'BREAK_2', 'BREAK_3', 'EXIT', 'TEAM',
];
const RL_BROWSER_HEAL_NAMES = ['AUTO', 'HEAL', 'NO_HEAL'];
const RL_BROWSER_LOG_2PI = Math.log(2 * Math.PI);
const RL_BROWSER_LIDAR_RAYS = 16;
const RL_BROWSER_LIDAR_MAX = 24.0;

function rlBrNum(v, fb = 0) {
  return typeof v === 'number' && Number.isFinite(v) ? v : fb;
}
function rlBrClamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}
function rlBrGauss() {
  const u1 = Math.max(1e-7, Math.random());
  const u2 = Math.random();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}
function rlBrLayerNorm(x, w, b) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    v += d * d;
  }
  const inv = 1.0 / Math.sqrt(v / n + 1e-5);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * w[i] + b[i];
  return out;
}
function rlBrLinear(x, wRows, b) {
  const m = wRows.length;
  const n = x.length;
  const out = new Float32Array(m);
  for (let i = 0; i < m; i++) {
    const row = wRows[i];
    let s = b[i];
    for (let j = 0; j < n; j++) s += row[j] * x[j];
    out[i] = s;
  }
  return out;
}
function rlBrTanh(x) {
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = Math.tanh(x[i]);
  return out;
}
function rlBrMaskedSoftmax(logits, mask) {
  const n = logits.length;
  let mx = -Infinity;
  for (let i = 0; i < n; i++) {
    if (mask && !mask[i]) continue;
    const v = rlBrNum(logits[i], 0);
    if (v > mx) mx = v;
  }
  if (!Number.isFinite(mx)) mx = 0;
  const probs = new Array(n).fill(0);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    if (mask && !mask[i]) continue;
    const e = Math.exp(rlBrClamp(rlBrNum(logits[i], 0) - mx, -20, 20));
    probs[i] = e;
    sum += e;
  }
  if (sum <= 0) {
    probs[0] = 1;
    return probs;
  }
  for (let i = 0; i < n; i++) probs[i] /= sum;
  return probs;
}
function rlBrSampleCat(probs) {
  let r = Math.random();
  let last = 0;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i] > 0) last = i;
    r -= probs[i];
    if (r <= 0 && probs[i] > 0) return i;
  }
  return last;
}
function rlBrArgmaxCat(probs) {
  let bi = 0;
  let bv = -1;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i] > bv) {
      bv = probs[i];
      bi = i;
    }
  }
  return bi;
}

function rlBrBuildMask(obs) {
  const mask = new Array(RL_BROWSER_CMD_DIM).fill(0);
  mask[0] = 1;
  for (let k = 0; k < 6; k++) if (obs[42 + k * 5] > 0.5) mask[1 + k] = 1;
  for (let k = 0; k < 4; k++) if (obs[72 + k * 5] > 0.5) mask[7 + k] = 1;
  if (obs[92] > 0.5) mask[11] = 1;
  if (obs[96] > 0.5) mask[12] = 1;
  return mask;
}

function rlBrScopeScore(id) {
  if (!id) return 0;
  const s = String(id);
  if (s === '15xscope') return 1;
  if (s === '8xscope') return 0.85;
  if (s === '4xscope') return 0.65;
  if (s === '2xscope') return 0.4;
  return 0.15;
}

function rlBrGetGasState() {
  const gas = SURVEV_GLOBAL.gas;
  const map = SURVEV_GLOBAL.map;
  const mapW = map?.width || 720;
  const mapH = map?.height || 720;
  if (!gas) {
    return {
      mode: 0,
      curPos: { x: mapW * 0.5, y: mapH * 0.5 },
      curRad: mapW,
      safePos: { x: mapW * 0.5, y: mapH * 0.5 },
      safeRad: mapW,
    };
  }
  const mode = gas.mode | 0;
  const curPos = (typeof gas.getCircle === 'function' ? gas.getCircle()?.pos : null) || gas.circle?.pos || gas.posOld || { x: mapW * 0.5, y: mapH * 0.5 };
  const curRad = (typeof gas.getCircle === 'function' ? gas.getCircle()?.rad : null) ?? gas.circle?.rad ?? gas.radOld ?? mapW;
  const safePos = gas.posNew || gas.circleNew?.pos || curPos;
  const safeRad = gas.radNew ?? gas.circleNew?.rad ?? curRad;
  return { mode, curPos, curRad: Math.max(0, rlBrNum(curRad, mapW)), safePos, safeRad: Math.max(0, rlBrNum(safeRad, mapW)) };
}

class RlBrowserController {
  constructor() {
    this.enabled = true;
    this.train = false;
    this.bcRecord = false;
    this.botId = 'BrowserRL';
    this.botName = 'BrowserRL';
    this.weights = null;
    this.version = 0;

    this.transitionQueue = [];
    this.lastDecisionAt = 0;
    this.lastTelemetryAt = 0;
    this.resetEpisode();
  }

  setWeights(w) {
    if (!w || typeof w !== 'object') return false;
    if (w.schemaVersion && w.schemaVersion !== 3) return false;
    if (!w.fc1W || !w.fc2W || !w.cmdW || !w.moveW || !w.healW || !w.criticW) return false;
    this.weights = w;
    this.version = w.version | 0;
    return true;
  }

  configure(cfg) {
    if (!cfg || typeof cfg !== 'object') return;
    if (cfg.enabled !== undefined) this.enabled = !!cfg.enabled;
    if (cfg.train !== undefined) this.train = !!cfg.train;
    if (cfg.bcRecord !== undefined) this.bcRecord = !!cfg.bcRecord;
    if (cfg.botId) this.botId = String(cfg.botId);
    if (cfg.botName) this.botName = String(cfg.botName);
    if (cfg.weights) this.setWeights(cfg.weights);
  }

  _emitBridge(payload) {
    try {
      if (typeof window.__SURVEV_RL_BRIDGE__ === 'function') {
        window.__SURVEV_RL_BRIDGE__(JSON.stringify(payload));
      }
    } catch (_) {}
  }

  resetEpisode() {
    this.prevObs = null;
    this.prevValidMask = null;
    this.prevCmd = 0;
    this.prevMoveXY = [0, 0];
    this.prevHealMode = 0;
    this.prevLogProb = 0;
    this.prevValue = 0;
    this.prevPolicyVersion = 0;
    this.currentCmdObj = { cmd: 0, moveDx: 0, moveDy: 0, healMode: 0, targetEntityId: 0 };
    this.lastDecisionAt = 0;
    this.inBunker = false;
    this.prevInBunker = false;
    this.lastHp = 100;
    this.lastGearTierSum = 0;
    this.lastGunScoreSum = 0;
    this.lastOutsideSafeDist = null;
    this.lastSafeGasX = 0;
    this.lastSafeGasY = 0;
    this.lastSafeGasRad = -1;
    this.trackedEnemyDmg = new Map();
    this.posHistory = [];
    this.lastDamagedAt = 0;
    this.lastDealtDmgAt = 0;
    this.episodeReward = 0;
    this.episodeSteps = 0;
    this.terminalSent = false;
  }

  _normalizeObs(obs) {
    const w = this.weights;
    const out = new Float32Array(RL_BROWSER_OBS_DIM);
    if (!w || !Array.isArray(w.obsMean) || !Array.isArray(w.obsStd)) {
      for (let i = 0; i < RL_BROWSER_OBS_DIM; i++) out[i] = rlBrNum(obs[i], 0);
      return out;
    }
    for (let i = 0; i < RL_BROWSER_OBS_DIM; i++) {
      const val = rlBrNum(obs[i], 0);
      const s = Math.max(1e-3, rlBrNum(w.obsStd[i], 1));
      out[i] = rlBrClamp((val - rlBrNum(w.obsMean[i], 0)) / s, -5.0, 5.0);
    }
    return out;
  }

  _forward(obs) {
    const w = this.weights;
    const x = this._normalizeObs(obs);
    let h = rlBrLinear(x, w.fc1W, w.fc1B);
    if (w.ln1W && w.ln1B) h = rlBrLayerNorm(h, w.ln1W, w.ln1B);
    h = rlBrTanh(h);
    h = rlBrLinear(h, w.fc2W, w.fc2B);
    if (w.ln2W && w.ln2B) h = rlBrLayerNorm(h, w.ln2W, w.ln2B);
    h = rlBrTanh(h);
    return {
      cmdLogits: rlBrLinear(h, w.cmdW, w.cmdB),
      moveMu: rlBrLinear(h, w.moveW, w.moveB),
      moveLogStd: Array.isArray(w.moveLogStd) ? w.moveLogStd : [-0.7, -0.7],
      healLogits: rlBrLinear(h, w.healW, w.healB),
      value: rlBrNum(rlBrLinear(h, w.criticW, w.criticB)[0], 0),
    };
  }

  _act(obs, mask, deterministic) {
    if (!this.weights) {
      return { cmd: 0, moveXY: [0, 0], healMode: 0, validCmdMask: mask, logProb: 0, value: 0 };
    }
    const f = this._forward(obs);
    const cmdProbs = rlBrMaskedSoftmax(f.cmdLogits, mask);
    const cmd = deterministic ? rlBrArgmaxCat(cmdProbs) : rlBrSampleCat(cmdProbs);
    const cmdLp = Math.log(Math.max(1e-8, cmdProbs[cmd]));
    const moveXY = [0, 0];
    let moveLp = 0;
    for (let i = 0; i < RL_BROWSER_MOVE_DIM; i++) {
      const m = rlBrNum(f.moveMu[i], 0);
      const ls = rlBrClamp(rlBrNum(f.moveLogStd[i], -0.7), -2.5, -0.1);
      const std = Math.exp(ls);
      const sampled = deterministic ? m : (m + std * rlBrGauss());
      const clipped = rlBrClamp(sampled, -1, 1);
      moveXY[i] = clipped;
      if (cmd === 0) {
        const z = (clipped - m) / std;
        moveLp += -0.5 * z * z - ls - 0.5 * RL_BROWSER_LOG_2PI;
      }
    }
    const healProbs = rlBrMaskedSoftmax(f.healLogits, null);
    const healMode = deterministic ? rlBrArgmaxCat(healProbs) : rlBrSampleCat(healProbs);
    const healLp = Math.log(Math.max(1e-8, healProbs[healMode]));
    return { cmd, moveXY, healMode, validCmdMask: mask, logProb: cmdLp + moveLp + healLp, value: f.value };
  }

  _extractObs(activePlayer, sense, enemies, now) {
    const obs = new Array(RL_BROWSER_OBS_DIM).fill(0);
    const pos = sense?.pos || activePlayer?.pos;
    if (!pos) return obs;
    const inv = sense?.inventory || {};
    const hp = rlBrClamp(rlBrNum(sense?.health ?? sense?.hp, 100), 0, 100);
    const boost = rlBrClamp(rlBrNum(sense?.boost, 0), 0, 100);
    const g0 = sense?.guns?.[0] || null;
    const g1 = sense?.guns?.[1] || null;
    const g0Score = g0 && g0.usable ? rlBrNum(g0.score, 70) : 0;
    const g1Score = g1 && g1.usable ? rlBrNum(g1.score, 70) : 0;
    const bestGun = Math.max(g0Score, g1Score);
    const secondGun = Math.min(g0Score, g1Score);
    const activeAmmoRatio = sense?.activeGun?.usable
      ? rlBrClamp(sense.activeGun.ammo / Math.max(1, sense.activeGun.maxClip || 1), 0, 1)
      : 0;
    const totalReserve = (g0?.usable ? rlBrNum(g0.reserve, 0) : 0) + (g1?.usable ? rlBrNum(g1.reserve, 0) : 0);
    const healNorm = rlBrClamp((rlBrNum(inv.bandage, 0) * 15 + rlBrNum(inv.healthkit, 0) * 100) / 220, 0, 1);
    const boostNorm = rlBrClamp((rlBrNum(inv.soda, 0) * 25 + rlBrNum(inv.painkiller, 0) * 50) / 150, 0, 1);
    const myLayer = sense?.layer | 0;

    obs[0] = hp / 100;
    obs[1] = boost / 100;
    obs[2] = rlBrClamp(rlBrNum(sense?.helmetLevel, 0) / 3, 0, 1);
    obs[3] = rlBrClamp(rlBrNum(sense?.vestLevel, 0) / 3, 0, 1);
    obs[4] = rlBrClamp(rlBrNum(sense?.packLevel, 0) / 3, 0, 1);
    obs[5] = rlBrScopeScore(sense?.scope);
    obs[6] = rlBrClamp(bestGun / 200, 0, 1);
    obs[7] = rlBrClamp(secondGun / 200, 0, 1);
    obs[8] = activeAmmoRatio;
    obs[9] = rlBrClamp(totalReserve / 120, 0, 1);
    obs[10] = healNorm;
    obs[11] = boostNorm;
    obs[12] = hp < 85 && (rlBrNum(inv.bandage, 0) > 0 || rlBrNum(inv.healthkit, 0) > 0) ? 1 : 0;
    obs[13] = boost < 90 && (rlBrNum(inv.soda, 0) > 0 || rlBrNum(inv.painkiller, 0) > 0) ? 1 : 0;
    obs[14] = (myLayer & 1) === 1 ? 1 : 0;
    obs[15] = sense?.isHealing ? 1 : 0;

    // [16..27] Top-3 enemies
    const sortedE = Array.isArray(enemies) ? enemies.filter((e) => e && e.pos).sort((a, b) => (a.dist || 999) - (b.dist || 999)) : [];
    const eCount = Math.min(3, sortedE.length);
    for (let i = 0; i < eCount; i++) {
      const e = sortedE[i];
      const base = 16 + i * 4;
      const dx = e.pos.x - pos.x;
      const dy = e.pos.y - pos.y;
      const d = Math.hypot(dx, dy);
      obs[base] = 1;
      obs[base + 1] = rlBrClamp(dx / 60, -1, 1);
      obs[base + 2] = rlBrClamp(dy / 60, -1, 1);
      obs[base + 3] = rlBrClamp(d / 80, 0, 1);
    }
    if (sortedE[0]) {
      const e0 = sortedE[0];
      const blocked = !!(e0.sameLayer && typeof checkBulletObstacleIntersection === 'function' && checkBulletObstacleIntersection(pos, e0.pos, myLayer));
      obs[28] = rlBrClamp((e0.dist || 0) / 80, 0, 1);
      obs[29] = e0.sameLayer ? 1 : 0;
      obs[30] = blocked ? 0 : 1;
      obs[35] = 1;
    }
    obs[33] = now - this.lastDamagedAt < 2000 ? 1 : 0;
    obs[34] = now - this.lastDealtDmgAt < 2000 ? 1 : 0;

    // [36..41] Gas (unit vector direction to safe circle!)
    const gSt = rlBrGetGasState();
    const toSafeDx = gSt.safePos.x - pos.x;
    const toSafeDy = gSt.safePos.y - pos.y;
    const distSafe = Math.hypot(toSafeDx, toSafeDy);
    const inGas = gSt.mode !== 0 && Math.hypot(pos.x - gSt.curPos.x, pos.y - gSt.curPos.y) > gSt.curRad ? 1 : 0;
    const invSafe = distSafe > 1.0 ? (1.0 / distSafe) : 0;
    obs[36] = inGas;
    obs[37] = rlBrClamp((distSafe - gSt.safeRad) / 120, -1, 1);
    obs[38] = rlBrClamp(toSafeDx * invSafe, -1, 1);
    obs[39] = rlBrClamp(toSafeDy * invSafe, -1, 1);
    obs[40] = gSt.mode === 2 ? 1 : 0;
    obs[41] = 0.5;

    // [42..99] Candidates from buildRlV3Candidates
    const v3Cand = state.lastV3Candidates || null;
    if (v3Cand) {
      const lSlots = Array.isArray(v3Cand.lootSlots) ? v3Cand.lootSlots : [];
      for (let k = 0; k < 6; k++) {
        const s = lSlots[k];
        if (!s || !s.pos) continue;
        const b = 42 + k * 5;
        const dx = s.pos.x - pos.x;
        const dy = s.pos.y - pos.y;
        obs[b] = 1;
        obs[b + 1] = rlBrClamp(dx / 55, -1, 1);
        obs[b + 2] = rlBrClamp(dy / 55, -1, 1);
        obs[b + 3] = rlBrClamp(rlBrNum(s.dist, Math.hypot(dx, dy)) / 65, 0, 1);
        obs[b + 4] = rlBrClamp(rlBrNum(s.valueNorm, 0.5), 0, 1);
      }
      const bSlots = Array.isArray(v3Cand.breakSlots) ? v3Cand.breakSlots : [];
      for (let k = 0; k < 4; k++) {
        const s = bSlots[k];
        if (!s || !s.pos) continue;
        const b = 72 + k * 5;
        const dx = s.pos.x - pos.x;
        const dy = s.pos.y - pos.y;
        obs[b] = 1;
        obs[b + 1] = rlBrClamp(dx / 55, -1, 1);
        obs[b + 2] = rlBrClamp(dy / 55, -1, 1);
        obs[b + 3] = rlBrClamp(rlBrNum(s.dist, Math.hypot(dx, dy)) / 65, 0, 1);
        obs[b + 4] = rlBrClamp(rlBrNum(s.valueNorm, 0.5), 0, 1);
      }
      if (v3Cand.exitInfo && v3Cand.exitInfo.stop && v3Cand.exitInfo.stop.pos) {
        const ep = v3Cand.exitInfo.stop.pos;
        obs[92] = 1;
        obs[93] = rlBrClamp((ep.x - pos.x) / 55, -1, 1);
        obs[94] = rlBrClamp((ep.y - pos.y) / 55, -1, 1);
        obs[95] = rlBrClamp(Math.hypot(ep.x - pos.x, ep.y - pos.y) / 65, 0, 1);
      }
      if (v3Cand.teamInfo && v3Cand.teamInfo.stop && v3Cand.teamInfo.stop.pos) {
        const tp = v3Cand.teamInfo.stop.pos;
        obs[96] = 1;
        obs[97] = rlBrClamp((tp.x - pos.x) / 80, -1, 1);
        obs[98] = rlBrClamp((tp.y - pos.y) / 80, -1, 1);
        obs[99] = v3Cand.teamInfo.urgent ? 1 : 0.4;
      }
    }

    // [100..131] 16-ray World-frame Lidar
    for (let r = 0; r < RL_BROWSER_LIDAR_RAYS; r++) {
      const ang = (r / RL_BROWSER_LIDAR_RAYS) * Math.PI * 2;
      const endPt = { x: pos.x + Math.cos(ang) * RL_BROWSER_LIDAR_MAX, y: pos.y + Math.sin(ang) * RL_BROWSER_LIDAR_MAX };
      let hitFrac = 1.0;
      let isSolid = 0;
      try {
        if (typeof checkBulletObstacleIntersection === 'function') {
          const hit = checkBulletObstacleIntersection(pos, endPt, myLayer);
          if (hit && hit.pos) {
            hitFrac = rlBrClamp(Math.hypot(hit.pos.x - pos.x, hit.pos.y - pos.y) / RL_BROWSER_LIDAR_MAX, 0, 1);
            isSolid = 1;
          }
        }
      } catch (_) {}
      obs[100 + r * 2] = hitFrac;
      obs[100 + r * 2 + 1] = isSolid;
    }

    return obs;
  }

  _accumulateRewards(activePlayer, sense, enemies, now) {
    const pos = sense?.pos || activePlayer?.pos;
    if (!pos) return;
    const curHp = rlBrNum(sense?.health ?? sense?.hp, 100);
    const gSt = rlBrGetGasState();
    const inGas = gSt.mode !== 0 && Math.hypot(pos.x - gSt.curPos.x, pos.y - gSt.curPos.y) > gSt.curRad;
    const curBunker = ((sense?.layer | 0) & 1) === 1;

    this.posHistory.push({ ts: now, x: pos.x, y: pos.y });
    while (this.posHistory.length > 0 && now - this.posHistory[0].ts > 1400) this.posHistory.shift();

    const hpDelta = curHp - this.lastHp;
    if (hpDelta < -0.25) {
      const dt = -hpDelta;
      this.lastDamagedAt = now;
      this.pendingReward = (this.pendingReward || 0) - dt * (inGas ? 0.025 : 0.015);
    } else if (hpDelta > 2.0 && this.lastHp < 80) {
      this.pendingReward = (this.pendingReward || 0) + Math.min(0.4, hpDelta * 0.008);
    }
    this.lastHp = curHp;

    if (this.prevInBunker && !curBunker && inGas) {
      this.pendingReward = (this.pendingReward || 0) + 0.25;
    }
    this.prevInBunker = curBunker;
    this.inBunker = curBunker;

    // Potential-based safe-zone shaping
    if (gSt.mode !== 0 && gSt.safeRad > 0) {
      const outside = Math.max(0, Math.hypot(pos.x - gSt.safePos.x, pos.y - gSt.safePos.y) - gSt.safeRad);
      const shifted = this.lastOutsideSafeDist === null ||
        Math.hypot(gSt.safePos.x - this.lastSafeGasX, gSt.safePos.y - this.lastSafeGasY) > 0.5 ||
        Math.abs(gSt.safeRad - this.lastSafeGasRad) > 0.5;
      if (!shifted) {
        const d = this.lastOutsideSafeDist - outside;
        if (Math.abs(d) > 1e-4) {
          this.pendingReward = (this.pendingReward || 0) + rlBrClamp(d * 0.015, -0.35, 0.35);
        }
      }
      this.lastOutsideSafeDist = outside;
      this.lastSafeGasX = gSt.safePos.x;
      this.lastSafeGasY = gSt.safePos.y;
      this.lastSafeGasRad = gSt.safeRad;
    }

    const gearSum = rlBrNum(sense?.helmetLevel, 0) + rlBrNum(sense?.vestLevel, 0) + rlBrNum(sense?.packLevel, 0);
    if (gearSum > this.lastGearTierSum) {
      this.pendingReward = (this.pendingReward || 0) + (gearSum - this.lastGearTierSum) * 0.12;
      this.lastGearTierSum = gearSum;
    }
    const g0 = sense?.guns?.[0]?.score || 0;
    const g1 = sense?.guns?.[1]?.score || 0;
    const gunSum = g0 + g1;
    if (gunSum > this.lastGunScoreSum + 4) {
      const delta = gunSum - this.lastGunScoreSum;
      this.pendingReward = (this.pendingReward || 0) + rlBrClamp(delta * 0.004, 0.05, 0.60);
      this.lastGunScoreSum = gunSum;
    }
  }

  flush(force = false) {
    if (!this.train) return;
    if (!force && this.transitionQueue.length < 16) return;
    if (this.transitionQueue.length === 0) return;
    const batch = this.transitionQueue.splice(0, this.transitionQueue.length);
    this._emitBridge({ type: 'batch', botId: this.botId, transitions: batch });
  }

  beforeTick(activePlayer, sense, enemies, now) {
    if (!this.enabled || !config.allAutomatic) {
      setRlCommanderEnabled(false);
      return;
    }
    if (this.bcRecord) {
      setRlCommanderEnabled(false);
      return;
    }

    this._accumulateRewards(activePlayer, sense, enemies, now);

    const hasThreat = Array.isArray(enemies) && enemies.some((e) => e && (e.dist || 999) <= 55);
    const intervalMs = hasThreat ? 250 : 450;
    if (now - this.lastDecisionAt >= intervalMs) {
      const obs = this._extractObs(activePlayer, sense, enemies, now);
      const mask = rlBrBuildMask(obs);

      if (this.train && this.prevObs !== null) {
        const sr = rlBrClamp(this.pendingReward || 0, -3.5, 5.5);
        this.episodeReward += sr;
        this.episodeSteps += 1;
        this.transitionQueue.push({
          botId: this.botId,
          policyVersion: this.prevPolicyVersion,
          obs: this.prevObs,
          validCmdMask: this.prevValidMask,
          cmd: this.prevCmd,
          moveXY: this.prevMoveXY,
          healMode: this.prevHealMode,
          logProb: this.prevLogProb,
          value: this.prevValue,
          reward: sr,
          done: false,
          nextObs: obs,
        });
        this.flush(false);
      }
      this.pendingReward = 0;

      const out = this._act(obs, mask, !this.train);
      this.prevObs = obs;
      this.prevValidMask = out.validCmdMask;
      this.prevCmd = out.cmd;
      this.prevMoveXY = out.moveXY;
      this.prevHealMode = out.healMode;
      this.prevLogProb = out.logProb;
      this.prevValue = out.value;
      this.prevPolicyVersion = this.version | 0;

      let tid = 0;
      const v3Cand = state.lastV3Candidates || null;
      if (v3Cand) {
        if (out.cmd >= 1 && out.cmd <= 6 && v3Cand.lootSlots?.[out.cmd - 1]) {
          tid = v3Cand.lootSlots[out.cmd - 1].id || 0;
        } else if (out.cmd >= 7 && out.cmd <= 10 && v3Cand.breakSlots?.[out.cmd - 7]) {
          tid = v3Cand.breakSlots[out.cmd - 7].id || 0;
        }
      }

      this.currentCmdObj = {
        cmd: out.cmd,
        moveDx: out.moveXY[0],
        moveDy: out.moveXY[1],
        healMode: out.healMode,
        targetEntityId: tid,
      };
      this.lastDecisionAt = now;
    }

    applyRlV3Command(this.currentCmdObj);

    if (now - this.lastTelemetryAt >= 450) {
      this.lastTelemetryAt = now;
      this._emitBridge({ type: 'telemetry', data: this.getStatus(activePlayer, sense) });
    }
  }

  onMatchEnded() {
    if (this.train && this.prevObs !== null && !this.terminalSent) {
      this.terminalSent = true;
      const sr = rlBrClamp(this.pendingReward || 0, -3.5, 5.5) - 2.0;
      this.episodeReward += sr;
      this.transitionQueue.push({
        botId: this.botId,
        policyVersion: this.prevPolicyVersion,
        obs: this.prevObs,
        validCmdMask: this.prevValidMask,
        cmd: this.prevCmd,
        moveXY: this.prevMoveXY,
        healMode: this.prevHealMode,
        logProb: this.prevLogProb,
        value: this.prevValue,
        reward: sr,
        done: true,
        nextObs: this.prevObs,
      });
      this.flush(true);
    }
    this.resetEpisode();
  }

  getStatus(activePlayer, sense) {
    const c = this.currentCmdObj || { cmd: 0, moveDx: 0, moveDy: 0, healMode: 0 };
    const gp = state.allAutoGoalPos;
    const pos = sense?.pos || activePlayer?.pos;
    return {
      playerId: activePlayer?.__id || 0,
      name: this.botName,
      botType: 'RL V3',
      policyVersion: this.version,
      mode: state.allAutoModeLabel || 'IDLE',
      goal: state.allAutoGoalLabel || '',
      goalPos: gp && typeof gp.x === 'number' && typeof gp.y === 'number'
        ? { x: Number(gp.x.toFixed(1)), y: Number(gp.y.toFixed(1)) }
        : null,
      pos: pos ? { x: Math.round(pos.x), y: Math.round(pos.y) } : null,
      hp: sense && typeof (sense.health ?? sense.hp) === 'number' ? Math.round(sense.health ?? sense.hp) : null,
      kills: 0,
      weapon: sense?.activeGun?.type || 'fists',
      rlActive: !!this.enabled,
      rlVersion: this.version,
      rlReward: Number((this.episodeReward || 0).toFixed(2)),
      rlV3: {
        active: !!this.enabled,
        cmd: c.cmd | 0,
        cmdName: RL_BROWSER_CMD_NAMES[c.cmd | 0] || 'MOVE',
        moveDx: Number((c.moveDx || 0).toFixed(2)),
        moveDy: Number((c.moveDy || 0).toFixed(2)),
        healMode: c.healMode | 0,
        healName: RL_BROWSER_HEAL_NAMES[c.healMode | 0] || 'AUTO',
        inBunker: !!this.inBunker,
      },
      source: 'browser-rl',
    };
  }
}

const rlBrowser = new RlBrowserController();
window.__SURVEV_RL_SET_WEIGHTS__ = (w) => rlBrowser.setWeights(w);
window.__SURVEV_RL_CONFIGURE__ = (cfg) => rlBrowser.configure(cfg);
window.__SURVEV_RL_GET_STATUS__ = () => rlBrowser.getStatus(getActivePlayer(), state.lastSense);
"""


def main():
    if not os.path.isfile(SRC_BUNDLE):
        print(f"ERROR: Missing source bundle {SRC_BUNDLE}", file=sys.stderr)
        sys.exit(1)
    with open(SRC_BUNDLE, "r", encoding="utf-8") as f:
        code = f.read()

    # Apply the exact same anti-jitter, RL V3, and shared 1:1 physics patches as the Node.js factory
    code = patch_anti_jitter_module("src/ai/priorityMatrix.js", code)
    code = patch_rl_v3_modules("src/ai/brain.js", code)
    code = patch_rl_v3_modules("src/ai/movementController.js", code)
    code = patch_rl_v3_modules("src/ai/actionController.js", code)
    code = patch_rl_v3_modules("src/loot/autoLoot.js", code)
    code = patch_shared_physics_and_actuators("bundle", code, enable_potato=True)

    # Inject shared physics contract + RL browser engine right before tick()
    physics_contract_js = load_physics_contract_js(strip_module_syntax)
    anchor_fn = "function updateAllAutomaticTargeting(sense, enemies, now = performance.now()) {"
    assert anchor_fn in code, "Missing updateAllAutomaticTargeting anchor in survev_aim_assist.js"
    code = code.replace(anchor_fn, physics_contract_js + "\n" + RL_BROWSER_ENGINE_JS + "\n" + anchor_fn, 1)

    # Hook beforeTick inside the main browser tick() loop
    tick_call = "  // 4. All-Automatic AI Bot (Navigation + Priority Matrix + Action Planning)\n  updateAllAutomaticTargeting(sense, enemies, now);"
    assert tick_call in code, "Missing main tick() updateAllAutomaticTargeting call"
    tick_new = (
        "  // 4. All-Automatic AI Bot + RL Commander V3\n"
        "  try { rlBrowser.beforeTick(activePlayer, sense, enemies, now); } catch (_) {}\n"
        "  updateAllAutomaticTargeting(sense, enemies, now);"
    )
    code = code.replace(tick_call, tick_new, 1)

    # Hook death / match transitions cleanly
    death_anchor = "      resetAllMatchState();\n      lastPlayerId = null;\n      lastPlayerRef = null;"
    if death_anchor in code:
        code = code.replace(
            death_anchor,
            "      try { rlBrowser.onMatchEnded(); } catch (_) {}\n" + death_anchor,
            1,
        )

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(code)

    print(f"Wrote {OUT_PATH} ({len(code.encode('utf-8'))} bytes)")


if __name__ == "__main__":
    main()
