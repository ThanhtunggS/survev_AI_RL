// Pure-JS Hierarchical RL V3 Policy (OBS=132 -> Hybrid CMD(13) + MOVE(2) + HEAL(3) + CRITIC(1)),
// Contextual Action Masking, Behavior Cloning Teacher Recorder, Dense+Tactical Reward Tracker.
// Zero external dependencies (Node.js built-ins only).

import fs from "fs";
import http from "http";
import https from "https";
import path from "path";
import { fileURLToPath } from "url";
import { collider, math, sameLayer } from "../geom.mjs";
import { LOOT_ITEM_TYPES } from "../defsData.mjs";

const clamp = math.clamp;
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const DEFAULT_RL_POLICY_PATH = path.resolve(__dirname, "..", "models", "policy_weights.json");
export const RL_SCHEMA_VERSION = 3;
export const RL_OBS_DIM = 132;
export const RL_CMD_DIM = 13;
export const RL_MOVE_DIM = 2;
export const RL_HEAL_DIM = 3;

export const RL_CMD_NAMES = [
    "MOVE",
    "LOOT_0",
    "LOOT_1",
    "LOOT_2",
    "LOOT_3",
    "LOOT_4",
    "LOOT_5",
    "BREAK_0",
    "BREAK_1",
    "BREAK_2",
    "BREAK_3",
    "EXIT",
    "TEAM",
];

export const RL_HEAL_NAMES = ["AUTO", "HEAL", "NO_HEAL"];

const LOG_2PI = Math.log(2 * Math.PI);
const LIDAR_RAYS = 16;
const LIDAR_MAX_RANGE = 24.0;

const GUN_TIER_FALLBACK = {
    awc: 200, awc_winter: 200, sv98: 197, sv98_winter: 197, barrett: 195, pkp: 193,
    usas: 192, potato_lmg: 191, spas16: 190, scarssr: 189, m249: 187, saiga: 186,
    mosin: 185, spas12: 182, m1014: 180, potato_smg: 178,
    garand: 176, blr: 174, m870: 172, mp220: 170, scout_elite: 169, ash12: 168,
    vector: 166, m4a1: 165, svd: 164, svd_winter: 164, model94: 163, vector45: 162,
    deagle_dual: 160,
    scorpion: 158, an94: 156, qbb97: 154, l86: 152, scar: 150, mk12: 148,
    mkg45: 146, bar: 144, p30l_dual: 142, potato_cannon: 140, m39: 138,
    grozas: 134, vss: 126, imbel: 122, hk416: 120, ak47: 116, deagle: 112,
    sw500: 108, groza: 106, famas: 102,
    dp28: 92, ots38_dual: 90, glock_dual: 88, m1a1: 86, p30l: 82,
    mac10: 74, m93r_dual: 72, mp5: 68, ump9: 64,
};

function sanitizeNum(v, fallback = 0) {
    return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

function linearVec(x, w, b) {
    const outDim = b.length;
    const inDim = x.length;
    const out = new Float64Array(outDim);
    for (let i = 0; i < outDim; i++) {
        const row = w[i];
        let sum = b[i];
        for (let j = 0; j < inDim; j++) {
            sum += row[j] * x[j];
        }
        out[i] = sum;
    }
    return out;
}

function layerNormTanh(x, gamma, beta, eps = 1e-5) {
    const n = x.length;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[i];
    mean /= n;

    let variance = 0;
    for (let i = 0; i < n; i++) {
        const d = x[i] - mean;
        variance += d * d;
    }
    variance /= n;

    const invStd = 1.0 / Math.sqrt(variance + eps);
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
        const normed = (x[i] - mean) * invStd;
        out[i] = Math.tanh(normed * gamma[i] + beta[i]);
    }
    return out;
}

function maskedSoftmax(logits, mask = null) {
    const n = logits.length;
    let maxVal = -Infinity;
    for (let i = 0; i < n; i++) {
        if (mask && mask[i] <= 0.5) continue;
        if (logits[i] > maxVal) maxVal = logits[i];
    }
    if (!Number.isFinite(maxVal)) {
        const out = new Array(n).fill(0);
        out[0] = 1.0;
        return out;
    }
    const probs = new Array(n);
    let sum = 0;
    for (let i = 0; i < n; i++) {
        if (mask && mask[i] <= 0.5) {
            probs[i] = 0;
        } else {
            const p = Math.exp(logits[i] - maxVal);
            probs[i] = p;
            sum += p;
        }
    }
    if (sum <= 0) {
        probs.fill(0);
        probs[0] = 1.0;
        return probs;
    }
    for (let i = 0; i < n; i++) probs[i] /= sum;
    return probs;
}

function sampleCategorical(probs) {
    let r = Math.random();
    let bestIdx = 0;
    let bestP = -1;
    for (let i = 0; i < probs.length; i++) {
        if (probs[i] > bestP) {
            bestP = probs[i];
            bestIdx = i;
        }
        r -= probs[i];
        if (r <= 0 && probs[i] > 0) return i;
    }
    return bestIdx;
}

function argmaxCategorical(probs) {
    let bestIdx = 0;
    let bestP = -Infinity;
    for (let i = 0; i < probs.length; i++) {
        if (probs[i] > bestP) {
            bestP = probs[i];
            bestIdx = i;
        }
    }
    return bestIdx;
}

function gaussianNoise() {
    let u1 = 0;
    while (u1 <= 1e-12) u1 = Math.random();
    const u2 = Math.random();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function parseGearLv(str) {
    if (!str) return 0;
    const m = /0?([1-4])/.exec(String(str));
    return m ? parseInt(m[1], 10) : 0;
}

function scoreScope(sc) {
    switch (sc) {
        case "15xscope": return 4;
        case "8xscope": return 3;
        case "4xscope": return 2;
        case "2xscope": return 1;
        default: return 0;
    }
}

export function buildValidCmdMask(obs) {
    const mask = new Array(RL_CMD_DIM).fill(0.0);
    mask[0] = 1.0; // MOVE always valid
    if (!obs || obs.length < RL_OBS_DIM) return mask;
    for (let k = 0; k < 6; k++) {
        mask[1 + k] = obs[42 + k * 5] > 0.5 ? 1.0 : 0.0;
    }
    for (let k = 0; k < 4; k++) {
        mask[7 + k] = obs[72 + k * 5] > 0.5 ? 1.0 : 0.0;
    }
    mask[11] = obs[92] > 0.5 ? 1.0 : 0.0; // EXIT
    mask[12] = obs[96] > 0.5 ? 1.0 : 0.0; // TEAM
    return mask;
}

export class RlPolicyModel {
    constructor(opts = {}) {
        this.policyPath = opts.policyPath || DEFAULT_RL_POLICY_PATH;
        this.reloadIntervalMs = opts.reloadIntervalMs || 2000;
        this.lastCheckAt = 0;
        this.lastMtimeMs = 0;
        this.weights = null;
        this.version = 0;
        this.loadFromDisk(true);
    }

    _validateWeights(w) {
        if (!w || typeof w !== "object") return false;
        if (w.schemaVersion !== RL_SCHEMA_VERSION || w.obsDim !== RL_OBS_DIM || w.cmdDim !== RL_CMD_DIM) {
            return false;
        }
        if (!Array.isArray(w.obsMean) || w.obsMean.length !== RL_OBS_DIM) return false;
        if (!Array.isArray(w.obsStd) || w.obsStd.length !== RL_OBS_DIM) return false;
        if (!Array.isArray(w.fc1W) || !Array.isArray(w.fc1B) || !Array.isArray(w.ln1W) || !Array.isArray(w.ln1B)) return false;
        if (!Array.isArray(w.fc2W) || !Array.isArray(w.fc2B) || !Array.isArray(w.ln2W) || !Array.isArray(w.ln2B)) return false;
        if (!Array.isArray(w.cmdW) || !Array.isArray(w.cmdB) || w.cmdB.length !== RL_CMD_DIM) return false;
        if (!Array.isArray(w.moveW) || !Array.isArray(w.moveB) || w.moveB.length !== RL_MOVE_DIM) return false;
        if (!Array.isArray(w.moveLogStd) || w.moveLogStd.length !== RL_MOVE_DIM) return false;
        if (!Array.isArray(w.healW) || !Array.isArray(w.healB) || w.healB.length !== RL_HEAL_DIM) return false;
        if (!Array.isArray(w.criticW) || !Array.isArray(w.criticB)) return false;
        return true;
    }

    loadFromDisk(force = false) {
        const now = Date.now();
        if (!force && now - this.lastCheckAt < this.reloadIntervalMs) {
            return false;
        }
        this.lastCheckAt = now;
        try {
            if (!fs.existsSync(this.policyPath)) {
                return false;
            }
            const stat = fs.statSync(this.policyPath);
            if (!force && stat.mtimeMs <= this.lastMtimeMs) {
                return false;
            }
            const raw = fs.readFileSync(this.policyPath, "utf8");
            const parsed = JSON.parse(raw);
            if (!this._validateWeights(parsed)) {
                return false;
            }
            this.weights = parsed;
            this.version = parsed.version || 0;
            this.lastMtimeMs = stat.mtimeMs;
            return true;
        } catch (_) {
            return false;
        }
    }

    maybeReload() {
        return this.loadFromDisk(false);
    }

    normalizeObs(obs) {
        const w = this.weights;
        const out = new Float64Array(RL_OBS_DIM);
        if (!w) {
            for (let i = 0; i < RL_OBS_DIM; i++) out[i] = sanitizeNum(obs[i], 0);
            return out;
        }
        const mean = w.obsMean;
        const std = w.obsStd;
        for (let i = 0; i < RL_OBS_DIM; i++) {
            const val = sanitizeNum(obs[i], 0);
            const s = Math.max(1e-3, sanitizeNum(std[i], 1));
            out[i] = clamp((val - sanitizeNum(mean[i], 0)) / s, -5.0, 5.0);
        }
        return out;
    }

    forward(obs) {
        const w = this.weights;
        if (!w) {
            return {
                cmdLogits: new Array(RL_CMD_DIM).fill(0),
                moveMu: new Array(RL_MOVE_DIM).fill(0),
                moveLogStd: new Array(RL_MOVE_DIM).fill(-0.7),
                healLogits: new Array(RL_HEAL_DIM).fill(0),
                value: 0,
            };
        }
        const x = this.normalizeObs(obs);
        const h1Pre = linearVec(x, w.fc1W, w.fc1B);
        const h1 = layerNormTanh(h1Pre, w.ln1W, w.ln1B, 1e-5);
        const h2Pre = linearVec(h1, w.fc2W, w.fc2B);
        const h2 = layerNormTanh(h2Pre, w.ln2W, w.ln2B, 1e-5);
        const cmdLogits = Array.from(linearVec(h2, w.cmdW, w.cmdB));
        const moveMu = Array.from(linearVec(h2, w.moveW, w.moveB));
        const healLogits = Array.from(linearVec(h2, w.healW, w.healB));
        const valVec = linearVec(h2, w.criticW, w.criticB);
        return {
            cmdLogits,
            moveMu,
            moveLogStd: w.moveLogStd.slice(0, RL_MOVE_DIM),
            healLogits,
            value: sanitizeNum(valVec[0], 0),
        };
    }

    act(obs, validCmdMask = null, deterministic = false) {
        const mask = validCmdMask || buildValidCmdMask(obs);
        if (!this.weights) {
            const moveXY = [0.0, 0.0];
            return {
                cmd: 0,
                moveXY,
                healMode: 0,
                validCmdMask: mask,
                logProb: 0.0,
                value: 0.0,
            };
        }

        const { cmdLogits, moveMu, moveLogStd, healLogits, value } = this.forward(obs);

        const cmdProbs = maskedSoftmax(cmdLogits, mask);
        const cmd = deterministic ? argmaxCategorical(cmdProbs) : sampleCategorical(cmdProbs);
        const cmdLogProb = Math.log(Math.max(1e-8, cmdProbs[cmd]));

        const moveXY = new Array(RL_MOVE_DIM);
        let moveLogProb = 0.0;
        for (let i = 0; i < RL_MOVE_DIM; i++) {
            const m = sanitizeNum(moveMu[i], 0);
            const ls = clamp(sanitizeNum(moveLogStd[i], -0.7), -2.5, -0.1);
            const std = Math.exp(ls);
            const sampled = deterministic ? m : (m + std * gaussianNoise());
            const clipped = clamp(sampled, -1.0, 1.0);
            moveXY[i] = clipped;
            if (cmd === 0) {
                const z = (clipped - m) / std;
                moveLogProb += -0.5 * z * z - ls - 0.5 * LOG_2PI;
            }
        }

        const healProbs = maskedSoftmax(healLogits, null);
        const healMode = deterministic ? argmaxCategorical(healProbs) : sampleCategorical(healProbs);
        const healLogProb = Math.log(Math.max(1e-8, healProbs[healMode]));

        return {
            cmd,
            moveXY,
            healMode,
            validCmdMask: mask,
            logProb: cmdLogProb + moveLogProb + healLogProb,
            value,
        };
    }
}

export function extractRlV3Observation(world, brain, tracker, now) {
    const obs = new Array(RL_OBS_DIM).fill(0);
    const self = world && world.getSelf ? world.getSelf() : null;
    if (!self || !self.pos) return obs;

    const sense = brain && brain.state ? brain.state.lastSense : null;
    const inv = self.inventory || {};
    const hp = sanitizeNum(self.health, 100);
    const boost = sanitizeNum(self.boost, 0);
    const helmetLv = sense ? sense.helmetLevel : parseGearLv(self.helmet);
    const vestLv = sense ? sense.vestLevel : parseGearLv(self.chest);
    const packLv = sense ? sense.packLevel : parseGearLv(self.backpack);
    const scopeLv = scoreScope(sense ? sense.scope : self.scope);

    const g0 = sense && sense.guns && sense.guns[0] ? sense.guns[0] : null;
    const g1 = sense && sense.guns && sense.guns[1] ? sense.guns[1] : null;
    const g0Score = g0 && g0.usable ? (g0.score || GUN_TIER_FALLBACK[g0.type] || 70) : 0;
    const g1Score = g1 && g1.usable ? (g1.score || GUN_TIER_FALLBACK[g1.type] || 70) : 0;
    const bestGun = Math.max(g0Score, g1Score);
    const secondGun = Math.min(g0Score, g1Score);

    let activeAmmoRatio = 0;
    let totalReserve = 0;
    if (sense && sense.activeGun && sense.activeGun.usable) {
        activeAmmoRatio = clamp(sense.activeGun.ammo / Math.max(1, sense.activeGun.maxClip || 1), 0, 1);
    } else if (g0 && g0.usable) {
        activeAmmoRatio = clamp(g0.ammo / Math.max(1, g0.maxClip || 1), 0, 1);
    }
    if (sense && sense.guns) {
        for (let i = 0; i < 2; i++) {
            const g = sense.guns[i];
            if (g && g.usable) totalReserve += sanitizeNum(g.reserve, 0);
        }
    }

    const totalHealNorm = clamp(
        (sanitizeNum(inv.bandage, 0) * 15 + sanitizeNum(inv.healthkit, 0) * 100) / 220,
        0,
        1,
    );
    const totalBoostNorm = clamp(
        (sanitizeNum(inv.soda, 0) * 25 + sanitizeNum(inv.painkiller, 0) * 50) / 150,
        0,
        1,
    );

    // [0..15] Self & Combat Readiness
    obs[0] = clamp(hp / 100, 0, 1);
    obs[1] = clamp(boost / 100, 0, 1);
    obs[2] = clamp(helmetLv / 4, 0, 1);
    obs[3] = clamp(vestLv / 4, 0, 1);
    obs[4] = clamp(packLv / 4, 0, 1);
    obs[5] = clamp(scopeLv / 4, 0, 1);
    obs[6] = clamp(bestGun / 200, 0, 1);
    obs[7] = clamp(secondGun / 200, 0, 1);
    obs[8] = activeAmmoRatio;
    obs[9] = clamp(totalReserve / 180, 0, 1);
    obs[10] = totalHealNorm;
    obs[11] = totalBoostNorm;
    obs[12] = sense && sense.isHealing ? 1 : 0;
    obs[13] = sense && sense.isReloading ? 1 : 0;
    obs[14] = g0 && g0.usable ? 1 : 0;
    obs[15] = g1 && g1.usable ? 1 : 0;

    // [16..35] Top-3 Enemies + Immediate Threat Context
    const liveEnemies = world.getEnemies ? world.getEnemies() : [];
    const ghosts = typeof world.getGhostEnemies === "function" ? world.getGhostEnemies(now) : [];
    const brainEnemies = (brain && brain.state && Array.isArray(brain.state.enemies)) ? brain.state.enemies : null;

    const candidates = [];
    const seenIds = new Set();
    if (brainEnemies) {
        for (let i = 0; i < brainEnemies.length; i++) {
            const e = brainEnemies[i];
            if (!e || !e.pos || e.isDowned) continue;
            seenIds.add(e.id);
            candidates.push({
                pos: e.pos,
                dist: sanitizeNum(e.dist, Math.hypot(e.pos.x - self.pos.x, e.pos.y - self.pos.y)),
                sameFloor: !!e.sameLayer,
                isGhost: !!e.isGhost,
                estHp: typeof e.estHpRemaining === "number" ? e.estHpRemaining : clamp(100 - (e.damageDealt || 0), 5, 100),
                dir: e.player && e.player.dir ? e.player.dir : null,
                actionType: e.actionType || 0,
            });
        }
    }
    for (let i = 0; i < liveEnemies.length; i++) {
        const e = liveEnemies[i];
        if (!e || !e.pos || e.downed || seenIds.has(e.__id)) continue;
        seenIds.add(e.__id);
        candidates.push({
            pos: e.pos,
            dist: Math.hypot(e.pos.x - self.pos.x, e.pos.y - self.pos.y),
            sameFloor: sameLayer(self.layer || 0, e.layer || 0),
            isGhost: false,
            estHp: 100,
            dir: e.dir || null,
            actionType: e.actionType || 0,
        });
    }
    for (let i = 0; i < ghosts.length; i++) {
        const g = ghosts[i];
        if (!g || !g.pos || g.downed || seenIds.has(g.__id)) continue;
        seenIds.add(g.__id);
        candidates.push({
            pos: g.pos,
            dist: Math.hypot(g.pos.x - self.pos.x, g.pos.y - self.pos.y),
            sameFloor: sameLayer(self.layer || 0, g.layer || 0),
            isGhost: true,
            estHp: 100,
            dir: g.dir || null,
            actionType: g.actionType || 0,
        });
    }

    candidates.sort((a, b) => {
        if (a.sameFloor !== b.sameFloor) return a.sameFloor ? -1 : 1;
        return a.dist - b.dist;
    });

    const maxEnemyRange = 70.0;
    let sameFloorCount = 0;
    let primarySameFloorThreat = null;
    for (let i = 0; i < candidates.length; i++) {
        if (candidates[i].sameFloor && candidates[i].dist <= 65) {
            sameFloorCount += 1;
            if (!primarySameFloorThreat) primarySameFloorThreat = candidates[i];
        }
    }

    for (let k = 0; k < 3; k++) {
        const e = candidates[k];
        const base = 16 + k * 4;
        if (e && e.dist <= maxEnemyRange) {
            obs[base] = 1;
            obs[base + 1] = clamp((e.pos.x - self.pos.x) / maxEnemyRange, -1, 1);
            obs[base + 2] = clamp((e.pos.y - self.pos.y) / maxEnemyRange, -1, 1);
            obs[base + 3] = clamp(e.estHp / 100, 0, 1);
        }
    }

    const hasObsCheck = typeof world.hasSolidObstacleBetween === "function";
    const hasCombatThreat = !!(primarySameFloorThreat && primarySameFloorThreat.dist <= 55);
    obs[28] = clamp(sameFloorCount / 4, 0, 1);
    obs[29] = clamp(ghosts.length / 3, 0, 1);
    if (hasCombatThreat) {
        const selfExposed = !(hasObsCheck && world.hasSolidObstacleBetween(self.pos, primarySameFloorThreat.pos, self.layer || 0, true));
        const dxToSelf = self.pos.x - primarySameFloorThreat.pos.x;
        const dyToSelf = self.pos.y - primarySameFloorThreat.pos.y;
        const dLen = Math.hypot(dxToSelf, dyToSelf) || 1;
        const aimDot = ((primarySameFloorThreat.dir?.x || 0) * (dxToSelf / dLen)) +
            ((primarySameFloorThreat.dir?.y || 0) * (dyToSelf / dLen));
        const busyAct = (primarySameFloorThreat.actionType === 1 || primarySameFloorThreat.actionType === 2 || primarySameFloorThreat.actionType === 3) ? 1 : 0;
        obs[30] = selfExposed ? 1 : 0;
        obs[31] = clamp(aimDot, -1, 1);
        obs[32] = busyAct;
    }
    obs[33] = tracker && (now - tracker.lastDamagedAt < 2000) ? 1 : 0;
    obs[34] = tracker && (now - tracker.lastDealtDmgAt < 2000) ? 1 : 0;
    obs[35] = hasCombatThreat ? 1 : 0;

    // [36..41] Gas & Match phase
    const curGas = world.getCurrentGasCircle();
    const safeGas = world.getSafeGasCircle();
    const toSafeDx = safeGas.pos.x - self.pos.x;
    const toSafeDy = safeGas.pos.y - self.pos.y;
    const distFromSafe = Math.hypot(toSafeDx, toSafeDy);
    const distToSafeEdge = distFromSafe - safeGas.rad;
    const inGas = world.gas.mode !== 0 && (Math.hypot(self.pos.x - curGas.pos.x, self.pos.y - curGas.pos.y) > curGas.rad) ? 1 : 0;
    const safeInv = distFromSafe > 1.0 ? (1.0 / distFromSafe) : 0.0;
    obs[36] = inGas;
    obs[37] = clamp(distToSafeEdge / 120, -1, 1);
    obs[38] = clamp(toSafeDx * safeInv, -1, 1);
    obs[39] = clamp(toSafeDy * safeInv, -1, 1);
    obs[40] = world.gas.mode === 2 ? 1 : 0;
    obs[41] = world.aliveCount > 0 ? clamp(world.aliveCount / 40, 0, 1) : 0.5;

    // [42..99] Pointer Candidates (Top-6 Loot, Top-4 Break, Exit, Team)
    const v3Cand = brain && typeof brain.getRlV3Candidates === "function"
        ? brain.getRlV3Candidates()
        : (brain && brain.state ? brain.state.lastV3Candidates : null);

    if (v3Cand) {
        const lSlots = Array.isArray(v3Cand.lootSlots) ? v3Cand.lootSlots : [];
        for (let k = 0; k < 6; k++) {
            const s = lSlots[k];
            const b = 42 + k * 5;
            if (s) {
                obs[b] = 1;
                obs[b + 1] = clamp(s.dx, -1, 1);
                obs[b + 2] = clamp(s.dy, -1, 1);
                obs[b + 3] = clamp(s.scoreNorm, 0, 1);
                obs[b + 4] = s.blocked ? 1 : 0;
            }
        }
        const bSlots = Array.isArray(v3Cand.breakSlots) ? v3Cand.breakSlots : [];
        for (let k = 0; k < 4; k++) {
            const s = bSlots[k];
            const b = 72 + k * 5;
            if (s) {
                obs[b] = 1;
                obs[b + 1] = clamp(s.dx, -1, 1);
                obs[b + 2] = clamp(s.dy, -1, 1);
                obs[b + 3] = clamp(s.valueNorm, 0, 1);
                obs[b + 4] = s.blocked ? 1 : 0;
            }
        }
        if (v3Cand.exitInfo) {
            obs[92] = v3Cand.exitInfo.hasExit ? 1 : 0;
            obs[93] = clamp(v3Cand.exitInfo.dx || 0, -1, 1);
            obs[94] = clamp(v3Cand.exitInfo.dy || 0, -1, 1);
            obs[95] = v3Cand.exitInfo.inBunkerOrBuilding ? 1 : (((self.layer || 0) & 1) === 1 ? 1 : 0);
        }
        if (v3Cand.teamInfo) {
            obs[96] = v3Cand.teamInfo.hasTeam ? 1 : 0;
            obs[97] = clamp(v3Cand.teamInfo.dx || 0, -1, 1);
            obs[98] = clamp(v3Cand.teamInfo.dy || 0, -1, 1);
            obs[99] = v3Cand.teamInfo.isRevive ? 1 : 0;
        }
    } else if (((self.layer || 0) & 1) === 1) {
        obs[95] = 1;
    }

    // [100..131] 16-Ray 360-deg World-Frame Spatial Lidar + Cover Shadow Flags
    const nearbySolidObs = [];
    for (let i = 0; i < world.obstacles.length; i++) {
        const o = world.obstacles[i];
        if (!o || !o.active || o.dead || !o.pos || !sameLayer(o.layer || 0, self.layer || 0)) continue;
        const d = Math.hypot(o.pos.x - self.pos.x, o.pos.y - self.pos.y);
        if (d <= LIDAR_MAX_RANGE + 8 && o.collidable && !o.isBush && !o.isSkin && !(o.isDoor && o.door && o.door.open) && o.collider) {
            nearbySolidObs.push(o);
        }
    }

    for (let k = 0; k < LIDAR_RAYS; k++) {
        const ang = (k * 2 * Math.PI) / LIDAR_RAYS;
        const cosA = Math.cos(ang);
        const sinA = Math.sin(ang);
        const rayEnd = {
            x: self.pos.x + cosA * LIDAR_MAX_RANGE,
            y: self.pos.y + sinA * LIDAR_MAX_RANGE,
        };
        let minDist = LIDAR_MAX_RANGE;
        for (let j = 0; j < nearbySolidObs.length; j++) {
            const hit = collider.intersectSegment(nearbySolidObs[j].collider, self.pos, rayEnd);
            if (hit && hit.point) {
                const hd = Math.hypot(hit.point.x - self.pos.x, hit.point.y - self.pos.y);
                if (hd < minDist) minDist = hd;
            }
        }
        obs[100 + k] = clamp(minDist / LIDAR_MAX_RANGE, 0, 1);

        let coverShadow = 0;
        if (hasCombatThreat && hasObsCheck && minDist >= 2.2) {
            const probeDist = Math.min(6.0, Math.max(1.5, minDist - 1.3));
            const pProbe = {
                x: self.pos.x + cosA * probeDist,
                y: self.pos.y + sinA * probeDist,
            };
            if (world.hasSolidObstacleBetween(pProbe, primarySameFloorThreat.pos, self.layer || 0, true)) {
                coverShadow = 1;
            }
        }
        obs[116 + k] = coverShadow;
    }

    return obs;
}

function mapTeacherActionToV3(world, brain, obs, mask) {
    const self = world.getSelf();
    const sense = brain?.state?.lastSense || null;
    const stop = brain?.state?.lastTeacherMoveOrder?.activeStop || null;
    const v3Cand = brain && typeof brain.getRlV3Candidates === "function"
        ? brain.getRlV3Candidates()
        : (brain?.state?.lastV3Candidates || null);

    let healMode = 0;
    if (sense && sense.isHealing) {
        healMode = 1;
    }

    let cmd = 0;
    let moveXY = [0.0, 0.0];

    if (stop && v3Cand) {
        if (stop.kind === "loot" && stop.lootRef) {
            const idx = (v3Cand.lootSlots || []).findIndex((s) => s.id === stop.lootRef.__id || s.key === stop.key);
            if (idx >= 0 && idx < 6 && mask[1 + idx] > 0.5) {
                cmd = 1 + idx;
            }
        } else if ((stop.kind === "container" || stop.kind === "puzzle" || stop.kind === "airdrop_unlock") && stop.obsRef) {
            const idx = (v3Cand.breakSlots || []).findIndex((s) => s.id === stop.obsRef.__id || s.key === stop.key);
            if (idx >= 0 && idx < 4 && mask[7 + idx] > 0.5) {
                cmd = 7 + idx;
            }
        } else if (stop.kind === "escape_building" && mask[11] > 0.5) {
            cmd = 11;
        } else if ((stop.kind === "revive_teammate" || stop.kind === "team_ping_support" || stop.kind === "team_regroup") && mask[12] > 0.5) {
            cmd = 12;
        }
    }

    if (cmd === 0 && self && self.pos) {
        const tgt = (brain?.state?.allAutoGoalPos && typeof brain.state.allAutoGoalPos.x === "number")
            ? brain.state.allAutoGoalPos
            : (stop && stop.pos ? stop.pos : null);
        if (tgt) {
            const dx = tgt.x - self.pos.x;
            const dy = tgt.y - self.pos.y;
            const d = Math.hypot(dx, dy);
            if (d > 0.6) {
                const scale = clamp(d / 32.0, 0.25, 1.0);
                moveXY = [clamp((dx / d) * scale, -1, 1), clamp((dy / d) * scale, -1, 1)];
            }
        }
    }

    return { cmd, moveXY, healMode };
}

export class RlBotController {
    constructor(opts = {}) {
        this.enabled = opts.enabled !== undefined ? !!opts.enabled : true;
        this.train = !!opts.train;
        this.bcRecord = !!opts.bcRecord;
        this.trainerUrl = opts.trainerUrl || "";
        this.botId = opts.botId || `bot_${Math.random().toString(36).slice(2, 10)}`;
        this.model = opts.model || new RlPolicyModel({ policyPath: opts.policyPath });

        this.combatIntervalMs = opts.combatIntervalMs || 250; // 4 Hz in combat
        this.decisionIntervalMs = opts.decisionIntervalMs || 450; // ~2.2 Hz out of combat
        this.eventDebounceMs = opts.eventDebounceMs || 160;
        this.batchFlushSize = opts.batchFlushSize || 16;

        this.transitionQueue = [];
        this.bcQueue = [];
        this.inflightRequest = false;
        this.resetEpisode();
    }

    resetEpisode() {
        this.lastDecisionAt = 0;
        this.prevObs = null;
        this.prevValidMask = null;
        this.prevCmd = 0;
        this.prevMoveXY = [0, 0];
        this.prevHealMode = 0;
        this.prevLogProb = 0;
        this.prevValue = 0;
        this.prevPolicyVersion = 0;
        this.currentCmdObj = {
            cmd: 0,
            moveDx: 0,
            moveDy: 0,
            healMode: 0,
            targetEntityId: 0,
        };
        this.lastObs = null;
        this.inBunker = false;
        this.prevInBunker = false;
        this.bcRecordedCount = 0;

        this.lastHp = 100;
        this.lastKills = 0;
        this.lastLiveEnemyCount = 0;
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
        this.episodeDmgDealt = 0;
        this.episodeDmgTaken = 0;
        this.pendingReward = 0;
        this.terminalSent = false;
    }

    _accumulateStepEvents(world, brain, now) {
        const self = world.getSelf();
        if (!self) return;
        const sense = brain?.state?.lastSense || null;
        const curHp = sanitizeNum(self.health, 100);
        const curKills = sanitizeNum(world.kills, 0);
        const inGas = world.isInGas(self.pos, 0);
        const curInBunker = ((self.layer || 0) & 1) === 1;

        if (self.pos) {
            this.posHistory.push({ ts: now, x: self.pos.x, y: self.pos.y });
            while (this.posHistory.length > 0 && now - this.posHistory[0].ts > 1400) {
                this.posHistory.shift();
            }
        }

        const hpDelta = curHp - this.lastHp;
        if (hpDelta < -0.25) {
            const dmgTaken = -hpDelta;
            this.episodeDmgTaken += dmgTaken;
            this.lastDamagedAt = now;
            this.pendingReward -= dmgTaken * (inGas ? 0.025 : 0.015);
        } else if (hpDelta > 2.0 && this.lastHp < 80) {
            this.pendingReward += Math.min(0.4, hpDelta * 0.008);
        }
        this.lastHp = curHp;

        if (this.prevInBunker && !curInBunker && inGas) {
            this.pendingReward += 0.25;
        }
        this.prevInBunker = curInBunker;
        this.inBunker = curInBunker;

        // Potential-based safe-zone shaping: Phi(s) = -max(0, dist_outside_safe_circle)
        // Zero inside safe zone (full tactical freedom); resets cleanly when the safe circle shifts phase.
        if (world.gas && world.gas.mode !== 0 && self.pos && typeof world.getSafeGasCircle === "function") {
            const safeGas = world.getSafeGasCircle();
            if (safeGas && safeGas.pos && safeGas.rad > 0) {
                const outsideSafeDist = Math.max(
                    0,
                    Math.hypot(self.pos.x - safeGas.pos.x, self.pos.y - safeGas.pos.y) - safeGas.rad,
                );
                const stageShifted =
                    this.lastOutsideSafeDist === null ||
                    Math.hypot(safeGas.pos.x - this.lastSafeGasX, safeGas.pos.y - this.lastSafeGasY) > 0.5 ||
                    Math.abs(safeGas.rad - this.lastSafeGasRad) > 0.5;
                if (!stageShifted) {
                    const deltaDist = this.lastOutsideSafeDist - outsideSafeDist;
                    if (Math.abs(deltaDist) > 1e-4) {
                        this.pendingReward += clamp(deltaDist * 0.015, -0.35, 0.35);
                    }
                }
                this.lastOutsideSafeDist = outsideSafeDist;
                this.lastSafeGasX = safeGas.pos.x;
                this.lastSafeGasY = safeGas.pos.y;
                this.lastSafeGasRad = safeGas.rad;
            }
        }

        let dmgThisStep = 0;
        const brainEnemies = brain?.state?.enemies;
        if (Array.isArray(brainEnemies)) {
            for (let i = 0; i < brainEnemies.length; i++) {
                const e = brainEnemies[i];
                if (!e || typeof e.damageDealt !== "number") continue;
                const prev = this.trackedEnemyDmg.get(e.id) || 0;
                if (e.damageDealt > prev) {
                    dmgThisStep += e.damageDealt - prev;
                    this.trackedEnemyDmg.set(e.id, e.damageDealt);
                }
            }
        }
        if (this.trackedEnemyDmg.size > 128) {
            this.trackedEnemyDmg.clear();
        }
        if (curKills > this.lastKills) {
            const dKills = curKills - this.lastKills;
            this.pendingReward += dKills * 2.5;
            if (dmgThisStep < 10) {
                dmgThisStep += dKills * 25;
            }
            this.lastKills = curKills;
        }
        if (dmgThisStep > 0.25) {
            this.episodeDmgDealt += dmgThisStep;
            this.lastDealtDmgAt = now;
            this.pendingReward += dmgThisStep * 0.02;
        }

        const gearSum = sense
            ? (sense.helmetLevel + sense.vestLevel + sense.packLevel)
            : (parseGearLv(self.helmet) + parseGearLv(self.chest) + parseGearLv(self.backpack));
        if (gearSum > this.lastGearTierSum) {
            this.pendingReward += (gearSum - this.lastGearTierSum) * 0.12;
            this.lastGearTierSum = gearSum;
        }
        const g0 = sense?.guns?.[0]?.score || 0;
        const g1 = sense?.guns?.[1]?.score || 0;
        const gunScoreSum = g0 + g1;
        if (gunScoreSum > this.lastGunScoreSum + 4) {
            const delta = gunScoreSum - this.lastGunScoreSum;
            this.pendingReward += clamp(delta * 0.004, 0.05, 0.60);
            this.lastGunScoreSum = gunScoreSum;
        }
    }

    _shouldDecideNow(world, now) {
        const self = world.getSelf();
        if (!self || !self.pos) return false;
        const liveEnemies = world.getEnemies();
        const ghosts = typeof world.getGhostEnemies === "function" ? world.getGhostEnemies(now) : [];
        let hasNearbyThreat = false;
        for (let i = 0; i < liveEnemies.length; i++) {
            const e = liveEnemies[i];
            if (e && e.pos && sameLayer(self.layer || 0, e.layer || 0) &&
                Math.hypot(e.pos.x - self.pos.x, e.pos.y - self.pos.y) <= 55) {
                hasNearbyThreat = true;
                break;
            }
        }
        if (!hasNearbyThreat) {
            for (let i = 0; i < ghosts.length; i++) {
                const g = ghosts[i];
                if (g && g.pos && sameLayer(self.layer || 0, g.layer || 0) &&
                    Math.hypot(g.pos.x - self.pos.x, g.pos.y - self.pos.y) <= 55) {
                    hasNearbyThreat = true;
                    break;
                }
            }
        }
        const liveEnemyCount = liveEnemies.length;
        const tookSuddenHit = (now - this.lastDamagedAt) < 250;
        const enemyChanged = liveEnemyCount !== this.lastLiveEnemyCount;
        this.lastLiveEnemyCount = liveEnemyCount;

        const targetInterval = hasNearbyThreat ? this.combatIntervalMs : this.decisionIntervalMs;
        const elapsed = now - this.lastDecisionAt;
        const duePeriodic = this.lastDecisionAt === 0 || elapsed >= targetInterval;
        const dueEvent = (tookSuddenHit || enemyChanged) && elapsed >= this.eventDebounceMs;
        return duePeriodic || dueEvent;
    }

    beforeTick(world, brain, now = Date.now()) {
        if (!this.enabled || !brain) return;
        const self = world.getSelf();
        if (!self || !world.joined || !world.map.loaded || world.gameOver || self.dead) {
            return;
        }

        if (this.bcRecord) {
            if (typeof brain.setRlCommanderEnabled === "function") {
                brain.setRlCommanderEnabled(false);
            }
            this._accumulateStepEvents(world, brain, now);
            return;
        }

        this.model.maybeReload();
        this._accumulateStepEvents(world, brain, now);

        if (!this._shouldDecideNow(world, now)) {
            if (typeof brain.applyRlV3Command === "function") {
                brain.applyRlV3Command(this.currentCmdObj);
            }
            return;
        }

        const obs = extractRlV3Observation(world, brain, this, now);
        this.lastObs = obs;
        const validMask = buildValidCmdMask(obs);

        // Tactical shaping: safe cover heal + anti-stall when exposed in combat
        if (obs[35] > 0.5 && obs[30] < 0.5 && (obs[12] > 0.5 || obs[13] > 0.5)) {
            this.pendingReward += 0.02;
        }
        if (obs[35] > 0.5 && obs[30] > 0.5 && this.posHistory.length >= 2) {
            const oldest = this.posHistory[0];
            if (now - oldest.ts >= 1000 && self.pos) {
                const disp = Math.hypot(self.pos.x - oldest.x, self.pos.y - oldest.y);
                if (disp < 1.2) {
                    this.pendingReward -= 0.015;
                }
            }
        }

        if (this.train && this.prevObs !== null) {
            const stepReward = clamp(this.pendingReward, -3.5, 5.5);
            this.episodeReward += stepReward;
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
                reward: stepReward,
                done: false,
                nextObs: obs,
            });
            if (this.transitionQueue.length >= this.batchFlushSize) {
                this.flush(false);
            }
        }
        this.pendingReward = 0;

        const out = this.model.act(obs, validMask, !this.train);
        this.prevObs = obs;
        this.prevValidMask = out.validCmdMask;
        this.prevCmd = out.cmd;
        this.prevMoveXY = out.moveXY;
        this.prevHealMode = out.healMode;
        this.prevLogProb = out.logProb;
        this.prevValue = out.value;
        this.prevPolicyVersion = (this.model && this.model.version) | 0;

        let targetEntityId = 0;
        const v3Cand = typeof brain.getRlV3Candidates === "function" ? brain.getRlV3Candidates() : null;
        if (v3Cand) {
            if (out.cmd >= 1 && out.cmd <= 6) {
                const slot = v3Cand.lootSlots && v3Cand.lootSlots[out.cmd - 1];
                if (slot) targetEntityId = slot.id || 0;
            } else if (out.cmd >= 7 && out.cmd <= 10) {
                const slot = v3Cand.breakSlots && v3Cand.breakSlots[out.cmd - 7];
                if (slot) targetEntityId = slot.id || 0;
            }
        }

        this.currentCmdObj = {
            cmd: out.cmd,
            moveDx: out.moveXY[0],
            moveDy: out.moveXY[1],
            healMode: out.healMode,
            targetEntityId,
        };
        this.lastDecisionAt = now;

        if (typeof brain.applyRlV3Command === "function") {
            brain.applyRlV3Command(this.currentCmdObj);
        }
    }

    afterTick(world, brain, now = Date.now()) {
        if (!this.enabled || !this.bcRecord || !brain) return;
        const self = world.getSelf();
        if (!self || !world.joined || !world.map.loaded || world.gameOver || self.dead) {
            return;
        }
        if (!this._shouldDecideNow(world, now)) {
            return;
        }
        this.lastDecisionAt = now;
        const obs = extractRlV3Observation(world, brain, this, now);
        const mask = buildValidCmdMask(obs);
        const act = mapTeacherActionToV3(world, brain, obs, mask);

        this.currentCmdObj = {
            cmd: act.cmd,
            moveDx: act.moveXY[0],
            moveDy: act.moveXY[1],
            healMode: act.healMode,
            targetEntityId: 0,
        };
        this.bcQueue.push({
            obs,
            validCmdMask: mask,
            cmd: act.cmd,
            moveXY: act.moveXY,
            healMode: act.healMode,
        });
        this.bcRecordedCount += 1;
        if (this.bcQueue.length >= 10) {
            this.flushBc(false);
        }
    }

    onGameOver(msg, world, brain, now = Date.now()) {
        if (!this.enabled || this.terminalSent) return;
        this.terminalSent = true;
        if (this.bcRecord) {
            this.flushBc(true);
            return;
        }
        this._accumulateStepEvents(world, brain, now);

        const won = !!(msg && msg.gameOver);
        const rank = (msg && typeof msg.teamRank === "number") ? msg.teamRank : 99;
        let termReward = -2.5;
        if (won) termReward = 8.0;
        else if (rank > 0 && rank <= 3) termReward = 3.0;
        else if (rank > 0 && rank <= 8) termReward = 0.5;

        const finalObs = extractRlV3Observation(world, brain, this, now);
        const stepReward = clamp(this.pendingReward, -3.5, 5.5) + termReward;
        this.pendingReward = 0;
        this.episodeReward += stepReward;

        if (this.train && this.prevObs !== null) {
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
                reward: stepReward,
                done: true,
                nextObs: finalObs,
            });
            this.prevObs = null;
        }

        if (this.train) {
            this.flush(true, {
                won,
                rank,
                kills: world.kills || 0,
                dmgDealt: Math.round(this.episodeDmgDealt),
                dmgTaken: Math.round(this.episodeDmgTaken),
                epReward: Number(this.episodeReward.toFixed(3)),
                steps: this.episodeSteps,
            });
        }
    }

    _postJson(endpointPath, bodyObj) {
        if (!this.trainerUrl) return;
        const body = JSON.stringify(bodyObj);
        let parsed;
        try {
            parsed = new URL(this.trainerUrl.replace(/\/$/, "") + endpointPath);
        } catch (_) {
            return;
        }
        const transport = parsed.protocol === "https:" ? https : http;
        this.inflightRequest = true;
        const req = transport.request(
            {
                hostname: parsed.hostname,
                port: parsed.port || (parsed.protocol === "https:" ? 443 : 80),
                path: parsed.pathname + parsed.search,
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                    "Content-Length": Buffer.byteLength(body),
                },
                timeout: 1500,
            },
            (res) => {
                res.resume();
                this.inflightRequest = false;
            },
        );
        req.on("error", () => {
            this.inflightRequest = false;
        });
        req.on("timeout", () => {
            req.destroy();
            this.inflightRequest = false;
        });
        req.end(body);
    }

    flush(force = false, episodeSummary = null) {
        if (!this.train || !this.trainerUrl) {
            this.transitionQueue.length = 0;
            return;
        }
        if (this.transitionQueue.length === 0 && !episodeSummary) return;
        if (!force && this.inflightRequest) return;

        const batch = this.transitionQueue.splice(0, this.transitionQueue.length);
        this._postJson("/batch", {
            botId: this.botId,
            transitions: batch,
            episodeSummary,
        });
    }

    flushBc(force = false) {
        if (!this.bcRecord || !this.trainerUrl) {
            this.bcQueue.length = 0;
            return;
        }
        if (this.bcQueue.length === 0) return;
        if (!force && this.inflightRequest) return;

        const samples = this.bcQueue.splice(0, this.bcQueue.length);
        this._postJson("/bc_batch", {
            botId: this.botId,
            samples,
        });
    }
}
