// Pure-JS Hierarchical RL V2 Policy (OBS=76 with 16-Ray Lidar -> MLP 256 -> 128 -> ACT=18),
// Contextual Action Masking, Dense+Tactical Reward Tracker, and Async Trajectory Reporter.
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
export const RL_OBS_DIM = 76;
export const RL_MACRO_DIM = 14;
export const RL_TACT_DIM = 4;
export const RL_ACT_DIM = RL_MACRO_DIM + RL_TACT_DIM;
export const RL_ACTION_CLAMP = 1.2;

export const RL_MACRO_NAMES = [
    "combatEngage",
    "combatRetreat",
    "outOfAmmoRetreat",
    "healPriority",
    "boostPriority",
    "lootGun",
    "lootAmmo",
    "lootArmor",
    "lootScopePack",
    "farmContainer",
    "gasRotate",
    "airdrop",
    "explore",
    "engageRangeD0",
];

export const RL_TACT_NAMES = [
    "tactForwardBack",
    "tactLeftRight",
    "tactStepScale",
    "tactHealBias",
];

export const RL_ACTION_NAMES = [...RL_MACRO_NAMES, ...RL_TACT_NAMES];

const LOG_2PI = Math.log(2 * Math.PI);
const LIDAR_RAYS = 16;
const LIDAR_MAX_RANGE = 24.0;

const GUN_TIER_FALLBACK = {
    pkp: 200, awc: 199, potato_lmg: 198, usas: 196, m249: 195, barrett: 194,
    scarssr: 190, sv98: 186, potato_smg: 184, ash12: 182, saiga: 180,
    vector: 178, m4a1: 176, vector45: 172, mosin: 168, spas16: 168,
    scorpion: 166, an94: 162, m1014: 160, garand: 158, qbb97: 156,
    svd: 154, blr: 154, l86: 152, scar: 150, scout_elite: 148,
    mkg45: 146, deagle_dual: 144, p30l_dual: 142, mk12: 140, bar: 138,
    potato_cannon: 134, grozas: 132, spas12: 130, model94: 126, mp220: 126,
    m39: 124, vss: 122, imbel: 120, hk416: 118, ak47: 114, m870: 110,
    groza: 106, famas: 102, deagle: 94, dp28: 92, mac10: 74, mp5: 68, ump9: 64,
};

function sanitizeNum(v, fallback = 0) {
    return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

function sigmoid(x) {
    if (x >= 0) {
        const z = Math.exp(-x);
        return 1 / (1 + z);
    }
    const z = Math.exp(x);
    return z / (1 + z);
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

export function buildActionMask(obs) {
    const mask = new Array(RL_ACT_DIM);
    for (let i = 0; i < RL_MACRO_DIM; i++) mask[i] = 1.0;
    const inCombat = obs && obs[75] > 0.5 ? 1.0 : 0.0;
    for (let i = RL_MACRO_DIM; i < RL_ACT_DIM; i++) mask[i] = inCombat;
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
        if (w.obsDim !== RL_OBS_DIM || w.actDim !== RL_ACT_DIM) return false;
        if (!Array.isArray(w.obsMean) || w.obsMean.length !== RL_OBS_DIM) return false;
        if (!Array.isArray(w.obsStd) || w.obsStd.length !== RL_OBS_DIM) return false;
        if (!Array.isArray(w.fc1W) || !Array.isArray(w.fc1B) || !Array.isArray(w.ln1W) || !Array.isArray(w.ln1B)) return false;
        if (!Array.isArray(w.fc2W) || !Array.isArray(w.fc2B) || !Array.isArray(w.ln2W) || !Array.isArray(w.ln2B)) return false;
        if (!Array.isArray(w.actorW) || !Array.isArray(w.actorB) || !Array.isArray(w.criticW) || !Array.isArray(w.criticB)) return false;
        if (!Array.isArray(w.logStd) || w.logStd.length !== RL_ACT_DIM) return false;
        return true;
    }

    loadFromDisk(silent = false) {
        try {
            if (!this.policyPath || !fs.existsSync(this.policyPath)) {
                return false;
            }
            const stat = fs.statSync(this.policyPath);
            if (stat.mtimeMs === this.lastMtimeMs && this.weights) {
                return false;
            }
            const raw = fs.readFileSync(this.policyPath, "utf-8");
            const parsed = JSON.parse(raw);
            if (!this._validateWeights(parsed)) {
                return false;
            }
            this.weights = parsed;
            this.lastMtimeMs = stat.mtimeMs;
            this.version = typeof parsed.version === "number" ? parsed.version : 0;
            return true;
        } catch (err) {
            if (!silent && typeof console !== "undefined") {
                console.error(`[RL] Failed reading policy weights: ${err.message}`);
            }
            return false;
        }
    }

    maybeReload() {
        const wallNow = Date.now();
        if (wallNow - this.lastCheckAt < this.reloadIntervalMs) return false;
        this.lastCheckAt = wallNow;
        return this.loadFromDisk(true);
    }

    forward(obs) {
        const w = this.weights;
        if (!w) {
            const defLogStd = new Array(RL_ACT_DIM);
            for (let i = 0; i < RL_MACRO_DIM; i++) defLogStd[i] = -1.2;
            for (let i = RL_MACRO_DIM; i < RL_ACT_DIM; i++) defLogStd[i] = -0.9;
            return {
                mu: new Array(RL_ACT_DIM).fill(0),
                value: 0,
                logStd: defLogStd,
            };
        }

        const x = new Float64Array(RL_OBS_DIM);
        for (let i = 0; i < RL_OBS_DIM; i++) {
            const raw = sanitizeNum(obs[i], 0);
            const std = Math.max(1e-4, sanitizeNum(w.obsStd[i], 1));
            const mean = sanitizeNum(w.obsMean[i], 0);
            x[i] = clamp((raw - mean) / std, -5.0, 5.0);
        }

        const z1 = linearVec(x, w.fc1W, w.fc1B);
        const h1 = layerNormTanh(z1, w.ln1W, w.ln1B, 1e-5);
        const z2 = linearVec(h1, w.fc2W, w.fc2B);
        const h2 = layerNormTanh(z2, w.ln2W, w.ln2B, 1e-5);
        const muTyped = linearVec(h2, w.actorW, w.actorB);
        const criticOut = linearVec(h2, w.criticW, w.criticB);

        const mu = new Array(RL_ACT_DIM);
        for (let i = 0; i < RL_ACT_DIM; i++) {
            mu[i] = sanitizeNum(muTyped[i], 0);
        }
        return {
            mu,
            value: sanitizeNum(criticOut[0], 0),
            logStd: w.logStd,
        };
    }

    act(obs, actionMask = null, deterministic = true) {
        const mask = actionMask && actionMask.length === RL_ACT_DIM ? actionMask : buildActionMask(obs);
        const { mu, value, logStd } = this.forward(obs);
        const action = new Array(RL_ACT_DIM);
        let logProb = 0;

        if (deterministic) {
            for (let i = 0; i < RL_ACT_DIM; i++) {
                action[i] = i < RL_MACRO_DIM ? clamp(mu[i], -RL_ACTION_CLAMP, RL_ACTION_CLAMP) : mu[i];
            }
        } else {
            for (let i = 0; i < RL_ACT_DIM; i++) {
                const active = mask[i] > 0.5;
                if (!active) {
                    action[i] = mu[i];
                    continue;
                }
                const ls = clamp(sanitizeNum(logStd[i], -1.0), -2.5, -0.2);
                const std = Math.exp(ls);
                const a = mu[i] + std * gaussianNoise();
                const z = (a - mu[i]) / std;
                logProb += -0.5 * z * z - ls - 0.5 * LOG_2PI;
                action[i] = a;
            }
        }

        const macroMults = new Array(RL_MACRO_DIM);
        for (let i = 0; i < RL_MACRO_DIM; i++) {
            macroMults[i] = Math.exp(clamp(action[i], -RL_ACTION_CLAMP, RL_ACTION_CLAMP));
        }

        const tactActive = mask[RL_MACRO_DIM] > 0.5;
        const tacticalCmd = tactActive
            ? {
                active: true,
                forwardBack: Math.tanh(action[14]),
                leftRight: Math.tanh(action[15]),
                stepScale: sigmoid(action[16]),
                healBias: Math.tanh(action[17]),
            }
            : {
                active: false,
                forwardBack: 0,
                leftRight: 0,
                stepScale: 0.5,
                healBias: 0,
            };

        return {
            action,
            actionMask: mask,
            macroMults,
            tacticalCmd,
            logProb: sanitizeNum(logProb, 0),
            value: sanitizeNum(value, 0),
            mu,
        };
    }
}

export function extractRlObservation(world, brain, tracker = null, now = Date.now()) {
    const obs = new Array(RL_OBS_DIM).fill(0);
    if (!world) return obs;
    const self = world.getSelf();
    if (!self || !self.pos) return obs;

    const st = brain && brain.state ? brain.state : null;
    const sense = st && st.lastSense ? st.lastSense : null;

    // [0..11] Self state
    const hp = sense ? sense.hpPercent : sanitizeNum(self.health, 100);
    const boost = sense ? sense.adrenaline : sanitizeNum(self.boost, 0);
    const helmetLv = sense ? sense.helmetLevel : parseGearLv(self.helmet);
    const vestLv = sense ? sense.vestLevel : parseGearLv(self.chest);
    const packLv = sense ? sense.packLevel : parseGearLv(self.backpack);

    let g0Score = 0;
    let g1Score = 0;
    let activeClipRatio = 0;
    let reserveAmmoRatio = 0;
    let hasUsableGun = 0;
    if (sense && Array.isArray(sense.guns)) {
        const s0 = sense.guns[0] ? sanitizeNum(sense.guns[0].score, 0) : 0;
        const s1 = sense.guns[1] ? sanitizeNum(sense.guns[1].score, 0) : 0;
        g0Score = Math.max(s0, s1);
        g1Score = Math.min(s0, s1);
        hasUsableGun = sense.hasUsableGun ? 1 : 0;
        if (sense.activeGun && sense.activeGun.maxClip > 0) {
            activeClipRatio = clamp(sense.activeGun.ammo / sense.activeGun.maxClip, 0, 1);
            reserveAmmoRatio = clamp(sense.activeGun.reserve / 90, 0, 1);
        } else if (sense.guns[0]) {
            activeClipRatio = clamp(sense.guns[0].ammo / Math.max(1, sense.guns[0].maxClip), 0, 1);
            reserveAmmoRatio = clamp(sense.guns[0].reserve / 90, 0, 1);
        }
    } else if (Array.isArray(self.weapons)) {
        const w0 = self.weapons[0] && self.weapons[0].type ? (GUN_TIER_FALLBACK[self.weapons[0].type] || 70) : 0;
        const w1 = self.weapons[1] && self.weapons[1].type ? (GUN_TIER_FALLBACK[self.weapons[1].type] || 70) : 0;
        g0Score = Math.max(w0, w1);
        g1Score = Math.min(w0, w1);
        hasUsableGun = ((self.weapons[0]?.ammo || 0) > 0 || (self.weapons[1]?.ammo || 0) > 0) ? 1 : 0;
    }

    const zoomVal = sanitizeNum(self.zoom, 28);
    let isInside = 0;
    for (let i = 0; i < world.buildings.length; i++) {
        const b = world.buildings[i];
        if (!b || !b.active || !b.bounds || b.ceilingDead) continue;
        if (!sameLayer(self.layer || 0, b.layer || 0)) continue;
        if (b.bounds.min && b.bounds.max &&
            self.pos.x >= b.bounds.min.x && self.pos.x <= b.bounds.max.x &&
            self.pos.y >= b.bounds.min.y && self.pos.y <= b.bounds.max.y) {
            isInside = 1;
            break;
        }
    }

    obs[0] = clamp(hp / 100, 0, 1);
    obs[1] = clamp(boost / 100, 0, 1);
    obs[2] = clamp(helmetLv / 4, 0, 1);
    obs[3] = clamp(vestLv / 4, 0, 1);
    obs[4] = clamp(packLv / 4, 0, 1);
    obs[5] = clamp(g0Score / 200, 0, 1);
    obs[6] = clamp(g1Score / 200, 0, 1);
    obs[7] = hasUsableGun;
    obs[8] = activeClipRatio;
    obs[9] = reserveAmmoRatio;
    obs[10] = clamp((zoomVal - 24) / 80, 0, 1);
    obs[11] = isInside;

    // [12..17] Action & consumables
    const inv = (sense && sense.inventory) || self.inventory || {};
    const bandages = sanitizeNum(inv.bandage, 0);
    const healthkits = sanitizeNum(inv.healthkit, 0);
    const sodas = sanitizeNum(inv.soda, 0);
    const painkillers = sanitizeNum(inv.painkiller, 0);
    const throwables = sanitizeNum(inv.frag, 0) + sanitizeNum(inv.mirv, 0) + sanitizeNum(inv.strobe, 0);
    const hasFlare = (self.weapons && self.weapons.some((w) => w && (w.type === "flare_gun" || w.type === "flare_gun_dual") && w.ammo > 0)) ? 1 : 0;

    obs[12] = (sense ? sense.isHealing : self.actionType === 3) ? 1 : 0;
    obs[13] = (sense ? sense.isReloading : (self.actionType === 1 || self.actionType === 2)) ? 1 : 0;
    obs[14] = clamp(bandages / 10, 0, 1);
    obs[15] = clamp(healthkits / 3, 0, 1);
    obs[16] = clamp((sodas + 2 * painkillers) / 6, 0, 1);
    obs[17] = (throwables > 0 || hasFlare) ? 1 : 0;

    // [18..27] Threats (Live + 5s Ghost)
    const liveEnemies = world.getEnemies();
    const ghosts = typeof world.getGhostEnemies === "function" ? world.getGhostEnemies(now) : [];
    const combinedThreats = [];
    for (let i = 0; i < liveEnemies.length; i++) {
        const e = liveEnemies[i];
        if (!e || !e.pos) continue;
        combinedThreats.push({
            id: e.__id,
            pos: e.pos,
            dir: e.dir || { x: 1, y: 0 },
            layer: e.layer || 0,
            activeWeapon: e.activeWeapon || "fists",
            actionType: e.actionType || 0,
            dist: Math.hypot(e.pos.x - self.pos.x, e.pos.y - self.pos.y),
            isGhost: false,
        });
    }
    for (let i = 0; i < ghosts.length; i++) {
        const g = ghosts[i];
        if (!g || !g.pos) continue;
        combinedThreats.push({
            id: g.__id,
            pos: g.pos,
            dir: g.dir || { x: 1, y: 0 },
            layer: g.layer || 0,
            activeWeapon: g.activeWeapon || "fists",
            actionType: g.actionType || 0,
            dist: Math.hypot(g.pos.x - self.pos.x, g.pos.y - self.pos.y),
            isGhost: true,
        });
    }
    combinedThreats.sort((a, b) => a.dist - b.dist);

    obs[18] = clamp(liveEnemies.length / 4, 0, 1);
    obs[19] = clamp(ghosts.length / 3, 0, 1);

    let primarySameFloorThreat = null;
    for (let i = 0; i < combinedThreats.length; i++) {
        if (sameLayer(self.layer || 0, combinedThreats[i].layer)) {
            primarySameFloorThreat = combinedThreats[i];
            break;
        }
    }

    if (combinedThreats.length > 0) {
        const t0 = combinedThreats[0];
        const enemyBrainEntry = st && Array.isArray(st.enemies)
            ? st.enemies.find((e) => e && e.id === t0.id)
            : null;
        const losClear = sameLayer(self.layer || 0, t0.layer) &&
            !(typeof world.hasSolidObstacleBetween === "function" && world.hasSolidObstacleBetween(self.pos, t0.pos, self.layer || 0, true));
        const estHp = enemyBrainEntry && typeof enemyBrainEntry.estHpRemaining === "number"
            ? enemyBrainEntry.estHpRemaining
            : 100;
        obs[20] = clamp(1 - t0.dist / 110, 0, 1);
        obs[21] = t0.isGhost ? 1 : 0;
        obs[22] = losClear ? 1 : 0;
        obs[23] = clamp(estHp / 100, 0, 1);
        obs[24] = clamp((GUN_TIER_FALLBACK[t0.activeWeapon] || 70) / 200, 0, 1);
    }
    if (combinedThreats.length > 1) {
        obs[25] = clamp(1 - combinedThreats[1].dist / 110, 0, 1);
    }
    obs[26] = tracker && (now - tracker.lastDamagedAt < 2000) ? 1 : 0;
    obs[27] = tracker && (now - tracker.lastDealtDmgAt < 2000) ? 1 : 0;

    // [28..33] Nearby opportunities (< 38u same layer)
    const curScopeLv = scoreScope(sense ? sense.scope : self.scope);
    let gunUpgrade = 0;
    let gearScopeUpgrade = 0;
    let healBoostNear = 0;
    for (let i = 0; i < world.loots.length; i++) {
        const l = world.loots[i];
        if (!l || !l.active || !sameLayer(l.layer || 0, self.layer || 0)) continue;
        const d = Math.hypot(l.pos.x - self.pos.x, l.pos.y - self.pos.y);
        if (d > 38) continue;
        const cat = LOOT_ITEM_TYPES[l.type];
        if (cat === "gun") {
            const sc = GUN_TIER_FALLBACK[l.type] || 70;
            if (g1Score === 0 || sc > g1Score + 4) gunUpgrade = 1;
        } else if (cat === "helmet" && parseGearLv(l.type) > helmetLv) {
            gearScopeUpgrade = 1;
        } else if (cat === "chest" && parseGearLv(l.type) > vestLv) {
            gearScopeUpgrade = 1;
        } else if (cat === "backpack" && parseGearLv(l.type) > packLv) {
            gearScopeUpgrade = 1;
        } else if (cat === "scope" && scoreScope(l.type) > curScopeLv) {
            gearScopeUpgrade = 1;
        } else if ((cat === "heal" || cat === "boost") && (hp < 95 || boost < 85)) {
            healBoostNear = 1;
        }
        if (gunUpgrade && gearScopeUpgrade && healBoostNear) break;
    }

    let containerNear = 0;
    let coverNear = 0;
    const nearbySolidObs = [];
    for (let i = 0; i < world.obstacles.length; i++) {
        const o = world.obstacles[i];
        if (!o || !o.active || o.dead || !o.pos || !sameLayer(o.layer || 0, self.layer || 0)) continue;
        const d = Math.hypot(o.pos.x - self.pos.x, o.pos.y - self.pos.y);
        if (d <= 22 && !o.isBush && o.collidable && (!o.destructible || o.isWall || o.armorPlated || o.stonePlated)) {
            coverNear = 1;
        }
        if (d <= 28 && o.destructible && o.type && (o.type.includes("crate") || o.type.includes("chest") || o.type.includes("case") || o.type.includes("locker") || o.type.includes("safe") || o.type.includes("toilet"))) {
            containerNear = 1;
        }
        if (d <= LIDAR_MAX_RANGE + 8 && o.collidable && !o.isBush && !o.isSkin && !(o.isDoor && o.door && o.door.open) && o.collider) {
            nearbySolidObs.push(o);
        }
    }

    let airdropNear = 0;
    for (let i = 0; i < world.airdrops.length; i++) {
        const a = world.airdrops[i];
        if (!a || !a.pos) continue;
        if (Math.hypot(a.pos.x - self.pos.x, a.pos.y - self.pos.y) <= 95) {
            airdropNear = 1;
            break;
        }
    }

    obs[28] = gunUpgrade;
    obs[29] = gearScopeUpgrade;
    obs[30] = healBoostNear;
    obs[31] = containerNear;
    obs[32] = airdropNear;
    obs[33] = coverNear;

    // [34..39] Gas & Match phase
    const curGas = world.getCurrentGasCircle();
    const safeGas = world.getSafeGasCircle();
    const distFromSafe = Math.hypot(self.pos.x - safeGas.pos.x, self.pos.y - safeGas.pos.y);
    const distToSafeEdge = distFromSafe - safeGas.rad;
    const inGas = world.gas.mode !== 0 && (Math.hypot(self.pos.x - curGas.pos.x, self.pos.y - curGas.pos.y) > curGas.rad) ? 1 : 0;
    const maxMap = Math.max(128, (world.map.width || 512) * 0.5);

    obs[34] = inGas;
    obs[35] = clamp(distToSafeEdge / 120, -1, 1);
    obs[36] = world.gas.mode === 2 ? 1 : 0;
    obs[37] = clamp(world.gas.circleT || 0, 0, 1);
    obs[38] = clamp(safeGas.rad / maxMap, 0, 1);
    obs[39] = world.aliveCount > 0 ? clamp(world.aliveCount / 40, 0, 1) : 0.5;

    // [40..71] 16-Ray 360-deg Spatial Lidar (enemy-aligned frame) + Cover Shadow Flags
    const hasCombatThreat = !!(primarySameFloorThreat && primarySameFloorThreat.dist <= 55);
    const refAngle = primarySameFloorThreat
        ? Math.atan2(primarySameFloorThreat.pos.y - self.pos.y, primarySameFloorThreat.pos.x - self.pos.x)
        : Math.atan2((self.dir && self.dir.y) || 0, (self.dir && self.dir.x) || 1);

    const hasObsCheck = typeof world.hasSolidObstacleBetween === "function";
    for (let k = 0; k < LIDAR_RAYS; k++) {
        const ang = refAngle + (k * 2 * Math.PI) / LIDAR_RAYS;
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
        obs[40 + k] = clamp(minDist / LIDAR_MAX_RANGE, 0, 1);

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
        obs[56 + k] = coverShadow;
    }

    // [72..75] Instantaneous Combat Exposure & Enemy State
    if (hasCombatThreat) {
        const selfExposed = !(hasObsCheck && world.hasSolidObstacleBetween(self.pos, primarySameFloorThreat.pos, self.layer || 0, true));
        const dxToSelf = self.pos.x - primarySameFloorThreat.pos.x;
        const dyToSelf = self.pos.y - primarySameFloorThreat.pos.y;
        const dLen = Math.hypot(dxToSelf, dyToSelf) || 1;
        const aimDot = ((primarySameFloorThreat.dir?.x || 0) * (dxToSelf / dLen)) +
            ((primarySameFloorThreat.dir?.y || 0) * (dyToSelf / dLen));
        const busyAct = (primarySameFloorThreat.actionType === 1 || primarySameFloorThreat.actionType === 2 || primarySameFloorThreat.actionType === 3) ? 1 : 0;

        obs[72] = selfExposed ? 1 : 0;
        obs[73] = clamp(aimDot, -1, 1);
        obs[74] = busyAct;
        obs[75] = 1;
    } else {
        obs[72] = 0;
        obs[73] = 0;
        obs[74] = 0;
        obs[75] = 0;
    }

    return obs;
}

export class RlBotController {
    constructor(opts = {}) {
        this.enabled = opts.enabled !== undefined ? !!opts.enabled : true;
        this.train = !!opts.train;
        this.trainerUrl = opts.trainerUrl || "";
        this.botId = opts.botId || `bot_${Math.random().toString(36).slice(2, 10)}`;
        this.model = opts.model || new RlPolicyModel({ policyPath: opts.policyPath });

        this.combatIntervalMs = opts.combatIntervalMs || 250; // 4 Hz tactical combat cadence
        this.decisionIntervalMs = opts.decisionIntervalMs || 500; // 2 Hz macro out-of-combat cadence
        this.eventDebounceMs = opts.eventDebounceMs || 160;
        this.batchFlushSize = opts.batchFlushSize || 16;
        this.macroEmaAlpha = typeof opts.macroEmaAlpha === "number" ? clamp(opts.macroEmaAlpha, 0.05, 1.0) : 0.35;

        this.transitionQueue = [];
        this.inflightRequest = false;
        this.resetEpisode();
    }

    resetEpisode() {
        this.lastDecisionAt = 0;
        this.prevObs = null;
        this.prevAction = null;
        this.prevActionMask = null;
        this.prevLogProb = 0;
        this.prevValue = 0;
        this.hasSmoothedMacro = false;
        this.currentMults = new Array(RL_MACRO_DIM).fill(1.0);
        this.currentTactical = {
            active: false,
            forwardBack: 0,
            leftRight: 0,
            stepScale: 0.5,
            healBias: 0,
        };

        this.lastHp = 100;
        this.lastKills = 0;
        this.lastLiveEnemyCount = 0;
        this.lastGearTierSum = 0;
        this.lastBestGunScore = 0;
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
            this.pendingReward += (gearSum - this.lastGearTierSum) * 0.10;
            this.lastGearTierSum = gearSum;
        }
        const g0 = sense?.guns?.[0]?.score || 0;
        const g1 = sense?.guns?.[1]?.score || 0;
        const bestGun = Math.max(g0, g1);
        if (bestGun > this.lastBestGunScore + 8) {
            this.pendingReward += 0.12;
            this.lastBestGunScore = bestGun;
        }
    }

    beforeTick(world, brain, now = Date.now()) {
        if (!this.enabled || !brain) return;
        this.model.maybeReload();

        const self = world.getSelf();
        if (!self || !world.joined || !world.map.loaded || world.gameOver || self.dead) {
            return;
        }

        this._accumulateStepEvents(world, brain, now);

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

        if (!duePeriodic && !dueEvent) {
            return;
        }

        const obs = extractRlObservation(world, brain, this, now);
        const actionMask = buildActionMask(obs);

        // Tactical shaping: reward safe cover heal/reload, penalize stalling while exposed in retreat
        this.pendingReward += 0.004;
        if (obs[75] > 0.5 && obs[72] < 0.5 && (obs[12] > 0.5 || obs[13] > 0.5)) {
            this.pendingReward += 0.02;
        }
        const modeLabel = brain?.state?.allAutoModeLabel || "";
        if (obs[75] > 0.5 && obs[72] > 0.5 && (modeLabel === "RETREAT" || modeLabel === "RELOAD") && this.posHistory.length >= 2) {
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
                obs: this.prevObs,
                action: this.prevAction,
                actionMask: this.prevActionMask,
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

        const out = this.model.act(obs, actionMask, !this.train);
        this.prevObs = obs;
        this.prevAction = out.action;
        this.prevActionMask = out.actionMask;
        this.prevLogProb = out.logProb;
        this.prevValue = out.value;
        if (!this.hasSmoothedMacro) {
            this.currentMults = out.macroMults.slice();
            this.hasSmoothedMacro = true;
        } else {
            const alpha = this.macroEmaAlpha;
            for (let i = 0; i < RL_MACRO_DIM; i++) {
                this.currentMults[i] = (1 - alpha) * this.currentMults[i] + alpha * out.macroMults[i];
            }
        }
        this.currentTactical = out.tacticalCmd;
        this.lastDecisionAt = now;

        if (typeof brain.applyRlControl === "function") {
            brain.applyRlControl(this.currentMults, this.currentTactical);
        } else if (typeof brain.applyRlMultipliers === "function") {
            brain.applyRlMultipliers(this.currentMults);
        }
    }

    onGameOver(msg, world, brain, now = Date.now()) {
        if (!this.enabled || this.terminalSent) return;
        this.terminalSent = true;
        this._accumulateStepEvents(world, brain, now);

        const won = !!(msg && msg.gameOver);
        const rank = (msg && typeof msg.teamRank === "number") ? msg.teamRank : 99;
        let termReward = -2.5;
        if (won) termReward = 8.0;
        else if (rank > 0 && rank <= 3) termReward = 3.0;
        else if (rank > 0 && rank <= 8) termReward = 0.5;

        const finalObs = extractRlObservation(world, brain, this, now);
        const stepReward = clamp(this.pendingReward, -3.5, 5.5) + termReward;
        this.pendingReward = 0;
        this.episodeReward += stepReward;

        if (this.train && this.prevObs !== null) {
            this.episodeSteps += 1;
            this.transitionQueue.push({
                botId: this.botId,
                obs: this.prevObs,
                action: this.prevAction,
                actionMask: this.prevActionMask,
                logProb: this.prevLogProb,
                value: this.prevValue,
                reward: stepReward,
                done: true,
                nextObs: finalObs,
            });
            this.prevObs = null;
            this.flush(true, {
                won,
                rank,
                kills: world.kills || 0,
                steps: this.episodeSteps,
                epReward: Number(this.episodeReward.toFixed(3)),
                damageDealt: Math.round(this.episodeDmgDealt),
                damageTaken: Math.round(this.episodeDmgTaken),
            });
        }
    }

    flush(force = false, episodeSummary = null) {
        if (!this.train || !this.trainerUrl) return;
        if (this.transitionQueue.length === 0 && !episodeSummary) return;
        if (this.inflightRequest && !force) return;

        const batch = this.transitionQueue.splice(0, 128);
        const payloadObj = {
            botId: this.botId,
            policyVersion: this.model.version,
            transitions: batch,
        };
        if (episodeSummary) {
            payloadObj.episodeSummary = episodeSummary;
        }
        const body = Buffer.from(JSON.stringify(payloadObj), "utf-8");

        try {
            const u = new URL("/transitions", this.trainerUrl);
            const lib = u.protocol === "https:" ? https : http;
            this.inflightRequest = true;
            const req = lib.request(
                {
                    hostname: u.hostname,
                    port: u.port || (u.protocol === "https:" ? 443 : 80),
                    path: u.pathname,
                    method: "POST",
                    timeout: 2000,
                    headers: {
                        "Content-Type": "application/json",
                        "Content-Length": body.length,
                    },
                },
                (res) => {
                    let raw = "";
                    res.on("data", (chunk) => {
                        if (raw.length < 4096) raw += chunk;
                    });
                    res.on("end", () => {
                        this.inflightRequest = false;
                        try {
                            const data = JSON.parse(raw);
                            if (data && typeof data.version === "number" && data.version > this.model.version) {
                                this.model.loadFromDisk(true);
                            }
                        } catch (_) {}
                    });
                },
            );
            req.on("error", () => {
                this.inflightRequest = false;
            });
            req.on("timeout", () => {
                this.inflightRequest = false;
                req.destroy();
            });
            req.write(body);
            req.end();
        } catch (_) {
            this.inflightRequest = false;
        }
    }
}
