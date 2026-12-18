#!/usr/bin/env python3
"""
Standalone Extension Brain Builder
Reads the exact untouched AI & assist modules from ../survev_freefireaim_extension (or SURVEV_EXT_DIR)
and emits a per-bot isolated factory module:
  survev_AI_RL/ai/extensionBrainFactory.mjs
Zero modifications to survev_freefireaim_extension or server/src/game/bots/*.
"""

import os
import re
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXT_ROOT = os.path.abspath(
    os.environ.get("SURVEV_EXT_DIR", os.path.join(ROOT_DIR, "..", "survev_freefireaim_extension"))
)
OUT_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "ai", "extensionBrainFactory.mjs")
)

CORE_MODULES = [
    "src/guards.js",
    "src/math/geometry.js",
    "src/math/hitboxes.js",
    "src/config/config.js",
    "src/core/state.js",
    "src/data/weapons.js",
    "src/data/obstaclesData.js",
    "src/data/structuresData.js",
    "src/core/hooks.js",
    "src/core/kinematics.js",
    "src/core/obstacles.js",
    "src/sole_hunter/soleHunter.js",
    "src/ballistics/intercept.js",
    "src/ricochet/segments.js",
    "src/ricochet/analytical.js",
    "src/ricochet/sectorSweep.js",
    "src/ricochet/predictor.js",
    "src/aim/smoothing.js",
    "src/aim/controller.js",
    "src/aim/autoFire.js",
    "src/aim/fullAssist.js",
    "src/aim/enemySight.js",
    "src/ai/sense.js",
    "src/ai/worldMemory.js",
    "src/ai/utilityScale.js",
    "src/ai/priorityMatrix.js",
    "src/ai/tourPlanner.js",
    "src/ai/navigator.js",
    "src/ai/movementController.js",
    "src/ai/actionController.js",
    "src/ai/brain.js",
    "src/loot/autoLoot.js",
    "src/bot_interaction/emote_interaction.js",
    "src/bot_interaction/ping_interaction.js",
    "src/bot_interaction/bot_interaction.js",
    "src/render/trajectory.js",
    "src/ui/autoReload.js",
]

COMPANION_SCRIPTS = [
    "survev_melee_assist.js",
    "survev_frag_assist.js",
]


def strip_module_syntax(code: str) -> str:
    code = re.sub(
        r"^\s*import\s+(?:[\s\S]*?\s+from\s+)?['\"][^'\"]+['\"];?\s*$",
        "",
        code,
        flags=re.MULTILINE,
    )
    code = re.sub(
        r"^\s*export\s+(?=(?:async\s+)?(?:function|const|let|var|class)\b)",
        "",
        code,
        flags=re.MULTILINE,
    )
    code = re.sub(r"^\s*export\s+default\s+", "", code, flags=re.MULTILINE)
    return code


def validate_syntax_balance(code: str, label: str) -> bool:
    counts = {"{": 0, "}": 0, "(": 0, ")": 0, "[": 0, "]": 0}
    in_str = None
    in_line_comment = False
    in_block_comment = False
    escape = False
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
        elif in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 1
        elif in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_str:
                in_str = None
        else:
            if ch == "/" and nxt == "/":
                in_line_comment = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_block_comment = True
                i += 1
            elif ch in ("'", '"', "`"):
                in_str = ch
            elif ch in counts:
                counts[ch] += 1
        i += 1
    ok = (
        counts["{"] == counts["}"]
        and counts["("] == counts[")"]
        and counts["["] == counts["]"]
    )
    status = "OK" if ok else "MISMATCH"
    print(
        f"Syntax Balance for {label:<28}: {status} "
        f"({{}}: {counts['{']}/{counts['}']}, "
        f"(): {counts['(']}/{counts[')']}, "
        f"[]: {counts['[']}/{counts[']']})"
    )
    return ok


def patch_rl_tactical_module(rel: str, code: str) -> str:
    if rel == "src/core/hooks.js":
        ping_old = "const SUPPORT_PING_TYPES = new Set(['ping_danger', 'ping_coming']);"
        assert ping_old in code, "Missing SUPPORT_PING_TYPES anchor"
        code = code.replace(
            ping_old,
            "const SUPPORT_PING_TYPES = new Set(['ping_danger', 'ping_coming', 'ping_help']);",
            1,
        )

    elif rel == "src/ai/priorityMatrix.js":
        rev_old = """  const noEnemiesAroundForRevive = !!(
    !enemyHasDirectLOS &&
    !ctx.tookRecentDamage &&
    (!nearestSameFloorEnemy || nearestSameFloorEnemy.dist > 32) &&
    (!nearestEnemy || nearestEnemy.dist > 26)
  );"""
        assert rev_old in code, "Missing noEnemiesAroundForRevive anchor"
        rev_new = """  const noEnemiesAroundForRevive = !!(
    !enemyHasDirectLOS &&
    !ctx.tookRecentDamage &&
    (!nearestSameFloorEnemy || nearestSameFloorEnemy.dist > 18) &&
    (!nearestEnemy || nearestEnemy.dist > 16)
  );"""
        code = code.replace(rev_old, rev_new, 1)

        rev_em_old = """          priority: scored.priority,
          isSurvivalEmergency: !!sense.isReviving,
          label: sense.isReviving ? 'REVIVING TEAMMATE' : 'REVIVE TEAMMATE',"""
        assert rev_em_old in code, "Missing CAT_23 isSurvivalEmergency anchor"
        rev_em_new = """          priority: scored.priority,
          isSurvivalEmergency: !!sense.isReviving,
          isTeamReviveUrgent: true,
          label: sense.isReviving ? 'REVIVING TEAMMATE' : 'REVIVE TEAMMATE',"""
        code = code.replace(rev_em_old, rev_em_new, 1)

        retreat_old = """  const combatRisk = usComputeCombatRisk(enemies, localPos, playerLayer, checkBulletObstacleIntersection);
  if (!config.allAutoHealRetreat) {
    pmRetreatLatched = false;
    pmRetreatLatchedAt = 0;
  } else {
    const hasThreat = !!(nearestSameFloorEnemy || nearestEnemy);
    if (
      hasThreat &&
      (
        sense.hpPercent <= combatRisk.retreatEnterHp ||
        (sense.hpPercent <= combatRisk.retreatDmgEnterHp && ctx.tookRecentDamage)
      )
    ) {
      pmRetreatLatched = true;
      if (!pmRetreatLatchedAt) pmRetreatLatchedAt = now;
    } else if (
      (sense.hpPercent >= combatRisk.retreatExitHp && combatRisk.threatCount < 2) ||
      (sense.hpPercent >= 96 && !ctx.tookRecentDamage && combatRisk.losCount === 0) ||
      (!nearestSameFloorEnemy && !ctx.tookRecentDamage) ||
      (nearestThreatDist > 46 && (now - pmRetreatLatchedAt) >= 2200)
    ) {
      pmRetreatLatched = false;
      pmRetreatLatchedAt = 0;
    }
  }

  const shouldConsiderRetreat = !!(
    config.allAutoHealRetreat &&
    (
      pmRetreatLatched ||
      (
        (sense.hpPercent <= Math.max(55, combatRisk.retreatEnterHp + 6)) &&
        ((nearestSameFloorEnemy && nearestSameFloorEnemy.dist < 48) || (ctx.tookRecentDamage && (nearestSameFloorEnemy || nearestEnemy)))
      )
    )
  );
  if (shouldConsiderRetreat) {
    const rEnemy = nearestSameFloorEnemy || nearestEnemy;
    const baseRetreat = usGetRetreatScore(sense.hpPercent, combatRisk.riskScore);
    const retreatRaw = pmRetreatLatched ? Math.max(baseRetreat, 82) : baseRetreat;
    if (retreatRaw > 0 && rEnemy) {
      const cov = wmFindTacticalCover(localPos, rEnemy.pos, playerLayer, sense, enemies);
      if (cov && cov.pos) {
        const key = 'combat_retreat';
        const scored = pmScoreCandidate(retreatRaw, US_CATEGORY_WEIGHTS.CAT_12, 0, 0, US_CATEGORY_D0.CAT_12, key, stickyKey, 0);
        if (scored) {
          rankedGoals.push({
            key,
            cat: 'CAT_12',
            kind: 'retreat',
            pos: cov.pos,
            hasCover: cov.hasCover,
            isRedCover: !!cov.isRedCover,
            threatPos: rEnemy.pos,
            layer: playerLayer,
            dist: Math.hypot(cov.pos.x - localPos.x, cov.pos.y - localPos.y),
            rawDeltaV: retreatRaw,
            weightedV: scored.weightedV,
            priority: scored.priority,
            isUrgentRetreat: pmRetreatLatched || sense.hpPercent <= combatRisk.retreatEnterHp + 6,
            isSurvivalEmergency: pmRetreatLatched || sense.hpPercent <= combatRisk.retreatEnterHp || (sense.hpPercent <= combatRisk.retreatDmgEnterHp && !!ctx.tookRecentDamage),
            label: combatRisk.threatCount >= 2 ? `COVER RETREAT (${combatRisk.threatCount}v1)` : 'RETREAT COVER',
            modeLabel: 'RETREAT'
          });
        }
      }
    }
  }"""
        assert retreat_old in code, "Missing CAT_12 retreat block anchor"
        retreat_new = """  const combatRisk = usComputeCombatRisk(enemies, localPos, playerLayer, checkBulletObstacleIntersection);
  // RL Full Combat Autonomy: never hard-latch retreat or force survival-emergency hijack on CAT_12
  pmRetreatLatched = false;
  pmRetreatLatchedAt = 0;

  const shouldConsiderRetreat = !!(
    config.allAutoHealRetreat &&
    (nearestSameFloorEnemy || nearestEnemy) &&
    (nearestThreatDist < 55 || ctx.tookRecentDamage)
  );
  if (shouldConsiderRetreat) {
    const rEnemy = nearestSameFloorEnemy || nearestEnemy;
    const baseRetreat = usGetRetreatScore(sense.hpPercent, combatRisk.riskScore);
    const retreatRaw = Math.max(baseRetreat, sense.hpPercent <= 85 ? 30 : 18);
    if (retreatRaw > 0 && rEnemy) {
      const cov = wmFindTacticalCover(localPos, rEnemy.pos, playerLayer, sense, enemies);
      const covPos = (cov && cov.pos) ? cov.pos : { x: localPos.x, y: localPos.y };
      const key = 'combat_retreat';
      const scored = pmScoreCandidate(retreatRaw, US_CATEGORY_WEIGHTS.CAT_12, 0, 0, US_CATEGORY_D0.CAT_12, key, stickyKey, 0);
      if (scored) {
        rankedGoals.push({
          key,
          cat: 'CAT_12',
          kind: 'retreat',
          pos: covPos,
          hasCover: !!(cov && cov.hasCover),
          isRedCover: !!(cov && cov.isRedCover),
          threatPos: rEnemy.pos,
          layer: playerLayer,
          dist: Math.hypot(covPos.x - localPos.x, covPos.y - localPos.y),
          rawDeltaV: retreatRaw,
          weightedV: scored.weightedV,
          priority: scored.priority,
          isUrgentRetreat: false,
          isSurvivalEmergency: false,
          label: combatRisk.threatCount >= 2 ? `RL RETREAT (${combatRisk.threatCount}v1)` : 'RL RETREAT',
          modeLabel: 'RETREAT'
        });
      }
    }
  }"""
        code = code.replace(retreat_old, retreat_new, 1)

        oammo_old = """          isOutOfAmmoRetreat: true,
          isSurvivalEmergency: true,"""
        assert oammo_old in code, "Missing CAT_16 isOutOfAmmoRetreat anchor"
        oammo_new = """          isOutOfAmmoRetreat: true,
          isSurvivalEmergency: false,"""
        code = code.replace(oammo_old, oammo_new, 1)

    elif rel == "src/ai/tourPlanner.js":
        tp_old = "      (!curEffective.isSurvivalEmergency && topGoal.isTeamPingSupport && !curEffective.isTeamPingSupport) ||"
        assert tp_old in code, "Missing tourPlanner team ping preempt anchor"
        tp_new = """      (!curEffective.isSurvivalEmergency && topGoal.isTeamPingSupport && !curEffective.isTeamPingSupport) ||
      (!curEffective.isSurvivalEmergency && topGoal.isTeamReviveUrgent && !curEffective.isTeamReviveUrgent) ||"""
        code = code.replace(tp_old, tp_new, 1)

    elif rel == "src/ai/movementController.js":
        melee_old = "  if (!ctx.sense?.isDowned && !ctx.sense?.isReviving && preEval?.meleeOverrideActive && preEval?.meleeEnemy) {"
        assert melee_old in code, "Missing meleeOverrideActive anchor"
        code = code.replace(
            melee_old,
            "  if (!ctx.sense?.isDowned && !ctx.sense?.isReviving && preEval?.meleeOverrideActive && preEval?.meleeEnemy && !(rlTacticalMove.active && combatInfo?.anyLoadedGun)) {",
            1,
        )
        helper_anchor = "export function mcExecuteMovementOrder(moveOrder, ctx, preEval) {"
        cleaned_anchor = "function mcExecuteMovementOrder(moveOrder, ctx, preEval) {"
        assert cleaned_anchor in code, "Missing mcExecuteMovementOrder anchor"
        helper_code = """function mcComputeRlEnemyFrameGoal(localPos, threatPos, mapW, mapH, maxStepDist) {
  const fwd = rlTacticalMove.forwardBack || 0;
  const lat = rlTacticalMove.leftRight || 0;
  const mag = Math.hypot(fwd, lat);
  const stepDist = clamp(rlTacticalMove.stepScale || 0, 0, 1) * maxStepDist;
  if (stepDist < 2.0 || mag < 0.08 || !threatPos) {
    return { wantsMove: false, pos: { x: localPos.x, y: localPos.y } };
  }
  const toEnemyAng = Math.atan2(threatPos.y - localPos.y, threatPos.x - localPos.x);
  const nf = fwd / mag;
  const nl = lat / mag;
  const cosA = Math.cos(toEnemyAng);
  const sinA = Math.sin(toEnemyAng);
  const ux = nf * cosA - nl * sinA;
  const uy = nf * sinA + nl * cosA;
  return {
    wantsMove: true,
    pos: {
      x: clamp(localPos.x + ux * stepDist, 8, Math.max(16, (mapW || 512) - 8)),
      y: clamp(localPos.y + uy * stepDist, 8, Math.max(16, (mapH || 512) - 8)),
    },
  };
}

function mcExecuteMovementOrder(moveOrder, ctx, preEval) {"""
        code = code.replace(cleaned_anchor, helper_code, 1)

        retreat_wants = "    const wantsMove = exposed || dCover > 1.15 || nearestThreatD < 44;"
        assert retreat_wants in code, "Missing retreat wantsMove anchor"
        code = code.replace(retreat_wants, "    let wantsMove = exposed || dCover > 1.15 || nearestThreatD < 44;", 1)

        retreat_end = "    state.allAutoGoalPos = moveGoal;\n    const nav = mcRunAStarMove(ctx, moveGoal, stop.key, ctx.playerLayer, null, wantsMove, false);"
        assert retreat_end in code, "Missing retreat moveGoal anchor"
        retreat_rl = """    const rlThreatRef = activeThreatPts[0] || stop.threatPos || ctx.nearestSameFloorEnemy?.pos || null;
    if (rlTacticalMove.active && rlThreatRef) {
      const rlGoal = mcComputeRlEnemyFrameGoal(
        ctx.localPos,
        rlThreatRef,
        ctx.sense?.map?.width || 512,
        ctx.sense?.map?.height || 512,
        26.0
      );
      wantsMove = rlGoal.wantsMove;
      moveGoal = rlGoal.pos;
    }

    state.allAutoGoalPos = moveGoal;
    const nav = mcRunAStarMove(ctx, moveGoal, stop.key, ctx.playerLayer, null, wantsMove, false);"""
        code = code.replace(retreat_end, retreat_rl, 1)

        combat_old = """    if (!stop.isCriticalKill && hasClearLine && stop.isSameFloor !== false && activeGun && dist <= activeGun.range * 0.92) {"""
        assert combat_old in code, "Missing combat strafe anchor"
        combat_new = """    let wantsCombatMove = true;
    if (rlTacticalMove.active && stop.isSameFloor !== false && dist <= 58) {
      const rlGoal = mcComputeRlEnemyFrameGoal(
        ctx.localPos,
        stop.pos,
        ctx.sense?.map?.width || 512,
        ctx.sense?.map?.height || 512,
        24.0
      );
      moveTarget = rlGoal.pos;
      moveLayer = ctx.playerLayer;
      wantsCombatMove = rlGoal.wantsMove;
    } else if (!stop.isCriticalKill && hasClearLine && stop.isSameFloor !== false && activeGun && dist <= activeGun.range * 0.92) {"""
        code = code.replace(combat_old, combat_new, 1)

        combat_nav_old = "    const nav = mcRunAStarMove(ctx, moveTarget, stop.key, moveLayer, null, true, false);"
        assert combat_nav_old in code, "Missing combat mcRunAStarMove anchor"
        code = code.replace(
            combat_nav_old,
            "    const nav = mcRunAStarMove(ctx, moveTarget, stop.key, moveLayer, null, wantsCombatMove, false);",
            1,
        )

    elif rel == "src/ai/actionController.js":
        heal_old = """  const healBlocked = tookRecentDamage || now < acCancelHealUntil || enemyHasDirectLOS;
  const inSafeRetreatCover = !!(activeStop && activeStop.cat === 'CAT_12' && activeStop.hasCover && !enemyHasDirectLOS && nearestThreatDist > 8);
  if (!healBlocked) {
    if (sense.hpPercent <= 60 && sense.items.healthkit > 0 && (nearestThreatDist > 34 || inSafeRetreatCover)) {
      if (aiUseConsumable('healthkit', now)) {
        return { aimTarget: acResolveAimForUser(typeof moveRes?.navAngle === 'number' ? { mode: 'look', angle: moveRes.navAngle } : null, now) };
      }
    }
    if (sense.hpPercent <= 84 && sense.items.bandage > 0 && (nearestThreatDist > 26 || inSafeRetreatCover)) {"""
        assert heal_old in code, "Missing PRIORITY 2 heal anchor"
        heal_new = """  const rlHb = rlTacticalMove.active ? (rlTacticalMove.healBias || 0) : 0;
  const rlForceHeal = !!(rlTacticalMove.active && rlHb > 0.35);
  const rlSuppressHeal = !!(rlTacticalMove.active && rlHb < -0.35);
  const healBlocked = rlSuppressHeal || tookRecentDamage || now < acCancelHealUntil || enemyHasDirectLOS;
  const inSafeRetreatCover = !!(
    !enemyHasDirectLOS &&
    nearestThreatDist > 8 &&
    ((activeStop && activeStop.cat === 'CAT_12' && activeStop.hasCover) || rlForceHeal)
  );
  if (!healBlocked) {
    const hkHp = rlForceHeal ? 82 : 60;
    const bdHp = rlForceHeal ? 95 : 84;
    if (sense.hpPercent <= hkHp && sense.items.healthkit > 0 && (rlForceHeal || nearestThreatDist > 34 || inSafeRetreatCover)) {
      if (aiUseConsumable('healthkit', now)) {
        return { aimTarget: acResolveAimForUser(typeof moveRes?.navAngle === 'number' ? { mode: 'look', angle: moveRes.navAngle } : null, now) };
      }
    }
    if (sense.hpPercent <= bdHp && sense.items.bandage > 0 && (rlForceHeal || nearestThreatDist > 26 || inSafeRetreatCover)) {"""
        code = code.replace(heal_old, heal_new, 1)

    return code


def patch_anti_jitter_module(rel, code):
    if rel == "src/ai/priorityMatrix.js":
        old_score = """  const decay = (Number.isFinite(d0) && d0 > 0) ? (1 / (1 + effDist / d0)) : 1.0;
  let priority = weightedV * decay;
  if (stickyKey && key === stickyKey) {
    priority *= key.startsWith('enemy_') ? 1.30 : 1.14;
  }"""
        new_score = """  const decay = (Number.isFinite(d0) && d0 > 0)
    ? (0.45 + 0.55 / (1 + effDist / (d0 * 1.8)))
    : 1.0;
  let priority = weightedV * decay;
  if (stickyKey && key === stickyKey) {
    priority *= key.startsWith('enemy_') ? 1.32 : 1.28;
  }"""
        assert old_score in code, "Missing pmScoreCandidate decay anchor"
        code = code.replace(old_score, new_score, 1)

        old_wall = "  return canMeleeBreakObstacle(hit.obstacle) ? 5 : 16;"
        new_wall = "  return canMeleeBreakObstacle(hit.obstacle) ? 3 : 9;"
        assert old_wall in code, "Missing pmGetWallPenalty anchor"
        code = code.replace(old_wall, new_wall, 1)
    return code


def main():
    if not os.path.isdir(EXT_ROOT):
        print(f"ERROR: Extension directory not found: {EXT_ROOT}", file=sys.stderr)
        sys.exit(1)

    chunks = []
    included = 0
    total_lines = 0
    for rel in CORE_MODULES:
        full = os.path.join(EXT_ROOT, rel)
        if not os.path.exists(full):
            print(f"ERROR: Missing required module {full}", file=sys.stderr)
            sys.exit(1)
        with open(full, "r", encoding="utf-8") as f:
            raw = f.read()
        lines = raw.count("\n") + 1
        total_lines += lines
        included += 1
        cleaned = strip_module_syntax(raw)
        cleaned = patch_anti_jitter_module(rel, cleaned)
        cleaned = patch_rl_tactical_module(rel, cleaned)
        chunks.append(f"\n// ==================== {rel} ====================\n{cleaned}\n")

    companion_chunks = []
    for rel in COMPANION_SCRIPTS:
        full = os.path.join(EXT_ROOT, rel)
        if not os.path.exists(full):
            print(f"ERROR: Missing companion script {full}", file=sys.stderr)
            sys.exit(1)
        with open(full, "r", encoding="utf-8") as f:
            raw = f.read()
        lines = raw.count("\n") + 1
        total_lines += lines
        included += 1
        companion_chunks.append(f"\n// ==================== {rel} ====================\n{raw}\n")

    header = """// Auto-generated by survev_AI_RL/tools/buildExtensionBrain.py
// Source: survev_freefireaim_extension (untouched original AI & assist suite)
// Runs every bot's complete extension AI (37 core modules + melee/frag assist) in an isolated closure.

export function createExtensionBotBrain(hostEnv = {}) {
  const rafQueue = [];
  let disposed = false;

  const baseWindow = {
    innerWidth: 1280,
    innerHeight: 720,
    addEventListener: () => {},
    removeEventListener: () => {},
    getComputedStyle: (el) => (el && el.style) || { display: 'none', visibility: 'hidden', opacity: '0' },
  };
  const window = hostEnv.window ? Object.assign(baseWindow, hostEnv.window) : baseWindow;

  const document = hostEnv.document || {
    body: null,
    getElementById: () => null,
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener: () => {},
    removeEventListener: () => {},
    createElement: () => ({ style: {} }),
  };

  const localStorage = hostEnv.localStorage || {
    getItem: () => null,
    setItem: () => {},
    removeItem: () => {},
  };

  function requestAnimationFrame(cb) {
    if (!disposed && typeof cb === 'function') {
      rafQueue.push(cb);
    }
    return rafQueue.length;
  }

  function showToast() {}
  function refreshDrawerToggles() {}
"""

    api_exposure = """
// ==================== Expose __SURVEV_AIM_ASSIST_API__ for companion modules ====================
window.__SURVEV_AIM_ASSIST_API__ = {
  state,
  config,
  saveConfig,
  setCombatMode,
  SURVEV_MELEE_DB,
  SURVEV_THROWABLE_DB,
  getMeleeDef,
  getThrowableDef,
  getCameraMetrics,
  worldToScreen,
  screenToWorld,
  scaleToScreen,
  getActivePlayer,
  readPlayerNet,
  readActiveLocal,
  getObstaclesList,
  getObstacleBounds,
  segmentIntersectsCollider,
  isSameLayer,
  checkBulletObstacleIntersection,
  canReflectBullets,
  setAimWorldAngle,
  syncMouseToRealCursor,
  setFireButton,
  pulseFireButton,
  setBotMoveKeys,
  releaseBotMoveKeys,
  SURVEV_KEY,
  tapKey,
  showToast,
  refreshDrawerToggles,
};
"""

    footer = """
  const US_BASE_CATEGORY_WEIGHTS = Object.assign({}, US_CATEGORY_WEIGHTS);
  const US_BASE_CATEGORY_D0 = Object.assign({}, US_CATEGORY_D0);

  const rlTacticalMove = {
    active: false,
    forwardBack: 0,
    leftRight: 0,
    stepScale: 0.5,
    healBias: 0,
  };

  function restoreBaseRlWeights() {
    Object.assign(US_CATEGORY_WEIGHTS, US_BASE_CATEGORY_WEIGHTS);
    Object.assign(US_CATEGORY_D0, US_BASE_CATEGORY_D0);
    rlTacticalMove.active = false;
    rlTacticalMove.forwardBack = 0;
    rlTacticalMove.leftRight = 0;
    rlTacticalMove.stepScale = 0.5;
    rlTacticalMove.healBias = 0;
  }

  function applyRlControl(macroMults, tacticalCmd) {
    Object.assign(US_CATEGORY_WEIGHTS, US_BASE_CATEGORY_WEIGHTS);
    Object.assign(US_CATEGORY_D0, US_BASE_CATEGORY_D0);
    if (macroMults && macroMults.length >= 14) {
      const m = (idx) => {
        const v = Number(macroMults[idx]);
        return Number.isFinite(v) ? Math.max(0.25, Math.min(3.5, v)) : 1.0;
      };
      US_CATEGORY_WEIGHTS.CAT_11 = US_BASE_CATEGORY_WEIGHTS.CAT_11 * m(0);
      US_CATEGORY_WEIGHTS.CAT_12 = US_BASE_CATEGORY_WEIGHTS.CAT_12 * m(1);
      US_CATEGORY_WEIGHTS.CAT_16 = US_BASE_CATEGORY_WEIGHTS.CAT_16 * m(2);
      US_CATEGORY_WEIGHTS.CAT_07 = US_BASE_CATEGORY_WEIGHTS.CAT_07 * m(3);
      US_CATEGORY_WEIGHTS.CAT_07_BANDAGE = US_BASE_CATEGORY_WEIGHTS.CAT_07_BANDAGE * m(3);
      US_CATEGORY_WEIGHTS.CAT_08 = US_BASE_CATEGORY_WEIGHTS.CAT_08 * m(4);
      US_CATEGORY_WEIGHTS.CAT_01 = US_BASE_CATEGORY_WEIGHTS.CAT_01 * m(5);
      US_CATEGORY_WEIGHTS.CAT_02 = US_BASE_CATEGORY_WEIGHTS.CAT_02 * m(5);
      US_CATEGORY_WEIGHTS.CAT_03 = US_BASE_CATEGORY_WEIGHTS.CAT_03 * m(6);
      US_CATEGORY_WEIGHTS.CAT_04 = US_BASE_CATEGORY_WEIGHTS.CAT_04 * m(7);
      US_CATEGORY_WEIGHTS.CAT_05 = US_BASE_CATEGORY_WEIGHTS.CAT_05 * m(8);
      US_CATEGORY_WEIGHTS.CAT_06 = US_BASE_CATEGORY_WEIGHTS.CAT_06 * m(8);
      US_CATEGORY_WEIGHTS.CAT_10 = US_BASE_CATEGORY_WEIGHTS.CAT_10 * m(9);
      US_CATEGORY_WEIGHTS.CAT_18 = US_BASE_CATEGORY_WEIGHTS.CAT_18 * m(9);
      US_CATEGORY_WEIGHTS.CAT_19 = US_BASE_CATEGORY_WEIGHTS.CAT_19 * m(9);
      US_CATEGORY_WEIGHTS.CAT_13 = US_BASE_CATEGORY_WEIGHTS.CAT_13 * m(10);
      US_CATEGORY_WEIGHTS.CAT_21 = US_BASE_CATEGORY_WEIGHTS.CAT_21 * m(11);
      US_CATEGORY_WEIGHTS.CAT_17 = US_BASE_CATEGORY_WEIGHTS.CAT_17 * m(12);
      US_CATEGORY_WEIGHTS.CAT_20 = US_BASE_CATEGORY_WEIGHTS.CAT_20 * m(12);
      US_CATEGORY_D0.CAT_11 = US_BASE_CATEGORY_D0.CAT_11 * m(13);
    }
    if (tacticalCmd && tacticalCmd.active) {
      rlTacticalMove.active = true;
      rlTacticalMove.forwardBack = Math.max(-1, Math.min(1, Number(tacticalCmd.forwardBack) || 0));
      rlTacticalMove.leftRight = Math.max(-1, Math.min(1, Number(tacticalCmd.leftRight) || 0));
      rlTacticalMove.stepScale = Math.max(0, Math.min(1, Number(tacticalCmd.stepScale) ?? 0.5));
      rlTacticalMove.healBias = Math.max(-1, Math.min(1, Number(tacticalCmd.healBias) || 0));
    } else {
      rlTacticalMove.active = false;
      rlTacticalMove.forwardBack = 0;
      rlTacticalMove.leftRight = 0;
      rlTacticalMove.stepScale = 0.5;
      rlTacticalMove.healBias = 0;
    }
  }

  function applyRlMultipliers(mults) {
    applyRlControl(mults, null);
  }

  function drainRaf(now) {
    const count = rafQueue.length;
    for (let i = 0; i < count; i++) {
      const fn = rafQueue.shift();
      if (typeof fn === 'function') {
        try {
          fn(now);
        } catch (_) {}
      }
    }
  }

  return {
    config,
    state,
    window,
    SURVEV_GLOBAL,
    saveConfig,
    setCombatMode,
    shSetHunterMode,
    applyRlControl,
    applyRlMultipliers,
    reset() {
      restoreBaseRlWeights();
      resetObstacleCache();
      resetKinematicsState();
      resetAimControllerState();
      resetBulletTrajectoryState();
      resetRicochetState();
      resetFullAssistCache();
      resetAllAutoOnNewMatch();
      resetBotInteraction();
      releaseAutoFire();
      releaseManualEvadeIfNeeded();
      state.projectileTrackers.clear();
      try { window.__SURVEV_MELEE_ASSIST_API__?.stopPursuit?.(); } catch (_) {}
    },
    tick(now = performance.now()) {
      if (disposed) return false;
      const ready = resolveGameRefs();
      state.hookReady = ready;
      if (!ready) return false;
      const activePlayer = getActivePlayer();
      if (!activePlayer) return false;
      const kin = updateLocalKinematics(now);
      if (!kin) {
        disengageAllAutoBot();
        releaseAutoFire();
        releaseManualEvadeIfNeeded();
        return false;
      }
      const sense = aiReadSelfSense(now);
      if (!sense) return false;
      const activeGunDef = sense.activeSlot <= 1 && sense.activeGun ? sense.activeGun.def : null;
      const enemies = collectEnemies(now, activeGunDef);

      updateRicochetPrediction(enemies, sense, now);
      updateEnemySightAndEvade(enemies);
      updateFullAssistTargeting(enemies, sense, now);
      updateAllAutomaticTargeting(sense, enemies, now);
      resolveDecisiveHoverAutoAim(enemies, sense, now);
      updateBulletTrajectoryAndObstruction(sense);
      updateAllAutomaticActions(sense, now);
      updateFullAssistFiring(sense);
      updateAutoFire(enemies, sense, now);
      checkAutoReload(sense);
      updateAutoLoot(sense, now);
      updateBotInteraction(sense, enemies, now);
      drainRaf(now);
      return true;
    },
    dispose() {
      disposed = true;
      rafQueue.length = 0;
      releaseAutoFire();
      releaseManualEvadeIfNeeded();
      releaseBotMoveKeys();
      try { window.__SURVEV_MELEE_ASSIST_API__?.stopPursuit?.(); } catch (_) {}
    },
  };
}
"""

    output = header + "".join(chunks) + api_exposure + "".join(companion_chunks) + footer
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(output)

    if not validate_syntax_balance(output, "extensionBrainFactory.mjs"):
        sys.exit(1)

    print(
        f"Wrote {OUT_PATH} ({os.path.getsize(OUT_PATH)} bytes, {included} modules, {total_lines} source lines)"
    )


if __name__ == "__main__":
    main()
