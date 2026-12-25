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
BOT_CORE_DIR = os.path.abspath(os.path.join(ROOT_DIR, "..", "survev_bot_core"))
if BOT_CORE_DIR not in sys.path:
    sys.path.insert(0, BOT_CORE_DIR)
from brainCorePatches import (  # noqa: E402
    NAVIGATOR_PATH as SHARED_NAVIGATOR_PATH,
    load_physics_contract_js,
    patch_shared_physics_and_actuators,
)
_EXT_ENV = os.environ.get("SURVEV_EXT_DIR")
if _EXT_ENV:
    EXT_ROOT = os.path.abspath(_EXT_ENV)
else:
    EXT_ROOT = next(
        (
            os.path.abspath(p)
            for p in (
                os.path.join(ROOT_DIR, "..", "survev_freefireaim_extension"),
                os.path.join(ROOT_DIR, "..", "..", "survev_freefireaim_extension"),
            )
            if os.path.isdir(p)
        ),
        os.path.abspath(os.path.join(ROOT_DIR, "..", "..", "survev_freefireaim_extension")),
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


def patch_rl_v3_modules(rel: str, code: str) -> str:
    if rel == "src/core/hooks.js":
        ping_old = "const SUPPORT_PING_TYPES = new Set(['ping_danger', 'ping_coming']);"
        assert ping_old in code, "Missing SUPPORT_PING_TYPES anchor"
        code = code.replace(
            ping_old,
            "const SUPPORT_PING_TYPES = new Set(['ping_danger', 'ping_coming', 'ping_help']);",
            1,
        )

    elif rel == "src/ai/brain.js":
        tgt_anchor = "function updateAllAutomaticTargeting(sense, enemies, now = performance.now()) {"
        assert tgt_anchor in code, "Missing updateAllAutomaticTargeting anchor"
        helper_fn = """function rlExtractBoxBounds(b) {
  const bnd = b && (b.bounds || b.boundingBox || b.collider);
  if (!bnd) return null;
  if (bnd.min && bnd.max) return bnd;
  if (typeof bnd.minX === 'number') {
    return { min: { x: bnd.minX, y: bnd.minY }, max: { x: bnd.maxX, y: bnd.maxY } };
  }
  return null;
}

function buildRlV3Candidates(ctx, preEval) {
  const localPos = ctx.localPos;
  const playerLayer = ctx.playerLayer || 0;
  const sense = ctx.sense;
  const now = ctx.now;
  const maxRange = 48.0;

  // 1. Top-6 Loot Candidates
  const lootRaw = [];
  const allLoots = Array.isArray(ctx.allLoots) ? ctx.allLoots : [];
  for (let i = 0; i < allLoots.length; i++) {
    const l = allLoots[i];
    if (!l || !l.active || !l.pos) continue;
    const key = `loot_${l.__id}`;
    if (wmIsUnreachable(key, now)) continue;
    if (!sense.gas?.inGas && !wmIsPointSafeFromGas(l.pos, sense.gas, 4.0)) continue;
    const d = Math.hypot(l.pos.x - localPos.x, l.pos.y - localPos.y);
    if (d > maxRange) continue;
    const ev = pmEvalGroundLoot(l, sense, localPos, ctx.nearestEnemyDist, allLoots, now);
    if (!ev || ev.rawDeltaV <= 0) continue;
    const layer = typeof l.layer === 'number' ? l.layer : 0;
    const diffFloor = !isSameLayer(layer, playerLayer);
    const blocked = diffFloor ? 1 : (d > 2.8 && checkBulletObstacleIntersection(localPos, l.pos, playerLayer) ? 1 : 0);
    const val = (ev.rawDeltaV * ev.weight) * (1 / (1 + (d + (blocked ? 6 : 0)) / 36));
    lootRaw.push({
      id: l.__id,
      key,
      cat: ev.cat,
      lootRef: l,
      ev,
      pos: { x: l.pos.x, y: l.pos.y },
      layer,
      isSameFloor: !diffFloor,
      dx: (l.pos.x - localPos.x) / maxRange,
      dy: (l.pos.y - localPos.y) / maxRange,
      dist: d,
      scoreNorm: clamp((ev.rawDeltaV * ev.weight) / 220, 0, 1),
      blocked,
      equipSlotBeforeLoot: ev.equipSlotBeforeLoot ?? null,
      label: ev.label || 'LOOT',
      modeLabel: ev.cat === 'CAT_07' || ev.cat === 'CAT_08' ? 'MEDS' : 'LOOTING',
      _sortScore: val,
    });
  }
  lootRaw.sort((a, b) => b._sortScore - a._sortScore);
  const lootSlots = lootRaw.slice(0, 6);

  // 2. Top-4 Break / Puzzle / Airdrop-Unlock / Potato Candidates
  const breakRaw = [];
  const obsList = Array.isArray(ctx.obstacles) ? ctx.obstacles : [];
  const bldsAll = Array.isArray(ctx.buildings) ? ctx.buildings : [];
  const emittedPuzzleBtnIds = new Set();
  const isWoodsMap = !!(sense.map && String(sense.map.name || '').toLowerCase().includes('woods'));

  // 2a. Exact next-step puzzle buttons via SURVEV_PUZZLE_DB (Hydra, Club, Egg, Storm, Eye...)
  for (let i = 0; i < bldsAll.length; i++) {
    const b = bldsAll[i];
    const pz = usResolveNextPuzzleTarget(b, obsList, isWoodsMap);
    if (!pz || !pz.obs || !pz.obs.pos) continue;
    const o = pz.obs;
    const d = Math.hypot(o.pos.x - localPos.x, o.pos.y - localPos.y);
    if (d > maxRange) continue;
    const layer = typeof o.layer === 'number' ? o.layer : 0;
    const diffFloor = !isSameLayer(layer, playerLayer);
    if (diffFloor && d > 24.0) continue;
    const key = `puzzle_${o.__id}`;
    if (wmIsUnreachable(key, now)) continue;
    if (!sense.gas?.inGas && !wmIsPointSafeFromGas(o.pos, sense.gas, 5.0)) continue;
    const rawVal = pz.stepIdx > 1 ? 96 : 84;
    const blocked = diffFloor ? 1 : (d > 3.5 && checkBulletObstacleIntersection(localPos, o.pos, playerLayer, o) ? 1 : 0);
    const val = rawVal * (1 / (1 + (d + (blocked ? 6 : 0)) / 32)) * (diffFloor ? 0.42 : 1.0);
    emittedPuzzleBtnIds.add(o.__id);
    breakRaw.push({
      id: o.__id,
      key,
      kind: 'puzzle',
      subKind: 'puzzle_step',
      adState: null,
      obsRef: o,
      buildingRef: b,
      pos: { x: o.pos.x, y: o.pos.y },
      layer,
      isSameFloor: !diffFloor,
      dx: (o.pos.x - localPos.x) / maxRange,
      dy: (o.pos.y - localPos.y) / maxRange,
      dist: d,
      valueNorm: clamp(rawVal / 120, 0, 1),
      blocked,
      label: `PUZZLE ${pz.stepIdx}/${pz.totalSteps}: ${String(pz.pieceName || 'BTN').toUpperCase()}`,
      modeLabel: 'PUZZLE',
      _sortScore: val,
    });
  }

  for (let i = 0; i < obsList.length; i++) {
    const o = obsList[i];
    if (!o || !o.active || o.dead || !o.pos) continue;
    if (emittedPuzzleBtnIds.has(o.__id)) continue;
    const d = Math.hypot(o.pos.x - localPos.x, o.pos.y - localPos.y);
    if (d > maxRange) continue;
    const layer = typeof o.layer === 'number' ? o.layer : 0;
    const diffFloor = !isSameLayer(layer, playerLayer);
    let kind = null;
    let key = null;
    let rawVal = 0;
    let subKind = '';
    let adState = null;

    const adUnlock = usIsAirdropUnlockObstacle(o);
    if (adUnlock) {
      kind = 'airdrop_unlock';
      key = `ad_unlock_${o.__id}`;
      rawVal = 115;
      adState = adUnlock;
    } else if (usIsDoorOpenButton(o)) {
      kind = 'puzzle';
      key = `puzzle_${o.__id}`;
      rawVal = 78;
    } else if (o.isButton && !o.isPuzzlePiece && o.button && o.button.canUse && !o.button.onOff) {
      kind = 'puzzle';
      key = `puzzle_${o.__id}`;
      rawVal = 78;
    } else if (canMeleeBreakObstacle(o)) {
      const cMeta = usClassifyContainer(o);
      if (cMeta && cMeta.baseScore > 0) {
        kind = 'container';
        key = `obs_${o.__id}`;
        rawVal = cMeta.baseScore;
        subKind = cMeta.kind;
      }
    }
    if (!kind || !key) continue;
    if (wmIsUnreachable(key, now)) continue;
    if (!sense.gas?.inGas && !wmIsPointSafeFromGas(o.pos, sense.gas, 5.0)) continue;
    const blocked = diffFloor ? 1 : (d > 3.5 && checkBulletObstacleIntersection(localPos, o.pos, playerLayer, o) ? 1 : 0);
    const val = rawVal * (1 / (1 + (d + (blocked ? 6 : 0)) / 32));
    breakRaw.push({
      id: o.__id,
      key,
      kind,
      subKind,
      adState,
      obsRef: o,
      pos: { x: o.pos.x, y: o.pos.y },
      layer,
      isSameFloor: !diffFloor,
      dx: (o.pos.x - localPos.x) / maxRange,
      dy: (o.pos.y - localPos.y) / maxRange,
      dist: d,
      valueNorm: clamp(rawVal / 120, 0, 1),
      blocked,
      label: kind === 'airdrop_unlock' ? 'OPEN AIRDROP' : (kind === 'puzzle' ? 'PUZZLE' : `BREAK ${String(o.type || 'CRATE').toUpperCase()}`),
      modeLabel: kind === 'airdrop_unlock' ? 'AIRDROP' : (kind === 'puzzle' ? 'PUZZLE' : 'FARMING'),
      _sortScore: val,
    });
  }
  breakRaw.sort((a, b) => b._sortScore - a._sortScore);
  const breakSlots = breakRaw.slice(0, 4);

  // 3. Exit / Underground Bunker Stairs Escape Candidate
  let exitStop = wmUpdateAndGetBuildingEscape(ctx);
  const inBunker = (playerLayer & 1) === 1 || playerLayer >= 2;
  let insideAnyBuilding = inBunker;
  if (!exitStop) {
    const blds = Array.isArray(ctx.buildings) ? ctx.buildings : [];
    let curBld = null;
    for (let i = 0; i < blds.length; i++) {
      const b = blds[i];
      if (!pcIsBuildingOnPlayerLayer(b, playerLayer)) continue;
      const bnd = rlExtractBoxBounds(b);
      if (!bnd) continue;
      if (localPos.x >= bnd.min.x - 0.5 && localPos.x <= bnd.max.x + 0.5 && localPos.y >= bnd.min.y - 0.5 && localPos.y <= bnd.max.y + 0.5) {
        curBld = b;
        insideAnyBuilding = true;
        break;
      }
    }
    if (inBunker || curBld) {
      const safeC = sense.gas?.safeCenter || { x: (sense.map?.width || 512) * 0.5, y: (sense.map?.height || 512) * 0.5 };
      const ang = Math.atan2(safeC.y - localPos.y, safeC.x - localPos.x);
      const mapW = sense.map?.width || 512;
      const mapH = sense.map?.height || 512;
      const outPos = {
        x: clamp(localPos.x + Math.cos(ang) * 24, 10, mapW - 10),
        y: clamp(localPos.y + Math.sin(ang) * 24, 10, mapH - 10),
      };
      exitStop = {
        key: curBld ? `exit_bld_${curBld.__id}` : 'exit_bunker_surface',
        pos: outPos,
        layer: 0,
        escapeWaypoints: null,
        forcedByStuck: false,
        buildingType: curBld?.type || 'bunker',
      };
    }
  }
  const exitInfo = exitStop && exitStop.pos
    ? {
        hasExit: true,
        inBunkerOrBuilding: insideAnyBuilding || inBunker || !!exitStop.forcedByStuck,
        dx: clamp((exitStop.pos.x - localPos.x) / maxRange, -1, 1),
        dy: clamp((exitStop.pos.y - localPos.y) / maxRange, -1, 1),
        distNorm: clamp(Math.hypot(exitStop.pos.x - localPos.x, exitStop.pos.y - localPos.y) / maxRange, 0, 1),
        stop: {
          key: exitStop.key,
          cat: 'CAT_17',
          kind: 'escape_building',
          pos: { x: exitStop.pos.x, y: exitStop.pos.y },
          layer: typeof exitStop.layer === 'number' ? exitStop.layer : 0,
          escapeWaypoints: exitStop.escapeWaypoints || null,
          forcedByStuck: !!exitStop.forcedByStuck,
          isSameFloor: isSameLayer(typeof exitStop.layer === 'number' ? exitStop.layer : 0, playerLayer),
          priority: 85,
          label: 'RL EXIT / STAIRS',
          modeLabel: 'EXIT',
        },
      }
    : { hasExit: false, inBunkerOrBuilding: inBunker, dx: 0, dy: 0, distNorm: 0, stop: null };

  // 4. Team Revive / Ping Support Candidate
  const { downedTeammates } = wmCollectTeammates(sense.player, localPos, playerLayer);
  let teamStop = null;
  let isRevive = false;
  for (let i = 0; i < downedTeammates.length; i++) {
    const tm = downedTeammates[i];
    if (!tm || !tm.pos) continue;
    if (tm.actionType === 4 && !sense.isReviving) continue;
    const tKey = `revive_${tm.id}`;
    if (wmIsUnreachable(tKey, now)) continue;
    teamStop = {
      key: tKey,
      cat: 'CAT_23',
      kind: 'revive_teammate',
      teammateId: tm.id,
      pos: { x: tm.pos.x, y: tm.pos.y },
      layer: tm.layer,
      dist: tm.dist,
      priority: 120,
      label: sense.isReviving ? 'REVIVING TEAMMATE' : 'RL REVIVE',
      modeLabel: sense.isReviving ? 'REVIVING' : 'REVIVE',
    };
    isRevive = true;
    break;
  }
  if (!teamStop) {
    const teamPings = getActiveTeamPings(sense.player?.__id, now, 14000);
    for (let i = 0; i < teamPings.length; i++) {
      const ping = teamPings[i];
      if (!ping || !ping.pos) continue;
      const pKey = `ping_${ping.id}`;
      if (wmIsPingHandled(pKey, now, ping.pos) || wmIsUnreachable(pKey, now)) continue;
      teamStop = {
        key: pKey,
        cat: 'CAT_24',
        kind: 'team_ping_support',
        pingType: ping.type,
        pingKey: pKey,
        pos: { x: ping.pos.x, y: ping.pos.y },
        layer: 0,
        dist: Math.hypot(ping.pos.x - localPos.x, ping.pos.y - localPos.y),
        priority: 95,
        label: ping.type === 'ping_help' ? 'RL HELP PING' : 'RL SUPPORT PING',
        modeLabel: 'SUPPORT',
      };
      break;
    }
  }
  const teamInfo = teamStop
    ? {
        hasTeam: true,
        isRevive,
        dx: clamp((teamStop.pos.x - localPos.x) / 90, -1, 1),
        dy: clamp((teamStop.pos.y - localPos.y) / 90, -1, 1),
        distNorm: clamp((teamStop.dist || 0) / 90, 0, 1),
        stop: teamStop,
      }
    : { hasTeam: false, isRevive: false, dx: 0, dy: 0, distNorm: 0, stop: null };

  return {
    lootSlots,
    breakSlots,
    exitInfo,
    teamInfo,
    inBunker,
    inGas: !!sense.gas?.inGas,
  };
}

function buildRlV3MoveOrder(ctx, preEval, v3Cand) {
  const { sense, localPos, playerLayer, enemies, hazards } = ctx;
  const mapW = sense.map?.width || 512;
  const mapH = sense.map?.height || 512;

  let enemyHasDirectLOS = false;
  if (Array.isArray(enemies)) {
    for (let i = 0; i < enemies.length; i++) {
      const e = enemies[i];
      if (!e || !e.sameLayer || e.isDowned || !e.pos || e.dist > 46) continue;
      if (!checkBulletObstacleIntersection(e.pos, localPos, playerLayer)) {
        enemyHasDirectLOS = true;
        break;
      }
    }
  }

  let activeStop = null;
  if (sense.isDowned) {
    const { aliveTeammates } = wmCollectTeammates(sense.player, localPos, playerLayer);
    const cov = wmFindSafeRedCoverTowardTeammate(localPos, playerLayer, aliveTeammates[0] || null, enemies, sense, ctx.now);
    const pos = cov && cov.pos ? cov.pos : (aliveTeammates[0]?.pos || localPos);
    activeStop = {
      key: 'rl_downed_crawl',
      cat: 'CAT_22',
      kind: 'downed_crawl',
      pos: { x: pos.x, y: pos.y },
      layer: cov && typeof cov.layer === 'number' ? cov.layer : playerLayer,
      isSheltered: !!(cov && cov.isSheltered),
      priority: 300,
      label: 'DOWNED CRAWL',
      modeLabel: 'DOWNED',
    };
  } else if (Array.isArray(hazards) && hazards.length > 0) {
    const h = hazards[0];
    const ang = Math.atan2(localPos.y - h.pos.y, localPos.x - h.pos.x);
    activeStop = {
      key: `rl_hazard_${h.id}`,
      cat: 'CAT_14',
      kind: 'hazard',
      hazardId: h.id,
      pos: { x: clamp(localPos.x + Math.cos(ang) * 14, 10, mapW - 10), y: clamp(localPos.y + Math.sin(ang) * 14, 10, mapH - 10) },
      layer: playerLayer,
      priority: 250,
      label: 'DODGE GRENADE',
      modeLabel: 'EVADE',
    };
  } else {
    const cmd = rlCommander.cmd | 0;
    const tid = rlCommander.targetEntityId || 0;
    if (cmd >= 1 && cmd <= 6) {
      let slot = tid ? v3Cand.lootSlots.find((s) => s.id === tid) : null;
      if (!slot) slot = v3Cand.lootSlots[cmd - 1] || null;
      if (slot && slot.lootRef && slot.lootRef.active) {
        activeStop = {
          key: slot.key,
          cat: slot.cat,
          kind: 'loot',
          lootRef: slot.lootRef,
          pos: { x: slot.pos.x, y: slot.pos.y },
          layer: slot.layer,
          equipSlotBeforeLoot: slot.equipSlotBeforeLoot,
          priority: 80,
          label: slot.label,
          modeLabel: slot.modeLabel,
        };
      }
    } else if (cmd >= 7 && cmd <= 10) {
      let slot = tid ? v3Cand.breakSlots.find((s) => s.id === tid) : null;
      if (!slot) slot = v3Cand.breakSlots[cmd - 7] || null;
      if (slot && slot.obsRef && slot.obsRef.active && !slot.obsRef.dead) {
        activeStop = {
          key: slot.key,
          cat: slot.kind === 'airdrop_unlock' ? 'CAT_21' : (slot.kind === 'puzzle' ? 'CAT_19' : 'CAT_10'),
          kind: slot.kind,
          subKind: slot.subKind,
          adState: slot.adState,
          obsRef: slot.obsRef,
          pos: { x: slot.pos.x, y: slot.pos.y },
          layer: slot.layer,
          priority: 75,
          label: slot.label,
          modeLabel: slot.modeLabel,
        };
      }
    } else if (cmd === 11) {
      if (v3Cand.exitInfo && v3Cand.exitInfo.stop) {
        activeStop = v3Cand.exitInfo.stop;
      }
    } else if (cmd === 12) {
      if (v3Cand.teamInfo && v3Cand.teamInfo.stop) {
        activeStop = v3Cand.teamInfo.stop;
      }
    }

    if (!activeStop) {
      const dx = rlCommander.moveDx || 0;
      const dy = rlCommander.moveDy || 0;
      const mag = Math.hypot(dx, dy);
      const wantsMove = cmd === 0 && mag >= 0.08;
      const stepDist = 32.0;
      const targetPos = wantsMove
        ? {
            x: clamp(localPos.x + dx * stepDist, 8, Math.max(16, mapW - 8)),
            y: clamp(localPos.y + dy * stepDist, 8, Math.max(16, mapH - 8)),
          }
        : { x: localPos.x, y: localPos.y };
      activeStop = {
        key: 'rl_move',
        cat: 'RL_MOVE',
        kind: 'rl_move',
        pos: targetPos,
        layer: playerLayer,
        wantsMove,
        ignoreGas: !!v3Cand.inGas,
        priority: 70,
        label: wantsMove ? 'RL MOVE' : 'RL HOLD',
        modeLabel: enemyHasDirectLOS || (ctx.nearestEnemyDist < 50) ? 'COMBAT' : (v3Cand.inGas ? 'GAS' : 'MOVE'),
      };
    }
  }

  return {
    activeStop,
    modeLabel: activeStop?.modeLabel || 'IDLE',
    goalLabel: activeStop?.label || '',
    enemyHasDirectLOS,
  };
}

function updateAllAutomaticTargeting(sense, enemies, now = performance.now()) {"""
        code = code.replace(tgt_anchor, helper_fn, 1)

        plan_old = """  const canReuseMatrix = !!(
    brainCachedMatrix &&
    (now - brainCachedMatrixAt) < 75 &&
    ctx.hazards.length === 0 &&
    brainLastHazardCount === 0 &&
    ctx.outOfAmmoNeedRetreat === brainLastOutOfAmmo &&
    !!shState.retaliating === brainLastShRetaliating &&
    (shState.sparedCount || 0) === brainLastSparedCount &&
    ctx.stickyKey !== null &&
    ctx.stickyKey === brainLastStickyKey &&
    !preEval.tookRecentDamage &&
    !preEval.meleeOverrideActive &&
    !sense.isDowned &&
    !sense.isReviving &&
    !sense.gas?.inGas
  );

  if (canReuseMatrix) {
    const goals = brainCachedMatrix.rankedGoals || [];
    for (let i = 0; i < goals.length; i++) {
      const g = goals[i];
      if (g && g.cat === 'CAT_11' && g.enemy && Array.isArray(effectiveEnemies)) {
        const liveE = effectiveEnemies.find((e) => e.id === g.enemy.id);
        if (liveE) {
          g.enemy = liveE;
          g.pos = { x: liveE.pos.x, y: liveE.pos.y };
          g.dist = liveE.dist;
          g.layer = liveE.layer;
          g.isSameFloor = !!liveE.sameLayer;
        }
      }
    }
  } else {
    brainCachedMatrix = pmBuildGoalPriorityMatrix(ctx, ctx.stickyKey);
    brainCachedMatrixAt = now;
    brainLastHazardCount = ctx.hazards.length;
    brainLastOutOfAmmo = ctx.outOfAmmoNeedRetreat;
    brainLastShRetaliating = !!shState.retaliating;
    brainLastSparedCount = shState.sparedCount || 0;
    brainLastStickyKey = ctx.stickyKey;
  }

  const moveOrder = tpBuildMovementOrder(brainCachedMatrix, ctx);"""
        assert plan_old in code, "Missing brainCachedMatrix/tpBuildMovementOrder block anchor"
        plan_new = """  const v3Cand = buildRlV3Candidates(ctx, preEval);
  state.lastV3Candidates = v3Cand;

  let moveOrder;
  if (rlCommander.active) {
    moveOrder = buildRlV3MoveOrder(ctx, preEval, v3Cand);
  } else {
    const canReuseMatrix = !!(
      brainCachedMatrix &&
      (now - brainCachedMatrixAt) < 75 &&
      ctx.hazards.length === 0 &&
      brainLastHazardCount === 0 &&
      ctx.outOfAmmoNeedRetreat === brainLastOutOfAmmo &&
      !!shState.retaliating === brainLastShRetaliating &&
      (shState.sparedCount || 0) === brainLastSparedCount &&
      ctx.stickyKey !== null &&
      ctx.stickyKey === brainLastStickyKey &&
      !preEval.tookRecentDamage &&
      !preEval.meleeOverrideActive &&
      !sense.isDowned &&
      !sense.isReviving &&
      !sense.gas?.inGas
    );

    if (canReuseMatrix) {
      const goals = brainCachedMatrix.rankedGoals || [];
      for (let i = 0; i < goals.length; i++) {
        const g = goals[i];
        if (g && g.cat === 'CAT_11' && g.enemy && Array.isArray(effectiveEnemies)) {
          const liveE = effectiveEnemies.find((e) => e.id === g.enemy.id);
          if (liveE) {
            g.enemy = liveE;
            g.pos = { x: liveE.pos.x, y: liveE.pos.y };
            g.dist = liveE.dist;
            g.layer = liveE.layer;
            g.isSameFloor = !!liveE.sameLayer;
          }
        }
      }
    } else {
      brainCachedMatrix = pmBuildGoalPriorityMatrix(ctx, ctx.stickyKey);
      brainCachedMatrixAt = now;
      brainLastHazardCount = ctx.hazards.length;
      brainLastOutOfAmmo = ctx.outOfAmmoNeedRetreat;
      brainLastShRetaliating = !!shState.retaliating;
      brainLastSparedCount = shState.sparedCount || 0;
      brainLastStickyKey = ctx.stickyKey;
    }

    moveOrder = tpBuildMovementOrder(brainCachedMatrix, ctx);
    state.lastTeacherMoveOrder = moveOrder;
  }"""
        code = code.replace(plan_old, plan_new, 1)

    elif rel == "src/ai/movementController.js":
        melee_old = "  if (!ctx.sense?.isDowned && !ctx.sense?.isReviving && preEval?.meleeOverrideActive && preEval?.meleeEnemy) {"
        assert melee_old in code, "Missing meleeOverrideActive anchor"
        code = code.replace(
            melee_old,
            "  if (!ctx.sense?.isDowned && !ctx.sense?.isReviving && preEval?.meleeOverrideActive && preEval?.meleeEnemy && !(rlCommander.active && combatInfo?.anyLoadedGun)) {",
            1,
        )

        loot_anchor = "  } else if (stop.kind === 'loot') {"
        assert loot_anchor in code, "Missing stop.kind === 'loot' anchor"
        rl_move_branch = """  } else if (stop.kind === 'rl_move') {
    const wantsMove = stop.wantsMove !== false;
    const nav = mcRunAStarMove(ctx, stop.pos, stop.key || 'rl_move', stop.layer, null, wantsMove, !!stop.ignoreGas);
    result = {
      navAngle: nav.angle,
      breachObstacle: nav.breachObstacle,
      unreachable: !!nav.unreachable,
      usingMeleeAssist: false,
      meleeAngle: 0,
      meleeDist: 999,
      meleeReach: 3.25,
      containerSurfDist: 999,
      containerSurfAngle: 0,
      containerWallBetween: true,
      containerObs: null
    };
  } else if (stop.kind === 'loot') {"""
        code = code.replace(loot_anchor, rl_move_branch, 1)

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
        heal_new = """  const rlHealMode = rlCommander.active ? (rlCommander.healMode | 0) : 0;
  const rlForceHeal = rlHealMode === 1;
  const rlSuppressHeal = rlHealMode === 2;
  const healBlocked = rlSuppressHeal || tookRecentDamage || now < acCancelHealUntil || enemyHasDirectLOS;
  const inSafeRetreatCover = !!(
    !enemyHasDirectLOS &&
    nearestThreatDist > 8 &&
    ((activeStop && activeStop.cat === 'CAT_12' && activeStop.hasCover) || rlForceHeal)
  );
  if (!healBlocked) {
    const hkHp = rlForceHeal ? 85 : 60;
    const bdHp = rlForceHeal ? 95 : 84;
    if (sense.hpPercent <= hkHp && sense.items.healthkit > 0 && (rlForceHeal || nearestThreatDist > 34 || inSafeRetreatCover)) {
      if (aiUseConsumable('healthkit', now)) {
        return { aimTarget: acResolveAimForUser(typeof moveRes?.navAngle === 'number' ? { mode: 'look', angle: moveRes.navAngle } : null, now) };
      }
    }
    if (sense.hpPercent <= bdHp && sense.items.bandage > 0 && (rlForceHeal || nearestThreatDist > 26 || inSafeRetreatCover)) {"""
        code = code.replace(heal_old, heal_new, 1)

    elif rel == "src/loot/autoLoot.js":
        # Allow pass-by Auto-Loot for non-swapping pickups ONLY:
        # guns when at least 1 gun slot is empty (never swap equipped guns or melee!).
        old_obj = """  // Strictly NEVER swap or pick up guns or melee weapons on pass-by Auto Loot!
  if (isGunType(id) || isMeleeType(id)) {
    return false;
  }"""
        new_obj = """  // Pass-by Auto Loot: strictly NEVER swap weapons or pick up melee;
  // allow free pass-by gun pickup ONLY when a gun slot is empty (no swap required).
  if (isMeleeType(id)) {
    return false;
  }
  if (isGunType(id)) {
    const hasEmptyGunSlot = !sense.guns?.[0]?.type || !sense.guns?.[1]?.type;
    return !!(isBotMode && hasEmptyGunSlot);
  }"""
        assert old_obj in code, "Missing autoLoot alShouldLootByObject weapon guard anchor"
        code = code.replace(old_obj, new_obj, 1)

        old_upd = """  if (closest) {
    // Never press F on guns or melee weapons during pass-by Auto Loot (even if a prompt is visible)
    if (isGunType(closest.type) || isMeleeType(closest.type)) {
      return;
    }
    if (!alShouldLootByObject(closest, sense, isBotMode)) {
      return;
    }
  }"""
        new_upd = """  if (closest) {
    // Never press F on melee weapons or when picking up a gun would swap an equipped gun
    if (isMeleeType(closest.type)) {
      return;
    }
    if (!alShouldLootByObject(closest, sense, isBotMode)) {
      return;
    }
  }"""
        assert old_upd in code, "Missing autoLoot updateAutoLoot weapon guard anchor"
        code = code.replace(old_upd, new_upd, 1)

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
        if rel == "src/ai/navigator.js":
            full = SHARED_NAVIGATOR_PATH if os.path.exists(SHARED_NAVIGATOR_PATH) else os.path.join(EXT_ROOT, rel)
        else:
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
        cleaned = patch_shared_physics_and_actuators(rel, cleaned, enable_potato=True)
        cleaned = patch_rl_v3_modules(rel, cleaned)
        chunks.append(f"\n// ==================== {rel} ====================\n{cleaned}\n")
        if rel == "src/math/hitboxes.js":
            pc_js = load_physics_contract_js(strip_module_syntax)
            chunks.append(f"\n// ==================== survev_bot_core/physicsContract.js ====================\n{pc_js}\n")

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
    if (!cmdObj) {
      setRlCommanderEnabled(false);
      return;
    }
    rlCommander.active = true;
    rlCommander.cmd = Math.max(0, Math.min(12, cmdObj.cmd | 0));
    rlCommander.moveDx = Math.max(-1, Math.min(1, Number(cmdObj.moveDx) || 0));
    rlCommander.moveDy = Math.max(-1, Math.min(1, Number(cmdObj.moveDy) || 0));
    rlCommander.healMode = Math.max(0, Math.min(2, cmdObj.healMode | 0));
    rlCommander.targetEntityId = cmdObj.targetEntityId || 0;
  }

  function getRlV3Candidates() {
    return state.lastV3Candidates || null;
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
    setRlCommanderEnabled,
    applyRlV3Command,
    getRlV3Candidates,
    reset() {
      setRlCommanderEnabled(false);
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
