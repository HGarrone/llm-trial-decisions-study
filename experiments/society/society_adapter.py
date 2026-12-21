"""PAI-Society come problema di decisione: Ada sceglie macro-azioni, Bruno gioca l'euristica.

Ogni macro-azione gioca uno o piu' turni del mondo; dopo ogni macro-azione l'adattatore
restituisce uno stato di 5 numeri tra 0 e 10 (VARIABLES).
"""

from __future__ import annotations

import copy
import random

import numpy as np

import os
import sys
from pathlib import Path

SOCIETY_HOME = Path(os.environ.get("SOCIETY_HOME", "E:/AI/PAI_CORE/society"))   # the PAI-Society code (not in this repo)
for _p in (SOCIETY_HOME / "src", SOCIETY_HOME / "tools", SOCIETY_HOME.parent / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import scenari as scenari_src  # noqa: E402  (PAI-Society tools/scenari.py)
from grid import DIRS, add, adjacent
from society.world import World, load_roster
from society.policies import EuristicaPolicy, Experience

VARIABLES = ["distance to the prize", "distance to the tool", "me at the tool",
               "partner at the tool", "prize taken"]
MACROS = [
    ("go_lever", "go to the nearest free lever"),
    ("pull", "stay on the lever and pull it"),
    ("go_boulder", "go next to the boulder"),
    ("push", "push the boulder out of the way"),
    ("go_prize", "go to the prize"),
    ("call", "call the partner to come and help"),
    ("wait", "wait for the partner"),
    ("go_partner", "go next to the partner"),
]
GOAL = {"conds": [["prize taken", ">=", 5.0]]}


def scenarios() -> dict:
    base = scenari_src.scenari()
    masso_leva = copy.deepcopy(base["leva_doppia"])
    masso_leva["cose"] += [
        {"kind": "muro", "pos": [0, 6]}, {"kind": "muro", "pos": [2, 6]}, {"kind": "muro", "pos": [1, 7]},
        {"kind": "masso", "pos": [1, 5], "peso": 1},
    ]
    return {"leva_doppia": base["leva_doppia"], "masso_pesante": base["masso_pesante"],
            "masso_leva": masso_leva}


def _manhattan(a, b) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class SocietyEnv:
    def __init__(self, scenario: dict, roster: dict, turni_max: int = 80):
        self.scenario = scenario
        self.roster = roster
        self.turni_max = turni_max

    def reset(self, seed: int) -> np.ndarray:
        self.w = World.from_json(self.scenario, self.roster, turni_max=self.turni_max,
                                 drift=-1, req_ttl=6, seed=seed)
        agents = list(self.w.agents.values())
        self.ada, self.bruno = agents[0], agents[1]
        self.partner_policy = EuristicaPolicy(random.Random(seed))
        self.exp = Experience(None)
        rng = random.Random(1_000_000 + seed)
        orig = self.ada.pos
        candidates = []
        for x in range(self.w.grid.w):
            for y in range(self.w.grid.h):
                p = (x, y)
                if _manhattan(orig, p) in (1, 2) and self.w.free(p) \
                        and self.w.grid.steps_to(orig, p, self.w.blocked()) is not None:
                    candidates.append(p)
        candidates.sort()
        candidates.append(orig)
        self.ada.pos = rng.choice(candidates)
        return self.state()

    # ------------------------------------------------------------------ aiuti
    def turn(self, ada_option) -> None:
        w = self.w
        bruno_choice = self.partner_policy.decide(w, self.bruno, w.options(self.bruno), self.exp)
        w.step({self.ada.name: ada_option, self.bruno.name: bruno_choice})

    def option(self, key):
        return next((o for o in self.w.options(self.ada) if o.key == key), None)

    def still(self):
        o = self.option("aspetta")
        return o if o is not None else self.w.options(self.ada)[0]

    def free_lever(self):
        w, ada = self.w, self.ada
        best, bd = None, None
        for t in w.things.values():
            if t.kind == "leva" and not w.group_done(t.gruppo):
                if w.agent_at(t.pos) not in (None, ada):
                    continue
                s = w.steps(ada, t)
                if s is not None and (bd is None or s < bd):
                    best, bd = t, s
        return best

    def boulder(self):
        w, ada = self.w, self.ada
        best, bd = None, None
        for t in w.things.values():
            if t.kind == "masso" and t.peso > 0:
                s = w.grid.steps_to(ada.pos, t.pos, w.blocked(), adjacent_ok=True)
                if s is not None and (bd is None or s < bd):
                    best, bd = t, s
        return best

    def prize(self):
        ada = self.ada
        prizes = [t for t in self.w.things.values() if t.kind == "premio"]
        if not prizes:
            return None
        return min(prizes, key=lambda t: _manhattan(ada.pos, t.pos))

    def walk(self, t, cap: int) -> None:
        for _ in range(cap):
            if self.done():
                return
            o = self.partner_policy.step_toward(self.w, self.ada, t, self.w.options(self.ada))
            if o is None:
                return
            self.turn(o)

    # ------------------------------------------------------------------ spinta
    def push_direction(self, m) -> str | None:
        w, ada = self.w, self.ada
        blk = w.blocked()
        targets = [t for t in w.things.values()
                   if (t.kind == "leva" and not w.group_done(t.gruppo))
                   or (t.kind == "premio" and w.open_prize(t))]
        for dname in sorted(DIRS):
            if self.option(f"spingi_{m.id}_{dname}") is None:
                continue
            dest = add(m.pos, DIRS[dname])
            nb = (blk - {m.pos}) | {dest}
            if any(w.grid.steps_to(ada.pos, t.pos, blk) is None
                   and w.grid.steps_to(ada.pos, t.pos, nb) is not None for t in targets):
                return dname
        o = self.partner_policy.push_dir(w, ada, m)
        if o is None:
            return None
        return o[len(f"spingi_{m.id}_"):]

    # ------------------------------------------------------------------ step
    def step(self, k: int) -> np.ndarray:
        w, ada, bruno = self.w, self.ada, self.bruno
        if k == 0:                                          # go_lever
            for _ in range(12):
                if self.done():
                    break
                t = self.free_lever()
                if t is None:
                    self.turn(self.still())
                    break
                if ada.pos == t.pos:
                    break
                self.walk(t, 1)
        elif k == 1:                                        # pull
            for i in range(4):
                if self.done():
                    break
                on = next((t for t in w.at(ada.pos) if t.kind == "leva"
                           and not w.group_done(t.gruppo)), None)
                if on is None:                              # not on a lever (or the door just opened)
                    if i == 0:
                        self.turn(self.still())
                    break
                if w.group_done(on.gruppo):
                    break
                o = self.option("tira")
                if o is None:
                    self.turn(self.still())
                    break
                self.turn(o)
        elif k == 2:                                        # go_boulder
            for _ in range(12):
                if self.done():
                    break
                t = self.boulder()
                if t is None:
                    self.turn(self.still())
                    break
                if adjacent(ada.pos, t.pos):
                    break
                self.walk(t, 1)
        elif k == 3:                                        # push
            for _ in range(3):
                if self.done():
                    break
                m = next((t for t in w.things.values()
                          if t.kind == "masso" and t.peso > 0 and adjacent(ada.pos, t.pos)), None)
                if m is None:
                    self.turn(self.still())
                    break
                d = self.push_direction(m)
                if d is None:
                    self.turn(self.still())
                    break
                o = self.option(f"spingi_{m.id}_{d}")
                if o is None:
                    self.turn(self.still())
                    break
                old = m.pos
                self.turn(o)
                if m.pos != old:
                    break
        elif k == 4:                                        # go_prize
            for _ in range(12):
                if self.done():
                    break
                p = self.prize()
                if p is None:
                    break
                self.walk(p, 1)
        elif k == 5:                                        # call
            if self.done():
                return self.state()
            o = self.option(f"chiama_{bruno.name}")
            self.turn(o if o is not None else self.still())
        elif k == 6:                                        # wait
            for _ in range(2):
                if self.done():
                    break
                self.turn(self.still())
        elif k == 7:                                        # go_partner
            for _ in range(12):
                if self.done():
                    break
                if adjacent(ada.pos, bruno.pos):
                    break
                self.walk(bruno, 1)
        return self.state()

    # ------------------------------------------------------------------ stato
    def state(self) -> np.ndarray:
        w, ada, bruno = self.w, self.ada, self.bruno
        prizes = [t for t in w.things.values() if t.kind == "premio"]
        # 0: distanza dal premio
        if not prizes:
            d_prize = 0.0
        else:
            opens = [w.grid.steps_to(ada.pos, p.pos, w.blocked()) for p in prizes if w.open_prize(p)]
            opens = [s for s in opens if s is not None]
            d_prize = float(min(min(opens), 10)) if opens else 10.0
        # 1: distanza dal tool (leva di gruppo non scattato o masso)
        tools = []
        for t in w.things.values():
            if t.kind == "leva" and not w.group_done(t.gruppo):
                s = w.steps(ada, t)
                if s is not None:
                    tools.append(s)
            elif t.kind == "masso" and t.peso > 0:
                s = w.grid.steps_to(ada.pos, t.pos, w.blocked(), adjacent_ok=True)
                if s is not None:
                    tools.append(s)
        d_tool = float(min(min(tools), 10)) if tools else 10.0
        # 2/3: chi e' sul tool
        def at_tool(a):
            if any(t.kind == "leva" and not w.group_done(t.gruppo) for t in w.at(a.pos)):
                return True
            return any(t.kind == "masso" and t.peso > 0 and adjacent(a.pos, t.pos)
                       for t in w.things.values())
        # 4: premio preso
        taken = 10.0 if not prizes else 0.0
        return np.array([d_prize, d_tool, 10.0 if at_tool(ada) else 0.0,
                         10.0 if at_tool(bruno) else 0.0, taken], dtype=float)

    def done(self) -> bool:
        return self.success() or self.w.tick >= self.w.turni_max

    def success(self) -> bool:
        return not any(t.kind == "premio" for t in self.w.things.values())


def heuristic_episode(scenario, roster, seed, turni_max: int = 80):
    env = SocietyEnv(scenario, roster, turni_max)
    env.reset(seed)
    ada_policy = EuristicaPolicy(random.Random(seed + 500_000))
    ada_exp = Experience(None)
    while not env.done():
        w = env.w
        ada_choice = ada_policy.decide(w, env.ada, w.options(env.ada), ada_exp)
        bruno_choice = env.partner_policy.decide(w, env.bruno, w.options(env.bruno), env.exp)
        w.step({env.ada.name: ada_choice, env.bruno.name: bruno_choice})
    return env.success(), env.w.tick