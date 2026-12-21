# Study log — LLM trial decisions

The state of the study and its history. The full record of the synthetic experiments (2026-11 to 2026-12) is in the
paper (`paper/main.pdf`) and, step by step, in the original development branch (kept by the author, tag
`forecast-final`). This file starts from the separation of the study from DecideKV (2026-12-21).

## 1. To do

- [x] Synthetic worlds finished; paper written (2026-12-21).
- [x] Repository of the study created, separate from DecideKV (2026-12-21).
- [x] **Test on a real case: PAI-Society** (done, 2026-12-21; paper Section 7, `experiments/society/`). Plan agreed with the author: Ada learns, Bruno
      plays the hand-written policy; 8 macro-actions, 5 quantities 0–10, goal "prize taken"; scenarios
      `leva_doppia`, `masso_pesante` and `masso_leva` (new: a light boulder blocks Ada's lever); methods random,
      LinUCB, conjecture-ucb, refutation, packets, the hand-written policy as reference; 24 series × 100 attempts.
  - [x] Reference run of the original world (30 episodes each, Ada with the hand-written policy / at random):
        leva_doppia 30/30 / 18/30, masso_pesante 30/30 / 3/30, caccia_al_cervo 30/30 / 17/30, aiuto 30/30 / 6/30.
  - [x] Adapter `society_adapter.py` (written by Qwen4, one fix by Claude), test passed: the right macro sequence
        wins 10/10 in all three scenarios; the hand-written policy wins 10/10 in leva_doppia and 0/10 in masso_leva.
  - [x] Series runner `society_series.py` (Qwen4), Qwen4's guess `society_guess.py` (3 answers, 182 s once), measures
        (24 series × 100 attempts, series 0–23, no tuning on this world). Results below (section 2).
- [x] Paper and archive published on Zenodo as v1.0 (2026-12-21).
- [x] Real case added to the paper (Section 7, abstract, limitations, conclusion).
- [ ] Zenodo v2.0 ("New version" of the study record) with the real case.

## 2. Tests done (summary; numbers with U, k = 2)

| Test | Result | Verdict |
|---|---|---|
| Conjecture as prior (first world) | +10.9 ± 5.0 over an empty prior; robust to the order of the options | works |
| LLM choosing every action | does not learn from its trials; 114–291 ms per decision | falls short |
| 27B conjecture | +10.0 ± 6.6 over the 8B conjecture (conjecture-ucb) | works |
| Refutation of guessed rules (chain world) | 63.8 ± 14.4% against 4.9 ± 4.0% for LinUCB | works |
| Packets of actions (new series 600–623) | last 30 attempts 65.7 → 87.3% (+21.6 ± 13.8) | works |
| Conditions as nodes (third world, new series) | +11.7 ± 9.4 over packets with the true conditions; +0.4 ± 5.0 with Qwen4's guess | works if the guess is right |
| Regression trees, Chronos-2, DecideKV choosing among forecasts, link tests, watcher | all below the refutation (see the paper, table "What falls short") | fall short |
| PAI-Society, heavy boulder, goal "prize taken" | packets with Qwen4's guess 92.7 ± 5.6%, LinUCB 35.0 ± 1.7, random 36.1 ± 2.1, hand-written policy 100; guess worth +16.2 ± 10.0 (packets), +37.7 ± 10.4 (refutation); 4–8 ms per decision | works |
| PAI-Society, double lever | random already 82.6%; refutation and packets 99–100%, like the hand-written policy | too easy to separate the methods |
| PAI-Society, goal that also rewards opening the way | LinUCB 35.0 → 77.2% on the heavy boulder: its failure came from the missing signal, not from the method | fair-test check |
| PAI-Society, boulder on the lever (new) | best: refutation 51.3 ± 6.0% (second goal), +15.2 ± 7.2 over packets; packets 33.4 ± 7.0 (first goal); hand-written policy 0 | partial: the quantities do not show the block; the planner repeats actions that change nothing |
| DecideKV 1.4.1 instead of the version used in the paper | conjectures differ by 0.09–0.11 on average, same sign 94–98%, 2.3 s instead of 3.3 s (3 states) | compatible, not identical |

Code: `experiments/action/`, `experiments/society/` (real case). Raw results: `experiments/action/results/`, `step4b/results_*.json`,
`step4b/step3c/results_cond_*.json`.

## 3. Ideas not done

- Nodes proposed by the trials, not only by the LLM's first guess (e.g. from the packets found) — postponed.
- Learning how long a condition lasts, instead of assuming it counts only just before — postponed.
- Chronos as a watcher of the planned path; a weighted forecaster — postponed (no sign of a gain).
- Comparison with methods built for subtask graphs (MSGI) or with reinforcement learning — needed for credibility,
  not done.
- PAI-Society: a sixth quantity "my lever can be reached" (the refutation has 5 state variables: needs a change to
  the method) — not done, needs the author's decision.
- PAI-Society: remembering within an attempt which actions changed nothing (no repeats) — not done, same reason.
- PAI-Society: the selector between bandit and refutation — not done (time); the scenarios and goals already show when
  each one is enough.
- The LLM proposing new actions; a partner played by an LLM; reuse across similar tasks — not started.

## 4. Vocabulary

**Worlds**
- *First world* (social, bandit-friendly): a partner with five variables (hunger, trust, calm, attention, cooperation,
  0–10), 25 actions, eight goals; `effects.json`, `world.py`.
- *Chain world*: 19 actions, an action works only after another one; attempts of at most 16 steps, three mistakes end
  an attempt; `effects_sense.json`, `antibandit.py`.
- *Second chain world*: 17 actions, four chains of three; `effects_chain.json`.
- *Third world*: the second one plus conditions (alternative and double preparations that last 1–4 actions);
  `effects_cond.json`, `condition_world.py`.

**Methods**
- *Conjecture*: the LLM's guess of the effect of every action, 125 typed questions in one pass (DecideKV).
- *Refutation* (`TiedRefutePolicy`): keeps thousands of hypotheses on the rules of each action, weighs them against
  every trial, plans three actions ahead.
- *Packets*: pairs of actions tried on purpose after two failures; the pairs that hold grow into longer packets.
- *Nodes* (conditions as nodes): "B needs a condition that A produces"; nodes come only from the LLM's first guess and
  are confirmed, split, merged or dropped by the trials. *Guard*: the preparations done before an action that needs
  them. *Consistent learning*: when the nodes change, the effects are recomputed from all trials with the new nodes.
- *LinUCB*: the classical contextual bandit used as baseline. *Oracle / planner with the true rules*: the ceiling.

**PAI-Society (real case)**
- *PAI-Society*: the author's grid world of joint tasks (`E:\AI\PAI_CORE\society`, read only; a copy is used).
  *Ada* is the agent that learns; *Bruno* the partner, always on the hand-written policy (`EuristicaPolicy`).
- *Macro-action*: one of 8 choices of Ada (go to the lever, pull, go to the boulder, push, go to the prize, call,
  wait, go to the partner); it plays one or more world turns.
- *Quantities*: distance to the prize, distance to the tool, me at the tool, partner at the tool, prize taken (0–10).
- *Scenarios*: `leva_doppia` (two levers held in the same turn open the door), `masso_pesante` (a boulder that moves
  only if both push), `masso_leva` (new: a light boulder blocks Ada's lever and must be pushed away first).
- *Adapter* (`society_adapter.py`): turns the world into this decision problem.

**Measures**
- *Series*: one task repeated for 100 attempts. Series 200–223: used to develop the methods; 600–623: new, run once.
- *Last 30*: success in the last 30 attempts of a series. *U*: expanded uncertainty, k = 2, bootstrap over series.
