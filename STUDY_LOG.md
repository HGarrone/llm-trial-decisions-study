# Study log — LLM trial decisions

The state of the study and its history. The full record of the synthetic experiments (2026-11 to 2026-12) is in the
paper (`paper/main.pdf`) and, step by step, in the original development branch (kept by the author, tag
`forecast-final`). This file starts from the separation of the study from DecideKV (2026-12-21).

## 1. To do

- [x] Synthetic worlds finished; paper written (2026-12-21).
- [x] Repository of the study created, separate from DecideKV (2026-12-21).
- [ ] **Test on a real case: PAI-Society.** First describe the case (what is observed, which actions, the goal), then
      decide how to connect it (probably `choose(state, goal)` / `observe(result)`), then measure against the
      simplest sensible baseline, with the same conditions for every method.
- [ ] Add the real case to the paper, then publish the paper and an archive of this repository on Zenodo
      (form fields ready in the original branch, `paper/trial/ZENODO_campi.md`).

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
| DecideKV 1.4.1 instead of the version used in the paper | conjectures differ by 0.09–0.11 on average, same sign 94–98%, 2.3 s instead of 3.3 s (3 states) | compatible, not identical |

Code: `experiments/action/`. Raw results: `experiments/action/results/`, `step4b/results_*.json`,
`step4b/step3c/results_cond_*.json`.

## 3. Ideas not done

- Nodes proposed by the trials, not only by the LLM's first guess (e.g. from the packets found) — postponed.
- Learning how long a condition lasts, instead of assuming it counts only just before — postponed.
- Chronos as a watcher of the planned path; a weighted forecaster — postponed (no sign of a gain).
- Comparison with methods built for subtask graphs (MSGI) or with reinforcement learning — needed for credibility,
  not done.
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

**Measures**
- *Series*: one task repeated for 100 attempts. Series 200–223: used to develop the methods; 600–623: new, run once.
- *Last 30*: success in the last 30 attempts of a series. *U*: expanded uncertainty, k = 2, bootstrap over series.
