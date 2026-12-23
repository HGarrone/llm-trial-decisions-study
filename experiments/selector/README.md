# The selector

The question: a user does not know whether their problem needs the order of the actions (packets, refutation) or
whether every action works on its own (a bandit). Can a selector find out by itself, on every world already measured,
without being told which method is best?

## How it works

`SelectorPolicy` (`selector_policy.py`) holds two arms:

- **order arm**: packets (`PacketPolicy`, the refutation that grows packets of actions);
- **bandit arm**: conjecture-ucb (LinUCB that starts from the LLM's guess of the effects).

Before every attempt, Thompson sampling chooses which arm plays the whole attempt. Each arm's success has a
Beta prior, shifted by an *order score* in [0, 1]: how much the refutation believes that some action works only right
after another (`belief_map.link_probs`). Both arms observe every transition, whichever arm chose the action, so both
keep learning. Mode `order` or `bandit` locks the selector on one arm: it then repeats packets or conjecture-ucb
attempt by attempt. This was checked on the chain world, the third world, PAI-Society and the first world.

## Results (success %, ± U with k = 2; differences paired by series or by partner)

| World | Best fixed method | Bandit arm | Selector | Selector − best arm | Attempts played by the bandit |
|---|---|---|---|---|---|
| First world (25 actions, 4 episodes per partner, 120 partners × 2 runs) | packets 71.5 ± 5.3 | 60.8 ± 5.9 | 71.5 ± 5.3 | +0.0 ± 0.3 | 1% |
| Chain world, rules off (600–623) | conjecture-ucb 99.6 ± 0.3 | 99.6 ± 0.3 | 99.3 ± 0.5 | −0.3 ± 0.4 | 15% |
| Chain world (600–623) | packets 79.6 ± 7.6 | 8.7 ± 7.7 | 76.0 ± 8.5 | −3.6 ± 4.6 | 5% |
| Third world, conditions (600–623) | nodes 46.0 ± 13.5 (packets 45.6) | 4.5 ± 6.1 | 46.1 ± 13.2 | +0.5 ± 6.2 | 10% |
| PAI-Society leva_doppia, goal prize | packets 99.7 ± 0.3 | 90.4 ± 2.9 | 99.6 ± 0.3 | −0.1 ± 0.2 | 1% |
| PAI-Society masso_pesante, prize | packets 92.7 ± 5.7 | 37.1 ± 3.8 | 90.9 ± 5.1 | −1.8 ± 6.2 | 1% |
| PAI-Society masso_leva, prize | packets 33.4 ± 6.9 | 23.8 ± 2.2 | 27.4 ± 5.6 | −6.0 ± 8.4 | 7% |
| PAI-Society leva_doppia, goal shaped | refutation 99.8 ± 0.2 | 73.0 ± 3.8 | 99.3 ± 0.3 | −0.5 ± 0.2 | 1% |
| PAI-Society masso_pesante, shaped | refutation 100.0 ± 0.1 | 81.2 ± 3.7 | 99.5 ± 0.3 | −0.4 ± 0.3 | 0% |
| PAI-Society masso_leva, shaped | refutation 51.3 ± 5.9 (packets 36.0) | 21.0 ± 1.8 | 38.0 ± 5.6 | +2.0 ± 7.2 | 5% |

What it shows:

- **The selector always finds the better of its two arms.** In every world it is within U of that arm: the largest
  gap is −6.0 ± 8.4, not significant. Where both are near the ceiling, the few attempts it gives to the bandit cost
  0.4–0.5 points, significant but small.
- **It never gains over "always packets"**, because the bandit arm never wins in success. It ties only in the chain
  world with the rules off, where all methods reach about 100%.
- **First world.** Packets were never run there before. They beat every method of the earlier study: +6.7 ± 5.8 over
  forecast-optimistic (the best then, 64.8%), +10.6 ± 4.2 over conjecture-ucb, +13.8 ± 5.7 over LinUCB. Success
  per episode is 55 → 73 → 77 → 81%, against 56 → 65 → 60 → 63% for conjecture-ucb. The earlier
  conclusion "the bandit is enough in a bandit-friendly world" held only among the methods tried at the time.
- **Where it does not reach the best fixed method.** In PAI-Society masso_leva with the shaped goal, the refutation
  without packets is better (51.3 against 38.0): it is not one of the selector's arms.
- **The order score is not calibrated.** It does not fall when the order does not matter (0.52–0.62 in the chain
  world without rules). With a flat guess of the rules it starts at 0.96 (first world). The data, not the score, make
  the choice.
- **Time.** Scoring a decision costs as much as the arm that plays. Learning costs as much as packets (5 ms in
  PAI-Society, 11–17 ms in the chain worlds and in the first world), because both arms learn from every transition.
  Times come from runs with 8 parallel processes. Times of different sessions are not comparable: compare only
  rows of the same run (for example the chain world without rules, where all three ran together).

## More arms, and switching off the losing arm (2026-12-22)

`selector_policy_n.py` (Qwen4, `COMPITO_22.md`; two fixes by Claude, see below) holds any number of arms:
**packets** (`order`), **refutation** alone (`refute`, `TiedRefutePolicy`), **nodes** (`nodes`, `NodeLearnPolicy`,
started from Qwen4's first guess of the conditions) and **conjecture-ucb** (`bandit`). The refutation-based arms
start from the order score q, the bandit from 1 − q; packets keep the 0.05 bonus. With the option `freeze`, after every
attempt the selector estimates, from the same Beta distributions, the probability that each arm is the best; an arm
below 5% that has played at least 3 attempts stops learning and is never chosen again. The variants are listed in
`selector_variants.py`:

- `sel2f`: packets and bandit, with freeze;
- `sel3`: packets, refutation, bandit;
- `sel4`: packets, refutation, nodes, bandit; `sel4f`: the same with freeze;
- `lock-refute`, `lock-nodes`: one arm only, to fill the missing baselines (refutation on the first world, the chain
  world without rules and the third world; nodes on the first world, the two chain worlds and PAI-Society).

Checks before the runs: with two arms the new class repeats the old selector (choices and actions: chain world
600–601, PAI-Society masso_pesante 0–1, first world 8 partners); locked on one arm it repeats the saved refutation
(chain world 600–601, PAI-Society masso_pesante and masso_leva shaped 0–1) and the saved nodes (third world 600–601).
The nodes on PAI-Society and on the first world use a new guess of the conditions (Qwen4, same prompt as the third
world, 3 answers, 36–58 s each): `../society/results/qc_society.json`, `results/qc_w1.json`.

| World | Best single method | Old selector | sel3 | sel4 | sel4f | sel4 − best single | sel4 − old selector | Learning, ms per series: old / sel4 / sel4f |
|---|---|---|---|---|---|---|---|---|
| First world | refutation 71.9 ± 5.1 | 71.5 | 72.1 | 71.2 ± 5.3 | 71.2 | −0.6 ± 1.1 | −0.2 ± 1.1 | 1047 / 3315 / 3389 |
| Chain world, rules off | conjecture-ucb 99.6 ± 0.3 | 99.3 | 99.5 | 99.3 ± 0.4 | 99.3 | −0.3 ± 0.4 | +0.0 ± 0.4 | 4096 / 13400 / 10373 |
| Chain world | packets 79.6 ± 7.6 | 76.0 | 74.8 | 78.8 ± 7.6 | 79.5 | −0.9 ± 3.9 | +2.7 ± 4.0 | 9328 / 28794 / 20899 |
| Third world (conditions) | nodes 46.0 ± 13.5 | 46.1 | 49.1 | 48.6 ± 12.3 | 48.0 | +2.6 ± 8.3 | +2.5 ± 6.8 | 11426 / 35868 / 29772 |
| PAI leva_doppia, prize | packets 99.7 ± 0.3 | 99.6 | 99.3 | 99.3 ± 0.7 | 99.3 | −0.4 ± 0.5 | −0.3 ± 0.7 | 1894 / 5478 / 4158 |
| PAI masso_pesante, prize | nodes 93.7 ± 4.5 | 90.9 | 92.5 | 90.0 ± 6.7 | 90.3 | −3.7 ± 4.1 | −0.9 ± 5.8 | 3173 / 9347 / 7402 |
| PAI masso_leva, prize | nodes 34.8 ± 6.1 | 27.4 | 34.0 | **39.0 ± 4.7** | 37.8 | +4.2 ± 6.5 | **+11.6 ± 7.2** | 7733 / 21216 / 17895 |
| PAI leva_doppia, shaped | refutation 99.8 ± 0.2 | 99.3 | 99.5 | 99.3 ± 0.3 | 99.3 | −0.5 ± 0.3 | +0.0 ± 0.4 | 1677 / 4844 / 3741 |
| PAI masso_pesante, shaped | refutation 100.0 ± 0.1 | 99.5 | 99.8 | 99.8 ± 0.2 | 99.8 | −0.2 ± 0.2 | +0.2 ± 0.4 | 2141 / 6005 / 4351 |
| PAI masso_leva, shaped | refutation 51.3 ± 5.9 | 38.0 | 44.5 | 46.4 ± 7.0 | 45.9 | −4.9 ± 10.8 | +8.4 ± 8.5 | 7284 / 19857 / 15516 |

"Best single method" is the best of all methods measured on that world, chosen after the runs; this favours it.

What it shows:

- **With four arms the selector is within U of the best single method in all ten cases.** The old selector lost
  13.2 ± 6.2 points to the refutation in PAI masso_leva with the shaped goal; with the refutation among its arms the
  gap is −4.9 ± 10.8, not significant.
- **In the hardest case it beats every single method.** PAI masso_leva with the prize goal: 39.0 ± 4.7, against 34.8
  for the nodes and 33.4 for packets (+4.2 ± 6.5 over the best, not significant) and +11.6 ± 7.2 over the old
  selector (significant). The arms share the attempts (packets 38%, refutation 30%, nodes 29%): when one gets stuck,
  another one plays.
- **The nodes, run for the first time outside the third world, are the best single method in two PAI-Society cases**
  (masso_pesante and masso_leva with the prize goal, within U of packets) and reach 78.0 in the chain world (packets
  79.6). The selector uses them in 17–33% of the attempts where the problem is hard.
- **The nodes arm counts where the order is hard.** Without it (`sel3`) the selector is 4.8 ± 6.9 below packets in
  the chain world (78.8 with it) and reaches 34.0 instead of 39.0 in masso_leva prize; elsewhere `sel3` and `sel4` are
  within U of each other (in the third world `sel3` is even slightly higher, 49.1 against 48.6).
- **The bandit is almost never chosen** (0–4% of the attempts with four arms). In these worlds it is a safeguard, not a
  contributor; its world, the numeric one, is postponed with the decomposer.
- **Switching off the losing arm saves 16–28% of the learning time without losing success** (`sel4f − sel4` within U
  everywhere; largest −1.3 ± 2.2). It does not reach the cost of one arm: packets, refutation and nodes win at similar
  rates, so an arm rarely falls below 5% early; it happens late in the series (in 20–24 of 24 series). In the first
  world (4 attempts per partner) it never happens. The threshold was not tuned.
- **Cost.** Scoring a decision costs as much as the arm that plays (1.5–10 ms). Learning costs the sum of the arms that
  learn: about 3 times the old selector with four arms (5 ms → 15 ms per transition in PAI-Society, 12 ms → 40 ms in
  the chain worlds), about 2.3 times with freeze. Times from runs with 8 parallel processes; compare only rows of the
  same run.

Two fixes by Claude to `selector_policy_n.py`: the method `prior` was renamed `arm_prior`, because the chain-world
runner writes an attribute `prior` on the policy; `sd` returns a view, so that `p.sd[6] = 1.0` (written by the runners)
reaches every arm, not only packets. The test was updated accordingly.

## Improved nodes (2026-12-22/23)

Diagnosis: the nodes learn conditions only among candidates taken from the LLM's first answer, and that answer
contained 4 of the 13 true links of the third world (3 of 8 in the chain world); the union of Qwen4's three answers
contains 7 of 13 (6 of 8). In PAI-Society the planner repeats a macro-action that leaves the state unchanged. Three
options of `NodeLearnPolicy` (Qwen4, `../action/step4b/step3c/COMPITO_23.md`, `COMPITO_24.md`; one fix by Claude,
packets read in sorted order):

- **N1** `guess_index="all"`: candidates from all the LLM's answers;
- **N2** `from_packets=True`: every consecutive pair of a packet found by the trials becomes a candidate;
- **N3** `avoid_noop=True`: within an attempt, an action that left the state exactly unchanged is not chosen again
  until the state changes (a random other action instead). It acts only where the state can stay exactly the same
  (PAI-Society), not in the synthetic worlds, whose noise always changes it.

Development (series 200–223 chain worlds, 100–123 PAI-Society; mean over five cases): base 60.2, N1 60.2, N1+N2
57.1, **N1+N2+N3 75.1**, N3 only 74.2, N1+N3 73.9. The rule fixed before the final measure: keep the best mean,
N1+N2+N3 = **nodes-v2** (variant `nodes-v2`; `sel4v2` = four-arm selector with nodes-v2).

Final measure on new series (chain worlds 700–723, PAI-Society 200–223), every method rerun in the same job
(`an_nodes_v2.py`, `nodes_v2_summary.json`; success % ± U, k = 2; differences paired by series):

| Case | Packets | Refutation | Nodes | Nodes-v2 | N3 only | Selector, 4 arms | Selector with nodes-v2 |
|---|---|---|---|---|---|---|---|
| Chain world | 78.7 ± 8.5 | 68.6 | 78.2 | 80.0 ± 7.0 | 78.2 | 79.4 | 79.0 |
| Third world (conditions) | **54.8 ± 11.1** | 45.6 | 52.6 | 51.9 ± 12.4 | 52.6 | 47.1 | 47.8 |
| PAI heavy boulder, prize | 92.0 ± 5.5 | 87.2 | 93.5 | **99.4 ± 0.3** | 99.5 | 93.8 | 96.3 |
| PAI boulder on lever, prize | 34.5 ± 5.7 | 35.2 | 39.3 | **83.6 ± 4.6** | 59.5 | 34.8 | 59.2 |
| PAI boulder on lever, shaped | 38.2 ± 7.2 | 52.6 | 47.5 | 70.3 ± 8.8 | **81.2 ± 5.4** | 44.5 | 61.8 |
| Easy cases (rules off, double lever ×2, heavy boulder shaped) | 99.0–99.9 | 99.0–99.9 | 99.0–99.8 | 99.0–100 | 99.0–100 | 99.2–99.7 | 99.2–99.8 |

conjecture-ucb: 9–10% in the chain worlds, 21–88% in PAI-Society.

What it shows:

- **Not repeating an action that changed nothing is the decisive fix where a boulder blocks the lever.** Nodes-v2
  wins 83.6 ± 4.6% with the goal "prize taken", +44.3 ± 6.6 over the nodes and +49.1 ± 5.9 over packets; with the
  second goal 70.3 ± 8.8% (+22.9 ± 12.8 over the nodes). The sequences played are real solutions (go to the boulder,
  push, go to the lever, pull, go to the prize). On the heavy boulder it reaches 99.4 ± 0.3 (+6.0 ± 5.2 over the nodes).
- **N1 and N2 help only together with N3, and not everywhere.** With the goal "prize taken", nodes-v2 beats N3 alone by
  24.1 ± 9.6; with the second goal N3 alone is better by 10.8 ± 7.9. The development gain of N2 in the third world
  (+4.8) did not repeat on the new series (nodes-v2 − nodes −0.7 ± 8.6).
- **The selector does not keep up with an arm that is much better.** With nodes-v2 among its arms it gains 24.5 ± 8.4
  points over the old four-arm selector on the boulder on the lever, but it stays 24.4 ± 8.6 below nodes-v2 alone (it
  gives 30% of the attempts to the other arms, which repeat the empty actions). The earlier finding "within U of the
  best single method in all cases" held with arms of similar strength; with one arm twice as good it fails. Faster
  concentration (switching off the losing arms, a weaker prior) is the next test.
- **Cost.** Decisions and learning per transition cost as for the nodes (1.4–10 ms; 10 ms per transition in
  PAI-Society, 24–27 ms in the chain worlds). Learning between attempts costs more with N1: in the third world a series
  of nodes-v2 took about 5 times as long as one of the nodes (about 620 s against 130 s for 24 series on 8 processes),
  in the other worlds about the same.

## Selector that follows a far better arm (2026-12-23)

With nodes-v2 among its arms the selector stayed 19–24 points below nodes-v2 alone on the boulder on the lever, and
16 points below it even in the last 30 attempts: it did not concentrate on the best arm. Two options of
`selector_policy_n.SelectorPolicy` (Qwen4, `COMPITO_25.md`; test `test_selector_elect_noop.py`; with both off the
results are the same as before):

- **A, elect** (`elect=True`): an arm with probability ≥ 95% of being the best (same draws as freeze) and at least 10
  attempts played becomes the only arm that plays and learns. Threshold and minimum fixed before the runs.
- **C, no repeat for every arm** (`avoid_noop=True`): the selector replaces an action that left the state exactly the
  same with a random other one, whatever arm proposed it (the rule N3 of nodes-v2). For a fair comparison the single
  methods are measured with C too (`lock-order-n`, `lock-refute-n`, `lock-bandit-n`).

Development check (masso_leva 100–123, third world 200–223) passed without changes; final measure on new series:
chain worlds 800–823, PAI-Society 300–323, first world (120 partners × 2), every method rerun in the same job
(`an_selector_fix.py`, `selector_fix_summary_800.json`). Success % over all 100 attempts / over the last 30; "best
single" is the best of all single methods, with or without C, chosen after the runs.

| Case | Best single | Selector (sel4v2) | Selector + C | Selector + A + C | Selector + C − best (all) | (last 30) |
|---|---|---|---|---|---|---|
| Chain world | packets 80.4 / 91.4 | 76.3 / 89.3 | 76.3 / 89.3 | 76.2 / 89.0 | −4.1 ± 5.0 | −2.1 ± 6.7 |
| Third world | packets 58.8 / 72.4 | 48.0 / 56.4 | 48.0 / 56.4 | 48.1 / 56.8 | **−10.8 ± 9.0** | **−16.0 ± 11.8** |
| PAI heavy boulder, P | packets + C 98.6 / 98.9 | 94.4 / 98.9 | 97.2 / 98.2 | 97.2 / 98.3 | −1.5 ± 2.1 | −0.7 ± 2.4 |
| PAI boulder on lever, P | nodes-v2 80.1 / 85.8 | 57.6 / 70.0 | **76.3 / 86.8** | 74.6 / 81.8 | −3.8 ± 8.1 | +1.0 ± 14.6 |
| PAI boulder on lever, W | nodes, N3 only 86.2 / 89.2 | 60.5 / 78.8 | **80.5 / 84.9** | 80.8 / 86.0 | −5.8 ± 7.8 | −4.3 ± 8.5 |
| Easy cases (rules off, double lever ×2, heavy boulder W) | 99.4–100 | 99.4–99.9 | 99.4–100 | 99.4–100 | −0.3 to 0.0 | 0.0 |
| First world | packets 71.5 | 71.2 | 71.2 | 71.2 | | |

What it shows:

- **C is the fix, and not only for the selector.** In PAI-Society, not repeating an action that changed nothing
  raises every method: packets 34.0 → 72.0% and 40.3 → 78.6% on the boulder on the lever, 90.7 → 98.6% on the heavy
  boulder; the refutation 39.2 → 65.7% and 50.5 → 82.9%; conjecture-ucb 90.4 → 99.6% and 71.2 → 99.0% on the double
  lever. The selector with C goes from 57.6 to 76.3% (+18.7 ± 11.5) and from 60.5 to 80.5% (+20.0 ± 9.5) and is within
  U of the best single method in every PAI case, also in the last 30 attempts. In the synthetic worlds C changes
  nothing (their noise always changes the state).
- **A brings no gain in success** (−2.2 to +0.4, always within U). It fires late, around attempt 40–63, in 12–24 of 24
  series: by then Thompson sampling already plays mostly the best arm. It saves learning time where one arm clearly
  wins (double lever and heavy boulder W: 15 → 6 ms per transition), and does no harm.
- **The selector still falls short in the third world**: −10.8 ± 9.0 over all attempts and −16.0 ± 11.8 in the last 30
  against packets (−7.0 ± 7.6 on the series 700–723 of the previous measure). The arms win at similar rates for a long
  time, so the attempts stay split (packets 41%, refutation 33%, nodes 21%). Packets learn mostly from the pairs they
  try on purpose, and those trials happen only when packets play: splitting the attempts slows down exactly the arm
  that would win. The cause is in the selector (all arms see every transition, but each arm's deliberate exploration
  is not shared), not in the test.
- **Cost.** Decisions cost as the arm that plays (1.4–10.7 ms); learning 15–16 ms per transition in PAI-Society and
  35–40 ms in the chain worlds, 6 ms where the election leaves one arm.

## Files

- `selector_policy.py`, `test_selector_policy.py`: the selector and its test (written by Qwen4, `COMPITO_20.md`).
- `world1_series.py`: the first world in parallel, with the selector and the methods of `run.py` (Qwen4,
  `COMPITO_21.md`; one fix by Claude, the timer).
- `selector_policy_n.py`, `test_selector_policy_n.py`, `selector_variants.py`: the selector with more arms
  (`COMPITO_22.md`); `an_selector_n.py`: its table (writes `selector_n_summary.json`).
- `an_selector_fix.py`: final measure of the selector fixes (all attempts and last 30; writes `selector_fix_summary_800.json`).
- `an_nodes_v2.py`: final measure of the improved nodes (writes `nodes_v2_summary.json`); `gen_nodes_dev.py` prints the
  `run4b.py` arguments of the node variants (`python gen_nodes_dev.py co lock-nodes nodes-v2 ...`).
- `an_selector.py`: the table above (`python an_selector.py`, from this folder; writes `selector_summary.json`).
- `results/`:
  - `w1_*.json`: first world, one entry per partner and run;
  - `ch_*`, `co_*`, `fr_*`: chain world, third world and chain world without rules; `sel` = selector,
    `ban` = locked on the bandit, `ord` = locked on packets.

  - `chN_*`, `frN_*`, `coN_*` (`_200` development, `_700` final): node variants and methods of the final measure;
  - `w1_nsel-*`, `ch3_*`, `fr3_*`, `co3_*`: the variants of `selector_variants.py`; `qc_w1.json`: Qwen4's guess of
    the conditions on the first world.

  The PAI-Society runs of the selector are in `../society/results/` (`*_selector_*`, `*_nsel-*`; `qc_society.json`
  is the guess of the conditions).

## How to rerun

Chain worlds and first world: in the flat `run/` folder of the main README (also copy `experiments/selector/*.py`):

```
python test_selector_policy.py
python world1_series.py 120 8 linucb conjecture-ucb forecast-optimistic conjecture-optimistic selector-order selector-bandit selector
python run4b.py 600 24 8 'ch_sel=selector_policy.SelectorPolicy:{"_answers":"mix_sense_0","_pairs":"q4_sense_0","z_link":2.5}'
python run4b.py 600 24 8 'fr_sel=selector_policy.SelectorPolicy:{"_answers":"mix_sense_0","_pairs":"q4_sense_0","z_link":2.5,"_rules":[]}'
```

`_rules` chooses which rules of the chain world are on (default: all; `[]`: none); `"mode":"order"` or
`"mode":"bandit"` locks the selector on one arm. PAI-Society, from `../society/`:
`python society_series.py masso_pesante 0 24 8 q4_society_0.json selector` (and `GOAL_MODE=shaped`).

Variants with more arms: `python test_selector_policy_n.py`; `python world1_series.py 120 8 nsel-sel2f nsel-sel3
nsel-sel4 nsel-sel4f nsel-lock-refute nsel-lock-nodes`; for the chain worlds `python gen_chain.py ch` prints the
`run4b.py` arguments (`ch`, `fr`, `co`); PAI-Society: `python society_series.py masso_leva 0 24 8 q4_society_0.json
nsel-sel2f nsel-sel3 nsel-sel4 nsel-sel4f nsel-lock-nodes`. Then `python an_selector_n.py`.

`run4b.py` now resets the world and its rules at the start of every job. Before, a process that had run a job of the
third world kept its partner for the next job. This broke a call that mixed worlds during this test. The saved
results of the paper still repeat: series 600–601 of packets, in the chain world and in the third world, give the
same attempts.
