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

## Files

- `selector_policy.py`, `test_selector_policy.py`: the selector and its test (written by Qwen4, `COMPITO_20.md`).
- `world1_series.py`: the first world in parallel, with the selector and the methods of `run.py` (Qwen4,
  `COMPITO_21.md`; one fix by Claude, the timer).
- `an_selector.py`: the table above (`python an_selector.py`, from this folder; writes `selector_summary.json`).
- `results/`:
  - `w1_*.json`: first world, one entry per partner and run;
  - `ch_*`, `co_*`, `fr_*`: chain world, third world and chain world without rules; `sel` = selector,
    `ban` = locked on the bandit, `ord` = locked on packets.

  The PAI-Society runs of the selector are in `../society/results/` (`*_selector_*`).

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

`run4b.py` now resets the world and its rules at the start of every job. Before, a process that had run a job of the
third world kept its partner for the next job. This broke a call that mixed worlds during this test. The saved
results of the paper still repeat: series 600–601 of packets, in the chain world and in the third world, give the
same attempts.
