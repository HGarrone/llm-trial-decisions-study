# Memory of similar cases

The question: the agent has already met problems of the same kind (same world rules, same goal, other partners and
start states). Does what it learned there help it start a new problem, more than the LLM's guesses alone?

## What the memory holds

One memory file per goal (`results/mem_g<goal>.json`, made by `make_memory.py` from the training series of that goal):

- **effects**: the learned effect of every action, read from the belief of the arm that played most
  (`TiedBelief.effect_means`, in `experiments/action/tied_belief.py`), averaged over the training series. In a new
  series it replaces the LLM's guess of the effects, with the same prior uncertainty.
- **packets**: the union of the packets found, given ready to the packets and nodes arms at the start
  (`packet_memory` in `selector_policy_n.py`).
- **cases**: wins and plays of every arm, summed over the training series and divided by their number, added as
  pseudo-counts to the Thompson sampling of the selector (`case_prior`; the memory weighs as much as one series; the
  election rule still counts real plays only).

The method is otherwise the selector `sel4v2en` (packets, refutation, nodes, bandit; elect the winner; no repeat of an
action that changed nothing).

## Test

Third world (`effects_cond.json`, 6 goals). Training: series 200–223 (4 per goal), 100 attempts. Test: new series
224–247 (same goals, new partners), 100 attempts. Conditions: A as before (LLM guesses), E (effects), PC (packets +
cases), F (all three). Success %, differences paired with A, U by bootstrap (k = 2):

| Condition | All 100 | First 30 | Last 30 | − A, all 100 | − A, first 30 | − A, last 30 | ms per decision |
|---|---|---|---|---|---|---|---|
| A | 39.7 | 20.8 | 54.3 | | | | 7.4 |
| E | 55.0 | 37.8 | 64.7 | +15.3 ± 12.1 | +16.9 ± 14.0 | +10.4 ± 14.5 | 7.2 |
| PC | 59.6 | 37.1 | 72.5 | +19.9 ± 10.1 | +16.2 ± 10.9 | +18.2 ± 12.4 | 7.0 |
| F | 59.2 | 39.0 | 69.2 | +19.5 ± 11.2 | +18.2 ± 13.3 | +14.9 ± 12.1 | 6.9 |

19 of 24 series gain in each condition. One goal (5) gains about 50 points with every memory; without its series
(20 series): E +8.3 ± 10.1, PC +15.1 ± 8.5, F +13.7 ± 9.4. The selector elects an arm in 9/24 series at median attempt
63 without memory, in 17/24 at attempt 43 with the full memory. Cost of the training: 24 series × 100 attempts, 215 s
on 8 workers. Packets and cases give the gain on every goal; the learned effects matter where the LLM's guess of the
effects is poor. The full memory (F) is the one kept.

Limit: the memory moves between series with the same goal and the same rules; other goals or other worlds were not
tried.

## How to rerun

In the flat `run/` folder of the main README, also copy `experiments/memory/*.py` and `experiments/memory/spec_*.txt`,
then `bash run_memory.sh` (about 25 minutes on 8 workers). The runs are deterministic: series 200–201 of the training
and 224–225 of the four conditions repeat the saved results attempt by attempt (checked). `python test_effect_means.py`
and `python test_selector_policy_n.py` test the new code (written by Qwen4, `COMPITO_40.md`, `COMPITO_41.md`).
`python an_memory.py results` prints the table from the saved results.
