# A real case: PAI-Society

PAI-Society is the author's laboratory of joint tasks in the style of Tomasello: two agents in a grid room, levers,
doors, boulders and a prize. Here one agent, **Ada**, learns by trial; the other, **Bruno**, always plays the
hand-written policy of PAI-Society (`EuristicaPolicy`). The PAI-Society code is **not** in this repository: set
`SOCIETY_HOME` to its folder (default `E:/AI/PAI_CORE/society`; the grid module is expected in `../src`).

## The decision problem

- **8 macro-actions** of Ada: go to the nearest free lever, stay on the lever and pull it, go next to the boulder,
  push the boulder out of the way, go to the prize, call the partner, wait, go next to the partner. One macro-action
  plays one or more world turns (at most 12); an attempt has at most 16 macro-actions and 80 turns.
- **5 quantities, 0–10**: distance to the prize, distance to the tool (lever or boulder), me at the tool, partner at
  the tool, prize taken.
- **Goal**: prize taken (`GOAL_MODE=prize`); or prize taken and distance to the prize 0 (`GOAL_MODE=shaped`, a goal
  that also rewards opening the way).
- **Scenarios**: `leva_doppia` (two far levers held in the same turn open the door), `masso_pesante` (a boulder that
  moves only if both push it the same way), `masso_leva` (new: a light boulder blocks Ada's lever; the hand-written
  policy does not handle it).

## Files

| File | What it does |
|---|---|
| `society_adapter.py` | turns the PAI-Society world into the decision problem above |
| `society_series.py` | runs the methods: `python society_series.py SCENARIO FIRST N WORKERS GUESS method...` |
| `society_guess.py` | Qwen4's guess of the rules and effects of the macro-actions (llama-server on port 8080) |
| `q4_society_0.json` | that guess (3 answers, 182 s in all); `flat_guess.json`: no guess |
| `an_society.py` | the table of results with paired differences |
| `check_base.py` | reference on the original world: Ada with the hand-written policy or at random |
| `test_*.py` | tests of the adapter and of the runner |

Rerun everything (about 25 minutes on 12 processes):

```
for sc in leva_doppia masso_pesante masso_leva; do
  GOAL_MODE=prize  python society_series.py $sc 0 24 12 q4_society_0.json random linucb conjecture-ucb refute packets heuristic
  GOAL_MODE=prize  python society_series.py $sc 0 24 12 flat_guess.json refute packets
  GOAL_MODE=shaped python society_series.py $sc 0 24 12 q4_society_0.json random linucb conjecture-ucb refute packets
  GOAL_MODE=shaped python society_series.py $sc 0 24 12 flat_guess.json refute packets
done
python an_society.py
```

The adapter and the runner were written by Qwen4 (through OpenCode) from task descriptions, and checked by Claude.
