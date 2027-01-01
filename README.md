# LLM trial decisions — a study

**Status: research study, closed.** The experiments on three synthetic worlds and on a real case (PAI-Society) are
written up in [`paper/main.pdf`](paper/main.pdf) (*Deciding by Trial: a Local LLM Conjectures, a Bayesian Forecaster
Corroborates*), also published with an archive of this repository on Zenodo.
This is not a library. The library it uses, [DecideKV](https://github.com/HGarrone/decidekv)
(DOI [10.5281/zenodo.24323633](https://doi.org/10.5281/zenodo.24323633)), is a separate, finished tool.

## The question

An agent has to bring another system — a partner, a device, a process — from its current state to a goal, by choosing
actions whose effects it does not know. Someone tells it what exists, which actions there are, what can be measured and
what the goal is; how to reach the goal is left to the agent. A classical learner needs many trials. A large language
model (LLM) knows what actions usually do, but does not correct itself from evidence.

The study tests one division of labour, on one consumer GPU and without training any model: **the LLM conjectures,
the trials refute**. The LLM guesses, once, what every action does and which rules link the actions; an exact Bayesian
calculation weighs those guesses against every trial and plans a few actions ahead, in milliseconds.

## Main results

All values are success rates with expanded uncertainty (k = 2); differences are paired. Details, and everything that
did not work, are in the paper.

| World | Finding |
|---|---|
| Bandit-friendly (one good action, repeated, reaches the goal) | The LLM's conjecture as a prior: +10.9 ± 5.0 points over an empty prior, and the decision no longer depends on the order in which the options are listed (spread over orders 1.7–3.8 points instead of 12.9–16.5). The LLM choosing every action does not learn from its own trials, and takes 114–291 ms per decision against 0.2–4 ms. |
| Chain world (an action works only after another) | A contextual bandit reaches 4.9 ± 4.0%; refuting the LLM's guessed rules reaches 63.8 ± 14.4%. Trying pairs of actions on purpose and growing them into packets: on new tasks, success in the last 30 of 100 attempts rises from 65.7 ± 14.5% to 87.3 ± 7.7%, at 8 ms per decision. |
| Real case: PAI-Society (grid room of joint tasks, world not changed; 8 macro-actions, 5 observed quantities) | Where two agents must move a heavy boulder together, packets with Qwen4's guess win 92.7 ± 5.6% of the attempts (LinUCB 35.0 ± 1.7, random 36.1 ± 2.1, a policy written by hand for the task 100), at 4–8 ms per decision; Qwen4's guess is worth +16.2 ± 10.0 points. In a new task where a boulder blocks a lever (hand-written policy 0%), the best method wins 51.3 ± 6.0%: the observed quantities do not show the block. Code in `experiments/society/`. |
| Chain world with conditions (alternative and double preparations) | Conditions learned as nodes from the LLM's first guess: +11.7 ± 9.4 points over packets when the guess is right, +0.4 ± 5.0 with the guess of the LLM we used (Qwen4). The planner that knows the true rules reaches 90.9 ± 6.1%: much of the gap remains. |
| Selector (all worlds above, not told which method is best) | Before every attempt it chooses packets or a bandit (conjecture-ucb) by Thompson sampling; both learn from every trial. It stays within U of the better of the two in all ten cases (largest gap −6.0 ± 8.4) and gains nothing over always using packets: the bandit never wins. In the first world packets, never tried there before, beat the best earlier method by 6.7 ± 5.8 points (71.5% against 64.8%). With four arms (packets, refutation alone, nodes, bandit) it stays within U of the best single method in all ten cases, and in the hardest case (PAI-Society, boulder on the lever) it beats every single method: 39.0 ± 4.7% against 34.8 (nodes) and 27.4 (two-arm selector). Learning costs about 3 times more; switching off the losing arm saves 16–28% of it. Code in `experiments/selector/`. |
| Memory of similar cases (chain world with conditions; new series with goals already met) | What the selector learned on earlier series of the same goal (learned effects of the actions, ready packets, wins of every method) is given at the start: success 39.7% → 59.2%, +19.5 ± 11.2 points over the LLM's guesses alone (19 of 24 series better), at the same cost per decision; training 24 series × 100 attempts. Code in `experiments/memory/`. |

Limits: all worlds, and PAI-Society, were written by the author; the agent knows which kinds of rules can exist; there is no direct
comparison yet with methods built for subtask graphs or with reinforcement learning.

## What is inside

| Path | Content |
|---|---|
| `paper/` | The paper (PDF and LaTeX sources) |
| `experiments/action/` | First world (`world.py`, `effects.json`, `policies.py`, `learners.py`, `run.py`); chain world (`antibandit.py`, `effects_sense.json`, `effects_chain.json`, `series.py`, the refutation `tied_refute.py` and the other forecasters compared); `results/` with the raw results and the saved LLM answers |
| `experiments/action/step4b/` | Packets of actions (`packets.py`, `packet_policy.py`), the methods that fell short, `run4b.py` (runner), `guesses/` (LLM guesses), `results_200.json` (tuning series), `results_600.json` (new series) |
| `experiments/society/` | The real case: adapter of PAI-Society (`society_adapter.py`, the PAI-Society code itself is not included), runner (`society_series.py`), Qwen4's guess, raw results, `an_society.py` (table); see its README |
| `experiments/action/step4b/step3c/` | Third world (`effects_cond.json`, `condition_world.py`) and conditions as nodes (`conditions.py`, `node_policy.py`, `node_plan_policy.py`, `node_learn_policy.py`), results on tuning and new series |
| `experiments/selector/` | The selector (`selector_policy.py`; with more arms `selector_policy_n.py`, `selector_variants.py`), the first world in parallel (`world1_series.py`), results and tables (`an_selector.py`, `an_selector_n.py`); see its README |
| `experiments/memory/` | Memory of similar cases (`make_memory.py`, `an_memory.py`, `run_memory.sh`), results; see its README |
| `STUDY_LOG.md` | The log of the study: what is done, what is next, what was tried, vocabulary |

`COMPITO_*.md` files are the task specifications given to the local model that wrote most of the code.

## How to rerun

Python 3.10 or later with `numpy` (`pip install -r requirements.txt`). Everything below runs on a CPU and reuses the
LLM answers saved in the repository, so it repeats the numbers of the paper.

**First world**, from the root:

```
python experiments/action/run.py --partners 120 --runs 2 --order partner1 \
       --policies random,linucb,forecast,forecast-optimistic,conjecture-optimistic,conjecture-ucb,oracle
```

**Chain worlds.** The step-4b and step-3c scripts were run in one flat folder; recreate it first:

```
mkdir run && cp experiments/action/*.py experiments/action/*.json experiments/action/step4b/*.py \
   experiments/action/step4b/step3c/*.py experiments/action/step4b/step3c/*.json experiments/selector/*.py run/
mkdir run/results && cp experiments/action/results/*.json experiments/action/step4b/guesses/*.json run/results/
cd run
python run4b.py 600 24 8 'final=packet_policy.PacketPolicy:{"_answers":"mix_sense_0","_pairs":"q4_sense_0","z_link":2.5}'
python run4b.py 600 24 8 'lnq4=node_learn_policy.NodeLearnPolicy:{"_world":"effects_cond.json",\
  "_effects":"results/q4_chain_0.json","_answers":"mix_chain_0","_pairs":"q4_chain_0","z_link":2.5,\
  "raise_double":false,"_conds":"qc_cond"}'
```

Arguments: first series, number of series, parallel workers, then `label=module.Class:{settings}`; results go to
`r4b/<label>_<first>.json`. The runs are deterministic: series 600 and 601 of both runs above repeat the saved results
attempt by attempt. The settings of every run in the paper are stored under `spec` in the `results_*.json` files.
The unit tests (`test_*.py`) run from the same flat folder.

**Times.** The runners limit the linear-algebra library to one thread (`OMP_NUM_THREADS=1`): with many threads, the
small matrices of the forecaster take about 100 ms per decision instead of about 1 ms (measured with NumPy on
OpenBLAS 0.3.30, 28 logical cores). Times depend on the machine and the Python environment; the paper's were measured
on the author's PC (RTX 4070 SUPER, 12 GB) with the environment of the time.

**Asking the LLM again.** The scripts that ask a local LLM (conjectures, guesses) need DecideKV with llama.cpp and a
GGUF model (Qwen3-8B, Qwen3.8-27B or Qwen4 in the paper). The paper used an earlier version of DecideKV. With DecideKV
1.4.1, on three saved states, the conjectures of Qwen3-8B differ from the saved ones by 0.09–0.11 on average on a
scale from −2.5 to 2.5, with the same sign in 94–98% of the effects, and take 2.3 s instead of 3.3 s.

## Licence

Code: MIT (see `LICENSE`). Paper and text: CC BY 4.0.
