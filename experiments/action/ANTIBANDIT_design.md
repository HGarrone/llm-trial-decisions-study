# Anti-bandit world: design to approve (no code yet)

## Why

In the current world one repeated action reaches the goal in 84–100% of the episodes ("bandit-friendly"): an agent
that only learns "which action is best for this goal" wins, and LinUCB does exactly that. A social partner is not like
this. The anti-bandit world tests whether the methods that model the state (the forecaster, the LLM conjecture, the
LLM's common sense) win when the best action depends on what was done before.

## Three mechanisms, each switchable (so that the results say which one beats which method)

Same 5 variables, 25 actions, noise and personalities (ρ) as now; only these changes to `Partner.step`:

1. **Habituation** (repetition hurts). The effect of an action is multiplied by h^r, where r is the number of
   immediately preceding repetitions of the same action (h = 0.5): the second time half, the third a quarter. For
   the social actions (praise, play, touch…), from the fourth repetition the effect on calm and trust turns negative
   (the partner gets annoyed). Kills the "repeat the best action" strategy without making the world random.
2. **Prerequisites** (order matters). Some strong actions work only past a threshold of another variable, otherwise
   they backfire. For example: `pull_teach` needs attention ≥ 5 (else cooperation +0, calm −1); asking cooperation
   needs trust ≥ 6 (else trust −1); feeding by hand needs calm ≥ 4. Common sense knows these ("build trust before
   asking"), so this is where the LLM conjecture could matter; for a linear model they are thresholds, not lines.
3. **Conflicting goals**. Goals with two conditions where every action that helps one hurts the other a little (for
   example cooperation ≥ 7 and attention ≤ 3): they need alternating actions, no single action reaches them.

## Check before measuring (on the true effects, no agent)

- **Bandit-friendliness**: share of episodes where one repeated action reaches the goal. Target ≤ 20% (now 84–100%).
- **Reachability**: an oracle planner (beam search over the true expected dynamics, 12 steps) reaches the goal in
  ≥ 90% of the episodes. Otherwise the world is just impossible, not anti-bandit.
- Both numbers per mechanism alone and all together, reported to you before any measurement with agents.

## Methods compared (same partners, same order per partner, 120 partners, 4 episodes, K = 0 and K = 4)

- References: random, LinUCB, forecast-optimistic, oracle planner; llm-zero and llm-digest.
- **New, model-based**: `forecast-plan`, the same Bayesian forecaster used for a 2–3-step lookahead (model-predictive
  control: choose the first action of the best short sequence by predicted distance). Classical counterpart for a
  world with sequences. Its features gain the "repetitions" count and the threshold indicators only if the
  forecaster is told the mechanisms — measured both ways (told / not told), declared in the paper.
- Hybrids (H1–H3) with the best results from batch 4.
- Metrics: success, cold start, curve over episodes, wrong actions, ms per decision (accuracy and time in pairs).

## Expected outcome (hypotheses to refute)

- LinUCB drops sharply with habituation (it repeats) and with prerequisites (linear context).
- forecast-plan and LLM methods drop less; the LLM conjecture helps most with prerequisites.
- If LinUCB still wins, the bandit rule holds more widely than thought — also a result.

## Cost

Code (qwen): ~45 min. Checks: ~5 min CPU. Measurement: ~1.5 h GPU (LLM conditions on the 8B).

## Out of scope

Delayed rewards and changing goals (listed in TODO): later, if this world separates the methods.
