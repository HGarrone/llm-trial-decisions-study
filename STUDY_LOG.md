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
- [ ] **Selector** (agreed 2026-12-22): before every attempt, Thompson sampling chooses which arm plays — packets
      (order arm) or conjecture-ucb (bandit arm); both arms learn from every transition; the prior comes from the
      "order score" (how much the refutation believes some action works only after another). Run on all the worlds
      already measured, without telling it which method is best. Code and results in `experiments/selector/`.
  - [x] `selector_policy.py` and its test (Qwen4); locked on one arm it repeats packets (chain world, third world,
        PAI-Society) and conjecture-ucb (PAI-Society, first world) attempt by attempt.
  - [x] Pilot, chain world with the rules off (series 200–203): all methods ≈ 100%; the order score does not fall
        (0.52–0.62), so the planned "structural check" (switch to the bandit when the order is refuted) does not work.
  - [x] First world (`world1_series.py`, Qwen4): the four saved methods are repeated on all 240 partners.
  - [x] Chain world, third world, chain world without rules (600–623), PAI-Society 6 cases (series 0–23), 2026-12-22.
        `run4b.py` fixed: it now resets the world and its rules at every job (a mixed call had failed).
  - [x] Analysis (`an_selector.py`), selector README, main README; rerun from the repository: identical.
  - [x] Paper: Section 8 "Choosing the method by trial: the selector" (Table 12), abstract, Section 5 note, discussion,
        limitations, future work (decomposer), conclusion (2026-12-22).
  - [ ] Zenodo v2.0, one version with everything — the author uploads it after Christmas; the package in
        `E:\AI\PAI_1shot\Zenodo_Deciding_by_Trial` must be rebuilt with the new paper first.
- [x] **Selector with more arms** (agreed 2026-12-22): packets, refutation, nodes, conjecture-ucb; option "switch off
      the losing arm". Code and results in `experiments/selector/` (`selector_policy_n.py`, README section "More arms").
  - [x] `selector_policy_n.py` and test (Qwen4, `COMPITO_22.md`); two fixes by Claude (`prior` renamed `arm_prior`;
        `sd` written on every arm). Checks: two arms = old selector; locked = saved refutation and nodes.
  - [x] Qwen4's guess of the conditions for PAI-Society and the first world (same prompt as the third world).
  - [x] Runs on all worlds (first world, three chain worlds, PAI-Society 6 cases), 54 min; analysis `an_selector_n.py`.
- [x] **Optimise the nodes** (agreed 2026-12-22, done 2026-12-23; README of `experiments/selector/`, section "Improved
      nodes"): diagnosis, then N1 all three answers of Qwen4, N2 nodes proposed by the packets found, N3 no repeat of
      actions that changed nothing; development on series 200–223 (chain worlds) and 100–123 (PAI-Society), final
      measure on new series 700–723 and 200–223 with every method rerun.
  - [x] Diagnosis: the first answer of Qwen4 holds 4 of the 13 true links of the third world (3 of 8 chain world);
        the union of the three answers 7 of 13 (6 of 8).
  - [x] N1, N2 in `node_policy.py` (Qwen4, `COMPITO_23.md`; Claude: packets read in sorted order), N3 in
        `node_learn_policy.py` (Qwen4, `COMPITO_24.md`); tests `test_node_policy_opts.py`, `test_node_learn_policy.py`.
  - [x] Development, mean of five cases: base 60.2, N1 60.2, N1+N2 57.1, N1+N2+N3 75.1, N3 74.2, N1+N3 73.9. Kept
        N1+N2+N3 (*nodes-v2*, rule fixed before the final measure), N3 alone measured as well.
  - [x] Final measure, analysis `an_nodes_v2.py` (section 2).
  - [ ] N4 duration of a condition: not done (no time, no sign it is the bottleneck now).
- [x] Paper: Section 8.1 "Improving the nodes" (Table 13), abstract, Section 7 remedy, discussion, future work, conclusion (2026-12-23).
- [x] **Selector that follows a far better arm** (agreed and done 2026-12-23; README of `experiments/selector/`): (A) *elect*: an arm with probability of being
      the best ≥ 95% after at least 10 attempts becomes the only active arm; (C) *no repeat* for every arm (the rule
      N3 applied by the selector to whatever arm plays); the single methods also measured with C, for a fair
      comparison. Threshold and minimum fixed before the runs, not tuned. Measure: success over all attempts and over
      the last 30 (a selector may pay for the choice at the start, not at the end).
  - [x] Options `elect`, `avoid_noop` in `selector_policy_n.py` (Qwen4, `COMPITO_25.md`), test
        `test_selector_elect_noop.py`; with freeze the results are the same as before (chain world 600–601: same
        actions, successes and choices).
  - [x] Development check (PAI masso_leva series 100–123, third world 200–223): C raises the selector from 58.7 to
        79.1% (prize) and from 60.4 to 85.5% (shaped); A changes almost nothing (+0.1 to +1.4): it fires in 12–19 of 24
        series but late (around attempt 50), when Thompson sampling already plays mostly the best arm; no harm in the
        third world (+0.1 ± 0.1).
  - [x] Final measure on new series (chain worlds 800–823, PAI-Society 300–323, first world), analysis
        `an_selector_fix.py` (section 2); paper Section 8.2.
- [x] **Longer series for the selector** (the author, 2026-12-23): the third-world gap may come from our budget of
      100 attempts (packets play about 41 of them inside the selector), not from the selector; a selector must choose,
      then the chosen method goes on until it converges. Test: third world, new series 900–923, 300 attempts, packets
      against the selector with A + C (`ATTEMPTS=300` in `run4b.py`). Done 2026-12-23: packets 43.7 / 61.8 / 62.2%
      in attempts 1–100 / 101–200 / 201–300 (they converge by about attempt 150); selector 48.8 / 68.5 / 71.3%,
      differences +5.1 ± 5.8, +6.7 ± 7.5, +9.2 ± 8.8 (last 30: +8.7 ± 8.0). Packets' share grows 43 → 63%; election in
      19 of 24 series (order 13, refutation 5, nodes 1). On these series the selector is not below packets even in the
      first 100 attempts: over three sets of new series the first-100 difference is −7.0 ± 7.6 (700), −10.8 ± 9.0
      (800), +5.1 ± 5.8 (900), so the third-world gap depends on the series and is not established. Cost: 2829 s
      against 213 s for packets (24 series, 8 processes): refutation and nodes relearn from all trials, so the cost
      grows faster than the number of attempts.
- [x] Default selector agreed with the author: C always on, A on (no loss, saves time).
- [x] Paper corrected (2026-12-23): Section 8.2 paragraph "Longer series", abstract, discussion, future work,
      conclusion; the third-world gap is no longer claimed.
- [ ] **Cheaper learning on long tasks** (agreed 2026-12-23, revised 2026-12-26 after measuring):
  - [x] Where the time goes (profiler, third world, selector A+C, hardest series 912 alone): 100 attempts 68 s,
        200 attempts 146 s (with the profiler), 300 attempts 192 s without it: about linear, not quadratic.
        About 70% is the per-step update done three times (packets, refutation, nodes each keep their own copy of the
        same hypotheses); about 30% is the nodes' learning between attempts (two thirds `replay`, one third `learn`).
        The refutation's update is already incremental (conjugate Bayesian regression). The 2829 s of the 300-attempt
        run came from the arms learning together, from hopeless series where no arm is ever elected (912: 0 of 300),
        and from 8 processes slowing each other (the same series 1.8× slower than alone). An earlier estimate
        ("85–88% between attempts, quadratic", from wall time × 8) was wrong and is withdrawn.
  - [x] 1a, exact sharing of the evidence between the packets and refutation arms: dropped. Their inputs are equal in
        more than 99% of the steps, but the first difference comes early (attempt 10–23; the memory of an attempt uses
        the most probable hypothesis, and packets shift the priors), and from then on the evidence differs: exact
        sharing would hold only for the first attempts. An approximate sharing would change the results: a different
        test, not started.
  - [x] 1b, memory of the rows of `Evidence` in `learn` (`EvidenceCache` in `conditions.py`, Qwen4, `COMPITO_26.md`;
        test `test_evidence_cache.py`; two lines by Claude in `node_policy.py`). Same results as before (nodes-v2 third
        world 700–703, selector A+C at 300 attempts 900–901: same actions, successes, choices, elections). Time, one
        series at a time: selector A+C series 912 at 300 attempts 190.6 → 175.7 s (−8%; repeat 175.6 s); nodes-v2
        series 702 at 100 attempts 419.5 → 420.3 s (no gain: there the time is elsewhere, see next point).
  - [x] Where nodes-v2 loses time (profiler, series 702): `replay` takes 386 of 432 s (89%), `learn` 3.7 s. From
        attempt 53 the nodes change at almost every attempt, and every change replays the whole history. Cause, a
        defect of `learn`: the same condition ("offer_treat needs sit_near") is added (its effect is clearly above
        zero, z ≥ 2.5) and dropped at the next attempt (clearly below the "useful" threshold 0.6): a real but small
        effect satisfies both rules, so it oscillates forever. This, not the extra candidates of N1, is why nodes-v2
        was about five times slower than the nodes in the third world. A replay of only the actions whose result
        changes would save at most a quarter (75% of the replayed rows belong to actions that change): not pursued.
  - [x] *Consistent learning* (option `consistent_learn=True` of the nodes, `consistent=True` of `learn`, off by
        default: no earlier result changes): add a condition only if the drop rule would keep it. It changes the
        results, so it is measured on development series only (third world and chain world 200–223, PAI-Society
        100–123; variants `nodes-v2c`, `sel4v2enc`) and left to the author's decision. Result (2026-12-26): no action
        changes in the 48 synthetic series; PAI masso_leva prize +1.2 ± 1.4 (7 of 24 series play differently), shaped
        +0.0 ± 0.1, heavy boulder 0; the selector is identical everywhere. On the oscillating series 702 it is 6.4×
        faster (420 → 65 s) but wins 4 attempts instead of 20.
  - [x] Why: the oscillating condition is true. offer_treat requires "near", which sit_near gives for 4 actions; the
        nodes count a preparation only just before, so trials where sit_near came 2–4 steps earlier and worked are
        counted against the condition: its measured effect is weakened (between 0 and 0.6), enough to add it, too
        little to keep it. The oscillation is a symptom of the known limit "duration of a condition" (N4, not done).
        Second option value `consistent_learn="keep"` (drop a condition only if it is also not significant; variants
        `nodes-v2k`, `sel4v2enk`): series 702 134 s, 3 successes. So on that series the 20 successes came with the
        replay storm itself: a replay rebuilds the estimates from scratch with the current conditions. One series is
        an anecdote, not a measure.
  - [ ] Decision for the author: (i) learn how long a condition lasts (N4), which removes the cause; (ii) study how
        often to replay (every change, every m attempts, or on demand), measuring success and time on development
        series; (iii) leave nodes-v2 as it is (correct but slow when it oscillates). Both options stay off.
  - [ ] `replay` (two thirds of the between-attempt cost): an exact incremental form is not simple (when the nodes
        change, the features of all past trials change); to take up with the shared graph.
- [x] **Duration of a condition (N4)** (agreed 2026-12-26, choice (i) above): every preparation action gets a
      duration d in 1..4 (the alternative holds if its last action was done in order at most d actions before; d = 1
      for all = the method of today); d is chosen by the log marginal likelihood of the nodes' regression, one action
      at a time. Code: `conditions.py` (Qwen4, `COMPITO_27.md`), `node_policy.py` (Qwen4, `COMPITO_28.md`), pass-through
      in `node_learn_policy.py` and `node_plan_policy.py`; option `learn_duration` (off by default); variants
      `nodes-v2d`, `sel4v2end`. Checks: same results with the option off; learned durations against the true ones of
      the third world (near 4, watching 2, relaxed 2, the others 1); series 702 (changes of the nodes, replays, time).
      Development on 200–223 / 100–123, final measure on new series if promising. Done 2026-12-31: not promising.
  - [x] Code: `conditions.py` (Qwen4: `dur` in `holds_alt`, `in_order`, `walk`, `route`, `Evidence`, `learn`; new
        `Evidence.log_evidence`, `learn_durations`; test `test_durations.py`, where a condition lasting 3 is learned as
        3), `node_policy.py` (Qwen4), `node_learn_policy.py` and `node_plan_policy.py` (Claude: `dur` passed on, replay
        also when the durations change). The runners now also save the nodes arm's `need_log` and `dur_log`.
  - [x] Option off = same results (nodes-v2 third world 700–703, selector A+C 300 attempts 900–901: same actions,
        successes, choices).
  - [x] Diagnostics (third world, series 200–207, 100 attempts): success 39.1 against 42.0 for nodes-v2 (series 202
        61 → 29, 205 8 → 16, the others ±2); learned durations mostly 1, the true longer ones rarely found. On the
        history of series 702 the evidence does pick the true duration of sit_near (4: −2200.0 against −2221.7 for 1),
        but the trials that show a duration are rare: offer_treat came right after sit_near 76 times and 2–4 actions
        later 5 times, because the planner puts the preparation just before. Learning a duration needs trials that
        wait on purpose (like the deliberate pairs of the packets). Series 702 with durations: the oscillation is gone
        (2 changes of the nodes instead of about 47, 39.7 s instead of 420 s), 8 successes instead of 20 (one series).
  - [x] Development measure (third world and chain world 200–223, PAI masso_leva P/W and masso_pesante P 100–123),
        paired differences with − without durations, all attempts / last 30: nodes-v2 third world +0.3 ± 5.3 /
        −0.0 ± 6.1, chain world −0.1 ± 0.8 / +0.4 ± 2.9, PAI masso_leva P −3.3 ± 9.0 / +0.7 ± 14.0, W −2.7 ± 8.1 /
        −4.2 ± 12.1, masso_pesante P +0.3 ± 0.4 / +1.4 ± 1.8; selector A+C third world −2.5 ± 2.3 / −1.0 ± 2.4,
        chain world −0.2 ± 0.6 / −0.7 ± 1.1, PAI masso_leva P −9.4 ± 5.3 / −20.8 ± 10.6, W −2.2 ± 4.0 / −7.2 ± 8.0,
        masso_pesante P −0.7 ± 1.0 / −1.0 ± 0.8. The PAI job took about twice as long (masso_leva P 1195 s against
        554 s: four regressions per preparation per attempt, and a replay at every change of a duration).
        Verdict: no gain, a loss for the selector where the boulder blocks the lever; not promising, so no final
        measure (rule of the plan). The option stays off.
  - [x] Cause, method or test? The method as built. (1) The durations are learned from trials that rarely show
        them: the planner puts each preparation just before, so trials where it came 2–4 actions earlier are few
        (5 against 76 on series 702); the evidence then picks d by chance on small numbers, and a wrong d > 1 makes
        the guard skip a preparation that was needed. (2) In PAI-Society a macro-action is not a short step: a
        duration counted in actions has less meaning there. The test is fair (same series, same job, same code with
        the option off identical to before).
  - [x] Corrected test (agreed 2027-01-01; the author: the waiting trials were an obvious need of the first design).
        *Waiting trials*: every `probe_every` = 4 attempts the nodes arm queues the preparation a of a learned
        condition, then g = 1, 2, 3 neutral actions (not in the need, not preparations, chosen at random), then the
        action k that needs a; at most `probe_max` = 6 per preparation. *Bayes-factor prior*: a d above 1 is kept only
        if its log evidence beats d = 1 by ln 10 (`learn_durations(..., min_log_bf)`). Options `wait_probes`,
        `probe_every`, `probe_max`, `probe_gaps`, `dur_bf` in `node_policy.py` (Qwen4, `COMPITO_29.md`, with test);
        variants `nodes-v2w`, `sel4v2enw`. Two integration faults found by Claude with a trace and fixed (one line
        each): `NodeLearnPolicy.start_episode` emptied the queue right after the probe was queued, and
        `NodePlanPolicy.act` plans by itself and never read the queue (so at first 0 probes of 24 were carried out).
        After the fix: option off = same results (8 series); third world 200–207: 5–22 probes carried out per
        series, learned durations much nearer the true ones (say_name and eye_contact 2 in 4 series of 8, sit_near 4
        in 2, the true 1s always 1; still wrong: calm_gesture mostly 1 instead of 2, two spurious long durations).
  - [x] Development measure (same series and cases as above), paired differences with − without (nodes-v2 / sel4v2en),
        all attempts / last 30: nodes-v2w third world −7.9 ± 9.8 / −6.5 ± 11.3, chain world −5.4 ± 5.3 / −2.8 ± 5.8,
        PAI masso_leva P −2.5 ± 11.8 / +6.5 ± 16.2, W +4.4 ± 9.9 / +1.5 ± 14.4, masso_pesante P −1.4 ± 4.0 / +0.0 ±
        5.5; sel4v2enw third world −3.8 ± 5.5 / −4.3 ± 7.7, chain world +3.3 ± 5.8 / +5.1 ± 9.2, PAI masso_leva P
        −12.4 ± 7.2 / −21.9 ± 10.3, W −3.0 ± 2.9 / −6.0 ± 4.1, masso_pesante P −1.5 ± 2.1 / −1.8 ± 3.3. Probes carried
        out per series: nodes alone about 15 of 19 (synthetic worlds) and 7 of 8 (PAI); in the selector only 2–3,
        because a probe runs only when the nodes arm plays. Time per series about equal (third world 8.3 → 7.6 s),
        except the selector in masso_leva P (3.1 → 5.3 s).
  - [x] Cause, method or test? For the nodes alone: the probes cost about 15 of 100 attempts, and in these worlds a
        right duration saves little (the planner already does the preparation just before), so no gain within U.
        For the selector in PAI masso_leva: not the probes (1.6 per series) but durations that keep changing (2–28
        changes in 100 attempts; pull 4, push 2, go_boulder 2–4): every change replays the nodes arm, which becomes
        unstable: the selector elects an arm in 8 series of 24 against 19, the nodes arm in 3 against 10. The Bayes factor compared each d with
        d = 1, not with the d already chosen, so near ties jump back and forth.
  - [x] *Hysteresis* (the author 2027-01-01: "isteresi o una variazione pesata ... che abbia inerzia"): a duration
        changes only if the new d beats the current d by a Bayes factor of 10 (`learn_durations(...,
        against_current=True)`, option `dur_hyst`, Claude; variants `nodes-v2h`, `sel4v2enh`); same measure, paired
        against nodes-v2 / sel4v2en, all / last 30: nodes-v2h third world −7.7 ± 9.7 / −8.2 ± 11.4, chain world
        −5.3 ± 5.3 / −2.6 ± 5.7, PAI masso_leva P −1.2 ± 11.4 / +4.0 ± 18.1, W +4.5 ± 10.5 / −1.4 ± 17.1, masso_pesante
        P −1.3 ± 3.6 / +0.3 ± 5.2; sel4v2enh third world −4.5 ± 5.4 / −4.6 ± 7.9, chain world +3.3 ± 5.8 / +5.1 ± 9.2,
        PAI masso_leva P −13.2 ± 8.5 / −21.1 ± 12.2, W −3.4 ± 3.6 / −5.6 ± 7.1, masso_pesante P −1.5 ± 2.1 / −1.8 ±
        3.3. Time per series as without hysteresis (within 1 s). In masso_leva P the value changes of the durations
        fall only from 9.0 to 6.1 per series, the need changes stay about 10 (7 without durations), the selector
        elects an arm in 7 series of 24 (19 without durations). Cause: the method. With hundreds of rows the log
        evidence of a model that describes the world badly swings by tens of units from one attempt to the next, so a
        threshold of ln 10 = 2.3 hardly acts; in PAI a "condition lasting d actions" is the wrong model (a
        macro-action is not a short step). Verdict: N4 with waiting trials and hysteresis is not promising either;
        options stay off, no final measure.
  - [x] Note on the times of 2027-01-01: an idle Qwen4 server (about 12–15 GB of RAM) stayed up during all the
        measures of the day (stop command that did not work); successes are unaffected (deterministic, identity
        checks passed), times may be somewhat slower, equally for all variants compared.
  - [x] Code removed (2027-01-01, rule of the author: failed trials go to the log and the paper, not into the code):
        the durations, waiting trials, hysteresis and the consistent-learning options are gone from the code; it is
        in commit b092bfa for anyone who wants to rerun them. Results files and COMPITO files stay as records.
  - [ ] *Weighted durations* (the author 2027-01-01: to try after the hysteresis; "ricordiamoci perché potrebbe
        peggiorare"): keep every d with its posterior weight, so "the condition still holds after t actions" is a
        probability, with inertia and no jumps (Bayesian model averaging). Why it may be worse: (1) the planner may
        redo a preparation just in case, making sequences longer exactly where long durations should shorten them;
        (2) if a duration counted in actions describes PAI badly, averaging wrong models gives a smooth wrong answer,
        it removes the instability, not the error; (3) inertia slows learning when the true duration differs from
        the belief; (4) it touches three parts (condition rule, planner, evidence regression: from yes/no to
        probabilities), with more room for errors and possibly more time.
  - [x] *Shared exploration, first design: exploration takes the whole attempt* (2027-01-01, first step of the
        shared graph). When an active packet arm ("order", or "nodes") is in exploration, the attempt is given to it
        whatever Thompson sampling chooses, and it counts for no arm (option `share_explore` of the selector, Qwen4
        `COMPITO_30.md`; variant `sel4v2ens`). Option off = same choices, actions, successes (2 series). Development
        measure, paired against sel4v2en, all / last 30: third world −0.2 ± 7.1 / +1.0 ± 9.5 (15.6 exploration
        attempts per series), chain world +5.4 ± 7.1 / +7.6 ± 9.3 (6.6), PAI masso_leva P −5.2 ± 6.5 / −10.6 ± 12.3
        (8.8), W −3.2 ± 4.2 / −4.0 ± 8.9 (4.5), masso_pesante P −1.7 ± 2.1 / −1.9 ± 2.5 (0.9); time per series about
        equal (third world 7.6 → 8.2 s). In masso_leva P the exploration attempts succeed in 70 of 211 (about 33%
        against about 80% for the selector), and the selector elects an arm in 14 series of 24 instead of 19, more
        often packets (7), which are worse there than the nodes. Not promising: code removed (it is described here
        and in `COMPITO_30.md`). Cause: the design, not the idea. The packets enter exploration after two failed
        attempts of any arm, so whole attempts are taken from an arm that was doing well; the idea of the author is
        that the pairs tried on purpose run *inside* the attempts of the other arms, sharing the cost.
  - [x] *Shared exploration, second design: the pair inside the attempt* (agreed 2027-01-01): when a packet arm wants
        to explore and another arm is chosen, the packet arm plays only its pair (preparation, action) at the start
        of the attempt, then the chosen arm plays the rest, and the attempt counts for it (option `share_pairs`,
        Qwen4 `COMPITO_31.md`; variant `sel4v2enp`). Option off = same results (2 series). Development measure,
        paired against sel4v2en, all / last 30 (shared pairs per series): third world −0.2 ± 4.2 / +3.3 ± 5.9 (4.7),
        chain world +3.7 ± 8.9 / +4.7 ± 10.1 (2.4), PAI masso_leva P −3.1 ± 6.2 / −11.4 ± 12.5 (1.5), W +0.1 ± 1.7 /
        +1.5 ± 2.8 (0.7), masso_pesante P +0.0 ± 0.1 / +0.1 ± 0.3 (0.0). Times about equal (the masso_pesante base
        was timed with three other methods running, so its time is not comparable). Not promising: code removed.
        Cause: in the selector the packets rarely want to explore (0–5 pairs per series), so sharing their pairs
        changes little; in masso_leva P one or two shared pairs change the path of 18 series of 24 and with it the
        elected arm, and the losses of the last 30 come from a few series where an elected arm then fails (108:
        27 → 1, 121: 29 → 2, 112: 30 → 13) while others gain (101: 16 → 30). This is the fragility of the election
        (an elected arm that fails is never put in doubt again; open topic "second-best fallback"), not a cost of
        the pairs.
- [x] **What the arms know (diagnosis, 2027-01-01)**, asked by the author ("secondo me stiamo facendo male
      qualcosa") before building a shared core. Third world, series 200–211, selector sel4v2en, at the end of the
      series: mean posterior mass each arm's link belief (b works only right after a) puts on the true preparations
      of the actions that need one / on wrong preparations / on any preparation of actions that need none: nodes
      0.54 / 0.41 / 0.56, packets 0.55 / 0.40 / 0.54, refutation 0.51 / 0.41 / 0.49 (`experiments/selector/
      an_arm_knowledge.py`; the nodes' own condition dict is not counted). Findings: (1) the arms know almost the
      same, so one shared belief would change little, and the shared-core test was not built; (2) what they learn
      is weak, about 0.5 on true and 0.4 on wrong preparations after 100 attempts: the link model describes badly
      conditions with two possible preparations, conditions that last, and actions that need two conditions; (3)
      success does not follow this knowledge (series 203: knowledge 0.33, 92 successes; series 200: 0.41, 1
      success), and the elected arm is usually not the one that knows most: the methods win by finding a
      sequence that works and repeating it. Lesson for the next design: the limit is what the methods can
      represent, not how the arms choose or explore; a useful graph needs conditions as nodes (what produces a
      condition, how long it lasts, who needs it) and should keep knowledge of the structure apart from memory
      of the sequences that work. Method lessons: a diagnosis of the premise before each change; measures with
      enough power (the system is chaotic: one or two different trials change the path of most series, so 24
      series give ±5–12 points) or less chaotic measures such as the true links learned.
- [x] **Graph with conditions as nodes (last test of the project, 2027-01-01)**; the idea of the author (links
      "then / and / or", conditions, packets as subnetworks), taken from the literature: subtask graph inference
      (Sohn et al. 2020, MSGI: preconditions of each action as an AND/OR rule found by inductive logic programming, in
      practice a decision tree per action). Code by Qwen4 (`COMPITO_32`–`37`, kept as records; the code is not in the
      repository because the test failed). *Rules*: for every step, features "action a was done and worked within the
      last j steps" (j = 1..4), label "the action worked"; one tree per action gives an OR of AND alternatives with
      durations. *Pair nodes* (the author: a node for every two actions in a row, so that a→b and b→a differ): features
      "a then b, both worked, ended within j steps". *Labels*: the action worked if the observed change is nearer its
      effect than the "wrong" effect (−0.25 times it).
  - [x] Step 1, diagnosis of the structure learned (third world, trials of the selector sel4v2en on series 200–211;
        agreement of the learned rule with the true one on the steps of actions that need something; reference "no
        rule" 0.571). True labels (upper bound): tree 0.817, conditions of the nodes of today 0.726; prerequisites
        found: precision 0.93, recall 0.35, no rule for actions that need nothing, durations found (sit_near before
        offer_treat: 4, true). Pair nodes: same numbers (0.817; with estimated labels 0.610): in this world the order
        of two preparations already counts through "the preparation worked". Estimated labels: from the LLM's guess
        of the effects, right in 34% of the steps, tree 0.531; from the refutation's effect model, 64%, tree 0.610;
        from an effect model trained by EM (expectation–maximization: fit the effect on the steps believed to work,
        relabel, repeat) on other series (300–323, 2348 attempts; labels 63% → 77% there), 73% on the new series,
        tree **0.677** against 0.571 for the nodes and for no rule, precision 0.40. Finding: the AND/OR graph with
        durations is the right representation; the limit is seeing from one step whether an action worked (the
        effect depends on the state, the drift and the repetitions), which needs a trained effect model (the
        author: an initial training must exist, and makes sense if it then improves similar problems).
  - [x] Step 2, the graph as the core: the nodes take their conditions and durations from the tree (labels from the
        trained effect model; option `graph_model`), the planner and the guard read the durations. Option off = same
        results (2 series). Third world 200–223, paired: nodes −8.8 ± 8.9 / last 30 −9.3 ± 11.5 (time per series 8.3
        → 9.5 s), selector −6.7 ± 6.4 / −5.3 ± 9.6 (7.6 → 7.6 s). Cause (series 200–207): the learned conditions
        change 19–58 times in 100 attempts (the tree is refitted at every attempt, each change replays the nodes),
        and about half of the prerequisites are wrong (right/wrong 2/4, 10/9, 12/11, 4/11, 10/13, 4/3, 6/13, 1/7):
        with labels right in 73% of the steps the rules are too noisy to plan with. Verdict: not promising; as
        agreed, the project closes here.
- [ ] (Closed 2027-01-01, not done) Next: graph view and decomposer (packets as macro-actions, the selector starts again), with the numeric
      world as one of its tests (the author: a numeric-predictor world only together with other pieces).

  - [x] Step 3, the graph as a review after the first round (the author's idea, 2027-01-01): the selector
        (`sel4v2en`) plays 100 attempts as always; then it builds the graph once from all its attempts, with labels
        given in hindsight (EM on the whole series, started from the trained effect model), and reviews it (failed
        steps explained by a missing prerequisite or not, loops, AND/OR counts, pairs never tried); in 50 more
        attempts it corrects the action of whatever arm plays (missing preparation first), the labels and the graph
        updated every 10 attempts; optionally it probes 10 unexplored pairs. Code by Qwen4 (COMPITO_38, 39), kept in
        the scratch folder. Third world, series 200–223, 150 attempts, first 100 identical in the three conditions
        (checked). Round 2 success: control 66.3 ± 14.8%, graph guard 63.8 ± 14.5%, guard + probes 53.8 ± 12.6%;
        paired with the control: guard −2.5 ± 3.0 points (7 series better, 10 worse), probes −12.6 ± 3.7 (0 better,
        21 worse); 7.8 / 7.8 / 7.2 ms per decision; wall time 1013 s for the three together on 8 workers (the cost of
        building the graph was not timed apart). Diagnosis: the hindsight labels are right in 72.0% of the steps, no
        better than the trained model alone (73%): seeing the whole series adds nothing to the question "did this
        step work". The graph explains 50 of 269 failed steps per series (219 unexplained), its prerequisites have
        precision 0.30 and recall 0.16; it changes at 2.7 of 4 updates (stable, unlike step 2). The probes aim at the
        actions with most unexplained failures, which are mostly label noise, and cost attempts. Cause: the labels,
        not the way the graph is used. Verdict: no gain.
  - [x] Graph as a readable memory (2027-01-01, representation only): arcs "a then b" counted in the winning
        attempts; an arc is certain if it is in at least half of them (the target reached is the only thing observed
        without error). Control series 200–223, 150 attempts: 3.6 certain arcs per series (23 series with wins), 45%
        of them true preparations against 7% of all arcs played; union over the series 35 arcs, precision 0.29,
        recall 0.77 (10 of 13 true preparations), against the LLM's guess (three answers) 81 pairs, precision 0.09,
        recall 0.54. Script `an_route_graph.py` (scratch). **Decision of the author: the graphs are abandoned** (no
        help on the uncertain actions); the article keeps the method found before 2027-01-01 and mentions the graph
        tests briefly.
- [x] **Memory of similar cases** (agreed 2027-01-01, run 2027-01-01 evening; result below). The learned
      beliefs carry little on the links but probably much on the effects (same rules, partner scale only). Memory per
      goal (6 goals, 4 training series each, 200–223, 100 attempts): effects = learned effect of every action
      (`TiedBelief.effect_means`, most played arm, mean over the 4 series) in place of the LLM's guess of the effects,
      same uncertainty; packets = union of the packets found, given ready at the start; cases = wins and plays of
      every arm as pseudo-counts of the selector's Thompson sampling (`case_prior`, weight of one series). New series
      224–247 (same goals, new partners), 100 attempts, conditions A (as now), E (effects), PC (packets + cases),
      F (all three); paired against A on all 100, first 30 and last 30 attempts, U (k = 2), ms per decision, cost
      of the training (24 × 100 attempts). Code: COMPITO_40 (`effect_means`, Qwen4), COMPITO_41 (`case_prior`,
      `packet_memory` in the selector, Qwen4), runner option `_memory`, `make_memory.py`, `_an_memory.py`,
      `run_memory.sh` (Claude); smoke test passed (8 attempts). If it improves it is kept and the project ends;
      if not, the project ends.
        **Result** (new series 224–247, 100 attempts, paired with A, U k = 2): A 39.7% (first 30: 20.8, last 30:
        54.3); E 55.0%, +15.3 ± 12.1 (first 30 +16.9 ± 14.0, last 30 +10.4 ± 14.5); PC 59.6%, +19.9 ± 10.1 (+16.2 ±
        10.9, +18.2 ± 12.4); F 59.2%, +19.5 ± 11.2 (+18.2 ± 13.3, +14.9 ± 12.1); 19 of 24 series better in each;
        ms per decision 7.4 / 7.2 / 7.0 / 6.9. Training: 24 series × 100 attempts, 215 s wall time on 8 workers.
        One goal (5) gains about 50 points with every memory; without it (20 series): E +8.3 ± 10.1, PC +15.1 ± 8.5,
        F +13.7 ± 9.4. The selector elects an arm in 9/24 series at median attempt 63 (A), 17/24 at attempt 43 (F).
        Finding: the memory works; packets and cases give the gain on every goal, the learned effects mainly where
        the LLM's guess of the effects is poor (goal 5); F is not better than PC.
        **Decision of the author: the full memory (F) is kept.** Code and results in `experiments/memory/` (with
        README); reproduced from a fresh flat folder built from the repository: series 200–201 of the training and
        224–225 of the four conditions give the same attempts and the same learned effects, the memory files are
        identical, all unit tests pass. Paper: Section 8.3 (memory, Table 16), Section 8.4 (graph tests, one
        paragraph), abstract, contributions, limitations, future work, conclusion.
- **Project closed (2027-01-01).** The only step left is the Zenodo v2.0 upload by the author, with the DOI to be
      recorded here and in the README.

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
| Selector, packets or conjecture-ucb chosen by Thompson sampling, all worlds (2026-12-22) | within U of the better arm in all 10 cases (largest gap −6.0 ± 8.4, PAI-Society masso_leva); −0.4/−0.5 points near the ceiling; never above "always packets" | works as a safeguard, gains nothing: the bandit never wins |
| Selector with four arms (packets, refutation, nodes, bandit), all worlds (2026-12-22) | within U of the best single method in all 10 cases (old selector: −13.2 ± 6.2 in masso_leva shaped, now −4.9 ± 10.8); PAI masso_leva prize 39.0 ± 4.7, above every single method (+4.2 ± 6.5) and +11.6 ± 7.2 over the old selector; learning ×3 | works: the arms complement each other where the problem is hard |
| Switching off the losing arm (freeze, threshold 5%, not tuned) | −16 to −28% learning time, no loss (largest −1.3 ± 2.2); never in the first world (4 attempts) | works, small gain: the three refutation arms win at similar rates |
| Nodes outside the third world (first run there) | best single method in PAI masso_pesante (93.7 ± 4.5) and masso_leva prize (34.8 ± 6.1), within U of packets; chain world 78.0 (packets 79.6) | works, as good as packets |
| Packets on the first world (never run there before) | 71.5 ± 5.3% against 64.8 (forecast-optimistic, best before), +6.7 ± 5.8; +10.6 ± 4.2 over conjecture-ucb | works: the "bandit-friendly" world is not a bandit's win |
| Improved nodes, nodes-v2 = all answers + nodes from packets + no repeat of actions that changed nothing (new series, 2026-12-23) | PAI masso_leva prize 83.6 ± 4.6% (nodes 39.3, packets 34.5; +44.3 ± 6.6 over nodes); masso_leva shaped 70.3 ± 8.8 (+22.9 ± 12.8), with N3 alone 81.2 ± 5.4; masso_pesante 99.4 ± 0.3 (+6.0 ± 5.2); chain world 80.0 (+1.9 ± 4.8); third world 51.9 (−0.7 ± 8.6, the development gain of N2 did not repeat); same cost per step | works where actions can change nothing (PAI-Society); no gain in the synthetic worlds |
| Selector with nodes-v2 among its arms | masso_leva prize 59.2 ± 7.9: +24.5 ± 8.4 over the four-arm selector but −24.4 ± 8.6 below nodes-v2 alone (nodes chosen 70%); masso_leva shaped −19.4 ± 8.0 below N3 alone; elsewhere within U | falls short when one arm is far better: Thompson sampling per attempt concentrates too slowly in 100 attempts |
| No repeat of actions that changed nothing for every method and inside the selector (C; new series 800–823 / 300–323) | PAI boulder on lever: packets 34.0 → 72.0% (P), 40.3 → 78.6% (W); refutation 39.2 → 65.7, 50.5 → 82.9; selector 57.6 → 76.3 (+18.7 ± 11.5), 60.5 → 80.5 (+20.0 ± 9.5), within U of the best single method in every PAI case, also in the last 30 attempts (+1.0 ± 14.6, −4.3 ± 8.5); synthetic worlds unchanged | works: the fix of the PAI-Society failure belongs to all methods, not to the nodes |
| Elect the winner (A: probability ≥ 95%, ≥ 10 attempts) | success −2.2 to +0.4 (within U) everywhere; fires late (attempt 40–63); learning 15 → 6 ms per transition where one arm clearly wins | no gain in success, saves time |
| Selector in the third world (new series) | −10.8 ± 9.0 against packets, −16.0 ± 11.8 in the last 30; attempts split among packets 41%, refutation 33%, nodes 21% | falls short: packets learn from the pairs they try on purpose, and splitting the attempts slows down exactly that arm |
| Order score of the selector (how much the refutation believes in order links) | does not fall when the order does not matter (0.52–0.62, rules off); 0.96 with a flat rule guess | not calibrated; the choice comes from the successes |
| DecideKV 1.4.1 instead of the version used in the paper | conjectures differ by 0.09–0.11 on average, same sign 94–98%, 2.3 s instead of 3.3 s (3 states) | compatible, not identical |

Code: `experiments/action/`, `experiments/society/` (real case). Raw results: `experiments/action/results/`, `step4b/results_*.json`,
`step4b/step3c/results_cond_*.json`.

## 3. Ideas not done

- **Graph review with the true labels of the simulator** (2027-01-01): would say whether the review could help if the
  steps were labelled right; not done: the agent never has those labels; the author closed the graphs.
- **Win/loss contrast to find the preparations** (2027-01-01): not done: confounded by time (the agent wins more as it
  learns), no contrast in series that win almost always or never, a weak penalty for a missing preparation (−0.25 of
  the effect), many pairs for few attempts, and circular when fed back (the winning routes are what the arms already
  do).
- **Graph with vector arcs in a space of state nodes** (the author, 2027-01-01): the direction from the estimated start
  state to the target could guide the choice; not done: actions come as sequences and there is no clear way to treat
  them as vectors.
- **Graph memory as the start of similar cases** (2027-01-01): replaced by the memory of beliefs, packets and cases,
  which keeps the effects (the graph keeps only 3.6 arcs per series).

- Nodes proposed by the trials: done as N2 (section 2), gain in development not confirmed on new series.
- Selector that concentrates faster on a far better arm: done (A and C, section 2); a weaker prior (B) dropped,
  as A covers it.
- Shared deliberate exploration: the pairs tried on purpose by packets also run when another arm plays, so that
  splitting the attempts does not slow packets down (cause of the third-world gap) — proposed 2026-12-23; it is one of
  the gains expected from the shared graph (below).
- A faster election (lower threshold) — not tried: it would be tuned on these results; to test on development
  series first if wanted.
- Learning how long a condition lasts, instead of assuming it counts only just before — postponed.
- Chronos as a watcher of the planned path; a weighted forecaster — postponed (no sign of a gain).
- Comparison with methods built for subtask graphs (MSGI) or with reinforcement learning — needed for credibility,
  not done.
- PAI-Society: a sixth quantity "my lever can be reached" (the refutation has 5 state variables: needs a change to
  the method) — not done, needs the author's decision.
- PAI-Society: remembering within an attempt which actions changed nothing (no repeats): done as N3 for the nodes
  (section 2), not yet for packets and refutation.
- Selector, "cost rule": when the bandit succeeds as often as packets, move to the bandit and stop updating packets
  (about 20 times faster) — proposed 2026-12-22, postponed by the author in favour of the test on all worlds.
- A world made for a numeric predictor (the author's idea, 2026-12-22): only the past course of the quantities and
  numeric answers are known, so a forecaster of the series (or a bandit) starts with the advantage; the test is whether
  the selector then picks it. If such a method wins only on its own world, it is useful only as an arm of the
  selector, feeding the rest of the program. Postponed by the author (2026-12-22): only together with the decomposer or other pieces, since a
  forecaster alone (Chronos) already exists.
- Selector with three arms (packets, refutation, bandit): done, with the nodes as fourth arm (section 2).
- Once the selector has chosen, stop updating the losing arm: done as option `freeze` (section 2); a stronger rule
  (higher threshold, or switching off earlier) would save more, not tried to avoid tuning on these results.
- Decomposer (the author's idea, 2026-12-22): the packets found become new macro-actions, and the selector starts again
  on the richer set (selector -> method -> decomposer -> selector ...); a world split into elementary actions may need
  packets, the same world seen through the packets may be bandit-friendly — postponed until after the selector.
- *Persistence and shortest paths* (the author, 2026-12-26): with durations, planning looks like a shortest-path
  problem solved by persistence: the shortest path is the one that holds whole, because each of its parts persists
  long enough. To use in the graph phase (a path in the action graph is valid if every link persists until it is
  used).
- *Hopeless series*: where every arm fails (third world series 912: 0 of 300), no arm is elected and all keep learning
  to the end; a rule to stop or to switch would save time there, but changes the results: a separate test.
- *Second-best fallback* (the author, 2026-12-23): when the chosen method converges to an unconvincing level, try the
  second in the ranking; a selector may err now and then to be faster. Not started.
- *A selector that learns* (the author, 2026-12-23): today the selector starts from zero on every task and learns
  nothing across tasks; the case library (below) and the shared graph are two ways to give it memory.
- *Case library for the selector* (the author, 2026-12-23): for each arm a set of clear example problems on which it
  is known to win; an LLM, DecideKV or an embedding space finds the example closest to the current problem, and that
  sets the selector's starting prior (instead of the order score). Not started; to plan with the decomposer.
- *One graph for all methods* (the author, 2026-12-23): start from all action nodes linked to all, cut links between
  starting actions, give each link a probability (LLM conjecture), cut the links refuted by the trials and consolidate
  the directed ones ("1 then 2"); packets become labelled subnetworks; links may mean "then", "and", "or". Most of it
  exists, spread over refutation (link probabilities), packets (consolidated paths) and nodes (and/or conditions);
  the gain would be one shared state (the arms of the selector learn separately today, ×3 cost), exploration of the
  links neither cut nor consolidated, a picture readable by a person or an LLM, and work on sparse subnetworks:
  save the fine graph, load only the coarse one (packets as single nodes) when working on it, then go back to the
  fine graph and remove the links the coarse work showed useless; the arm may change by subnetwork. Planned as the
  data structure of the decomposer (first step: a read-only graph view of the current methods), not a spin-off.
  The author (2026-12-23): sharing alone is worth it, and splitting the graph may show why one method beats another
  in a region; it should also help the hand-written heuristics, which this application has many of.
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
- *Memory of similar cases*: what the selector learned on earlier series with the same goal, given at the start of a
  new series: *effects* (learned effect of every action, `TiedBelief.effect_means`), *packets* (ready packets,
  `packet_memory`), *cases* (wins and plays of every arm as pseudo-counts, `case_prior`); one file per goal
  `mem_g<goal>.json` (`make_memory.py`). Conditions A (none), E, PC, F (all three, kept).
- *Graph of conditions* (abandoned): AND/OR rules with durations learned by decision trees on labels "this step
  worked" (subtask graph inference); tried as the core of the nodes, as a review after the first round, and as a
  readable memory of the routes to the target (certain arcs: in at least half of the winning attempts).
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

**Selector**
- *Selector* (`SelectorPolicy`): before every attempt chooses which arm plays; both arms learn from every trial.
- *Order arm*: packets. *Bandit arm*: conjecture-ucb. *Locked* (mode `order` / `bandit`): always the same arm.
- *Order score*: mean over the actions of the believed probability that the action works only after another; it shifts
  the prior of Thompson sampling.
- *Best fixed method / oracle*: the method with the highest success in a world, chosen after the fact.
- *Chain world without rules* (`"_rules": []`): the chain world with chains, recency, context and costly mistakes off.
- *Selector with more arms* (`selector_policy_n.SelectorPolicy`): arms `order` (packets), `refute` (refutation alone),
  `nodes` (conditions as nodes, from Qwen4's guess), `bandit` (conjecture-ucb). Variants (`selector_variants.py`):
  `sel2` / `sel3` / `sel4` = 2 / 3 / 4 arms; final `f` = with *freeze*; `lock-refute`, `lock-nodes` = one arm only.
- *Freeze* ("switch off the losing arm"): an arm whose probability of being the best falls below 5%, after at least
  3 attempts, stops learning and is never chosen again.
- *Best single method*: the best of all methods measured on a world, chosen after the runs.
- *Cost rule*, *decomposer*: ideas postponed (section 3).

**Improved nodes** (options of `NodeLearnPolicy`, variants in `selector_variants.py`)
- *N1* (`guess_index="all"`): node candidates from all three answers of the LLM, not only the first.
- *N2* (`from_packets=True`): every consecutive pair of a packet found by the trials becomes a node candidate.
- *N3* (`avoid_noop=True`, "no repeat"): within an attempt, an action that left the state exactly the same is not
  chosen again until the state changes; a random other action is played instead.
- *nodes-v2*: N1 + N2 + N3. *nodes-noop*: N3 only. *sel4v2*: the four-arm selector with nodes-v2 as nodes arm.

- *EvidenceCache*: memory of the rows of the regression of `learn`, per set of conditions; same results, less time.
- *Consistent learning* (`consistent_learn`): a condition is added only if the drop rule would keep it.
- *Oscillation*: a condition added and dropped at alternate attempts; every change replays the whole history.

**Selector fixes** (options of `selector_policy_n.SelectorPolicy`)
- *Elect* (`elect=True`, `elect_p=0.95`, `elect_min=10`): when an arm is the best with probability ≥ 95% (same draws
  as freeze) and has played at least 10 attempts, it becomes the only arm that plays and learns.
- *No repeat for every arm* (`avoid_noop=True`): the selector replaces an action that left the state exactly the same
  with a random other one, whatever arm proposed it. Variants: `sel4v2e` (elect), `sel4v2n` (no repeat), `sel4v2en`
  (both), `lock-order-n`, `lock-refute-n`, `lock-bandit-n` (single methods with no repeat).
- *Last 30*: success in the last 30 of 100 attempts, after the selector has chosen.

**Measures**
- *Series*: one task repeated for 100 attempts. Series 200–223: used to develop the methods; 600–623: new, run once; 700–723 (chain worlds) and 200–223
  (PAI-Society): new series for the improved nodes, after development on 200–223 and 100–123.
- *Last 30*: success in the last 30 attempts of a series. *U*: expanded uncertainty, k = 2, bootstrap over series.
