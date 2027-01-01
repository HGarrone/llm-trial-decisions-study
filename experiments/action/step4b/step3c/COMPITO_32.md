# COMPITO 32 — learn the preconditions of the actions as AND/OR rules (new file subtask_graph.py)

Create the new file `subtask_graph.py` and its test `test_subtask_graph.py`. Do not change any other file.
Use numpy and scikit-learn (`from sklearn.tree import DecisionTreeClassifier`).

## Idea (subtask graph inference, Sohn et al. 2020)

An agent does attempts; each attempt is a list of steps `(s, k, y)`: state before (numpy array of V floats), action
index k (int in 0..K-1), observed change y (numpy array of V floats). An action works only if its preconditions hold;
a precondition is "action a was done, and worked, within the last j steps". The rule of an action is an OR of
alternatives, each alternative an AND of such literals. We learn it with one decision tree per action.

## Functions

1. `step_labels(attempt, G, wrong_factor=-0.25)`
   - `attempt`: list of `(s, k, y)`; `G`: numpy array K x V, the expected change of each action when it works.
   - For each step: `g = G[k]`, `w = wrong_factor * np.abs(g)` (the change when it does not work),
     `mid = 0.5 * (g @ g + w @ g)`; label 1 if `float(y @ g) > mid` else 0 (if `g @ g == 0`, label 1).
   - Returns a list of ints, one per step.

2. `recency_features(actions, ok, K, W=4)`
   - `actions`: list of action indices of one attempt; `ok`: list of 0/1 of the same length.
   - Returns a numpy array of shape (len(actions), K * W): row t, column `a * W + (j - 1)` is 1.0 if some step i with
     `t - j <= i <= t - 1` has `actions[i] == a` and `ok[i] == 1`, else 0.0 (j = 1..W).

3. `fit_rules(history, G, K, W=4, max_depth=4, min_leaf=3, min_n=8, p_min=0.5)`
   - `history`: list of attempts. Build, for every action k, the rows (features of the step, label of the step) of all
     steps whose action is k, over all attempts (features and labels computed per attempt with the two functions
     above).
   - If action k has fewer than `min_n` rows, or all its labels are equal, it gets no rule (it is left out).
   - Otherwise fit `DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_leaf, random_state=0)`.
     Walk every root-to-leaf path (use `tree_.children_left`, `tree_.children_right`, `tree_.feature`,
     `tree_.threshold`, `tree_.value`). For a leaf whose fraction of label 1 is above `p_min`, collect the *positive*
     literals of its path (the branches where feature > threshold, i.e. the feature is 1); each positive literal is
     the pair `(a, j)` with `a = f // W`, `j = f % W + 1`. Negative branches are ignored (a precondition never hurts).
   - If one such leaf has no positive literal, the action works without preconditions: it gets no rule.
   - Otherwise the rule of k is the list of alternatives, each a tuple of `(a, j)` pairs sorted, without repeats
     (same alternative twice kept once); inside one alternative, if the same `a` appears with several j keep the
     largest j.
   - Returns a dict `{k: [alternative, ...]}` with only the actions that have a rule.

4. `rule_holds(alt_list, recent)` — `recent`: list of `(action, ok)` of the previous steps, most recent first.
   True if some alternative has all its literals `(a, j)` satisfied: `(a, 1)` is among the first j items of
   `recent`. Returns True if `alt_list` is empty or None.

## Test (test_subtask_graph.py)

- `recency_features([1, 2, 3], [1, 1, 1], K=4, W=2)`: row 2 has column `2*2+0` = 1 (action 2 one step back) and
  column `1*2+1` = 1 (action 1 two steps back), column `1*2+0` = 0.
- Synthetic history, K = 5, V = 2, `G = np.array([[1.0, 0.0]] * 5)`; 300 attempts of 6 random actions (numpy rng
  seed 0). Action 3 works only if action 1 worked within the last 2 steps; action 4 works only if action 0 OR action 2
  worked in the step just before; the other actions always work. Make y = G[k] when it works and `-0.25*|G[k]|` when
  not, plus normal noise with sd 0.05 (same rng). Then `fit_rules(history, G, 5)` gives a rule for 3 whose
  alternatives all contain action 1 with j >= 2, a rule for 4 with two alternatives, one containing action 0 and one
  containing action 2, and no rule for 0, 1, 2.
- `rule_holds([((1, 2),)], [(0, 1), (1, 1)])` is True; `rule_holds([((1, 1),)], [(0, 1), (1, 1)])` is False;
  `rule_holds([], [])` is True.

Run `python test_subtask_graph.py`.
