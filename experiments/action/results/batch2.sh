set -e
cd /e/AI/PAI_1shot
R=experiments/action/run.py
NEW=forecast-optimistic,conjecture,conjecture-optimistic,conjecture-ucb
ALLNL=random,forecast,linucb,forecast-optimistic,conjecture,conjecture-optimistic,conjecture-ucb,oracle
echo "=== step 1: orig, new conditions"
python -u $R --order orig --policies $NEW --runs 2 --out order_orig_new.json
for o in rev shuffle1 shuffle2 shuffle3 shuffle4 shuffle5; do
  echo "=== step 2: order $o"
  python -u $R --order $o --policies $ALLNL --runs 2 --out order_$o.json
done
echo "=== step 3: order shuffled per partner"
python -u $R --order partner1 --policies random,forecast,linucb,forecast-optimistic,conjecture,conjecture-analogy,conjecture-optimistic,conjecture-ucb,oracle --runs 2 --out order_partner1.json
echo "=== step 4: llm-zero reversed"
python -u $R --order rev --policies llm-zero --runs 1 --out order_rev_llmzero.json
echo "=== BATCH DONE"
