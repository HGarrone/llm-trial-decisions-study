set -e
cd /e/AI/PAI_1shot
R=experiments/action/run.py
NL=random,forecast,linucb,forecast-optimistic,conjecture,conjecture-optimistic,conjecture-ucb,oracle
LLM=llm-zero,llm-fewshot,llm-digest
for K in 0 2 4 8; do
  echo "=== step 1: non-LLM, K=$K"
  python -u $R --order partner1 --episodes 1 --demos $K --policies $NL --runs 2 --out fair_k${K}_nl.json
done
for K in 0 4 2 8; do
  echo "=== step 2: LLM, K=$K"
  python -u $R --order partner1 --episodes 1 --demos $K --policies $LLM --runs 1 --out fair_k${K}_llm.json
done
echo "=== step 3: LLM long-term"
python -u $R --order partner1 --policies $LLM --runs 1 --out fair_long_llm.json
echo "=== BATCH DONE"
