set -e
cd /e/AI/PAI_1shot
R=experiments/action/run.py
M27="hf.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ2_S"
LLM=llm-zero,llm-fewshot,llm-digest
echo "=== 27B step 1: conjecture policies (builds the 27B conjecture cache), 4 episodes"
python -u $R --model "$M27" --resident 5 --partners 60 --order partner1 --policies conjecture-optimistic,conjecture-ucb --runs 1 --out fair27_conj_long.json
for K in 0 4; do
  echo "=== 27B step 2: LLM, K=$K, first episode"
  python -u $R --model "$M27" --resident 5 --partners 60 --order partner1 --episodes 1 --demos $K --policies $LLM --runs 1 --out fair27_k${K}_llm.json
done
echo "=== 8B step 3: hybrids, 4 episodes"
python -u $R --partners 120 --order partner1 --policies hybrid-explore,hybrid-shortlist,hybrid-optimistic-digest --runs 1 --out hybrid8_long.json
echo "=== BATCH DONE"
