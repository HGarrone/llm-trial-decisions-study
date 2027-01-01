# Memory of similar cases: run in the flat run/ folder of the main README (also copy experiments/memory/*.py and
# experiments/memory/spec_*.txt there). About 25 minutes on 8 workers; no local model may run meanwhile (timings).
set -e; export OMP_NUM_THREADS=1
python run4b.py 200 24 8 $(cat spec_train.txt) | tee mem_train.log                   # 1. training: series 200-223, 100 attempts
python make_memory.py r4b/coM_train_200.json results/mem_g | tee -a mem_train.log   # 2. one memory file per goal
python run4b.py 224 24 8 $(cat spec_test.txt) | tee mem_test.log                    # 3. new series 224-247: A, E, PC, F
python an_memory.py | tee mem_result.txt                                              # 4. paired analysis
