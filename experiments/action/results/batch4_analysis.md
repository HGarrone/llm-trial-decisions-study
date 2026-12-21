
## Long term (4 episodes, K=0): 27B conjecture (60 partners)

| policy | success % | cold % | wrong/step | ms/decision | ep1 | ep2 | ep3 | ep4 |
|---|---|---|---|---|---|---|---|---|
| conjecture-optimistic@27B | 70.4 ± 7.7 | 60.0 ± 12.7 | 0.28 | 4.1 ± 0.5 | 60 | 72 | 75 | 75 |
| conjecture-ucb@27B | 71.2 ± 8.1 | 65.0 ± 12.3 | 0.26 | 0.2 ± 0.0 | 65 | 70 | 73 | 77 |
| conjecture-optimistic | 62.5 ± 8.3 | 56.7 ± 13.0 | 0.29 | 3.9 ± 0.1 | 57 | 55 | 75 | 63 |
| conjecture-ucb | 61.3 ± 8.8 | 60.0 ± 12.9 | 0.29 | 0.2 ± 0.0 | 60 | 62 | 67 | 57 |
| linucb | 56.2 ± 7.6 | 60.0 ± 12.8 | 0.34 | 0.2 ± 0.0 | 60 | 48 | 62 | 55 |
| forecast-optimistic | 61.3 ± 6.5 | 45.0 ± 12.7 | 0.31 | 3.9 ± 0.1 | 45 | 63 | 63 | 73 |
| forecast | 42.5 ± 6.7 | 33.3 ± 14.0 | 0.41 | 3.8 ± 0.1 | 33 | 40 | 49 | 48 |

Paired differences (success, points, ± U k=2, sign-flip p):

- conjecture-optimistic@27B − conjecture-optimistic: success +7.9 ± 6.3 (p=0.0212); cold +3.3 ± 12.4 (p=0.7941)
- conjecture-optimistic@27B − conjecture-ucb: success +9.2 ± 6.8 (p=0.0132); cold +0.0 ± 11.5 (p=1.0000)
- conjecture-optimistic@27B − linucb: success +14.2 ± 7.3 (p=0.0005); cold +0.0 ± 11.4 (p=1.0000)
- conjecture-optimistic@27B − forecast-optimistic: success +9.2 ± 6.9 (p=0.0159); cold +15.0 ± 14.0 (p=0.0623)
- conjecture-optimistic@27B − forecast: success +27.9 ± 6.3 (p=0.0001); cold +26.7 ± 12.3 (p=0.0004)
- conjecture-ucb@27B − conjecture-optimistic: success +8.8 ± 6.9 (p=0.0211); cold +8.3 ± 12.8 (p=0.3050)
- conjecture-ucb@27B − conjecture-ucb: success +10.0 ± 6.6 (p=0.0064); cold +5.0 ± 12.8 (p=0.6084)
- conjecture-ucb@27B − linucb: success +15.0 ± 8.2 (p=0.0010); cold +5.0 ± 12.7 (p=0.6147)
- conjecture-ucb@27B − forecast-optimistic: success +10.0 ± 7.6 (p=0.0184); cold +20.0 ± 12.9 (p=0.0075)
- conjecture-ucb@27B − forecast: success +28.7 ± 7.2 (p=0.0001); cold +31.7 ± 12.3 (p=0.0001)

## First episode, K=0 demonstrations: 27B LLM policies (60 partners)

| policy | success % | cold % | wrong/step | ms/decision |
|---|---|---|---|---|
| llm-zero@27B | 38.3 ± 13.0 | 38.3 ± 13.0 | 0.29 | 284.0 ± 10.0 |
| llm-fewshot@27B | 33.3 ± 12.5 | 33.3 ± 12.5 | 0.28 | 419.4 ± 45.9 |
| llm-digest@27B | 48.3 ± 13.4 | 48.3 ± 13.4 | 0.19 | 437.0 ± 22.8 |
| llm-zero | 38.3 ± 12.8 | 38.3 ± 12.8 | 0.30 | 115.7 ± 2.1 |
| llm-fewshot | 45.0 ± 13.1 | 45.0 ± 13.1 | 0.24 | 147.9 ± 13.6 |
| llm-digest | 40.0 ± 12.7 | 40.0 ± 12.7 | 0.26 | 226.9 ± 4.4 |
| linucb | 60.0 ± 12.8 | 60.0 ± 12.8 | 0.31 | 0.2 ± 0.0 |
| forecast-optimistic | 45.0 ± 12.7 | 45.0 ± 12.7 | 0.32 | 3.9 ± 0.6 |

Paired differences (success, points, ± U k=2, sign-flip p):

- llm-zero@27B − llm-zero: success +0.0 ± 13.9 (p=1.0000); cold +0.0 ± 13.9 (p=1.0000)
- llm-zero@27B − llm-fewshot: success -6.7 ± 14.5 (p=0.5015); cold -6.7 ± 14.5 (p=0.5015)
- llm-zero@27B − llm-digest: success -1.7 ± 13.7 (p=1.0000); cold -1.7 ± 13.7 (p=1.0000)
- llm-zero@27B − linucb: success -21.7 ± 15.1 (p=0.0128); cold -21.7 ± 15.1 (p=0.0128)
- llm-zero@27B − forecast-optimistic: success -6.7 ± 16.7 (p=0.5700); cold -6.7 ± 16.7 (p=0.5700)
- llm-fewshot@27B − llm-zero: success -5.0 ± 13.4 (p=0.6223); cold -5.0 ± 13.4 (p=0.6223)
- llm-fewshot@27B − llm-fewshot: success -11.7 ± 13.9 (p=0.1665); cold -11.7 ± 13.9 (p=0.1665)
- llm-fewshot@27B − llm-digest: success -6.7 ± 13.2 (p=0.4478); cold -6.7 ± 13.2 (p=0.4478)
- llm-fewshot@27B − linucb: success -26.7 ± 15.7 (p=0.0034); cold -26.7 ± 15.7 (p=0.0034)
- llm-fewshot@27B − forecast-optimistic: success -11.7 ± 16.3 (p=0.2387); cold -11.7 ± 16.3 (p=0.2387)
- llm-digest@27B − llm-zero: success +10.0 ± 14.7 (p=0.2663); cold +10.0 ± 14.7 (p=0.2663)
- llm-digest@27B − llm-fewshot: success +3.3 ± 15.0 (p=0.8159); cold +3.3 ± 15.0 (p=0.8159)
- llm-digest@27B − llm-digest: success +8.3 ± 14.6 (p=0.3553); cold +8.3 ± 14.6 (p=0.3553)
- llm-digest@27B − linucb: success -11.7 ± 14.5 (p=0.1701); cold -11.7 ± 14.5 (p=0.1701)
- llm-digest@27B − forecast-optimistic: success +3.3 ± 15.1 (p=0.8218); cold +3.3 ± 15.1 (p=0.8218)

## First episode, K=4 demonstrations: 27B LLM policies (60 partners)

| policy | success % | cold % | wrong/step | ms/decision |
|---|---|---|---|---|
| llm-zero@27B | 38.3 ± 13.0 | 38.3 ± 13.0 | 0.29 | 284.0 ± 9.8 |
| llm-fewshot@27B | 55.0 ± 12.8 | 55.0 ± 12.8 | 0.19 | 549.3 ± 23.3 |
| llm-digest@27B | 85.0 ± 9.1 | 85.0 ± 9.1 | 0.10 | 455.3 ± 19.2 |
| llm-zero | 38.3 ± 12.8 | 38.3 ± 12.8 | 0.30 | 115.2 ± 1.8 |
| llm-fewshot | 48.3 ± 12.8 | 48.3 ± 12.8 | 0.25 | 182.6 ± 4.5 |
| llm-digest | 73.3 ± 11.2 | 73.3 ± 11.2 | 0.15 | 239.5 ± 5.4 |
| linucb | 66.7 ± 12.0 | 66.7 ± 12.0 | 0.22 | 0.2 ± 0.0 |
| forecast-optimistic | 68.3 ± 12.3 | 68.3 ± 12.3 | 0.21 | 4.0 ± 0.2 |

Paired differences (success, points, ± U k=2, sign-flip p):

- llm-zero@27B − llm-zero: success +0.0 ± 13.9 (p=1.0000); cold +0.0 ± 13.9 (p=1.0000)
- llm-zero@27B − llm-fewshot: success -10.0 ± 15.8 (p=0.3062); cold -10.0 ± 15.8 (p=0.3062)
- llm-zero@27B − llm-digest: success -35.0 ± 15.5 (p=0.0001); cold -35.0 ± 15.5 (p=0.0001)
- llm-zero@27B − linucb: success -28.3 ± 17.8 (p=0.0055); cold -28.3 ± 17.8 (p=0.0055)
- llm-zero@27B − forecast-optimistic: success -30.0 ± 15.9 (p=0.0019); cold -30.0 ± 15.9 (p=0.0019)
- llm-fewshot@27B − llm-zero: success +16.7 ± 15.4 (p=0.0620); cold +16.7 ± 15.4 (p=0.0620)
- llm-fewshot@27B − llm-fewshot: success +6.7 ± 14.1 (p=0.4709); cold +6.7 ± 14.1 (p=0.4709)
- llm-fewshot@27B − llm-digest: success -18.3 ± 11.9 (p=0.0071); cold -18.3 ± 11.9 (p=0.0071)
- llm-fewshot@27B − linucb: success -11.7 ± 16.1 (p=0.2158); cold -11.7 ± 16.1 (p=0.2158)
- llm-fewshot@27B − forecast-optimistic: success -13.3 ± 16.7 (p=0.1747); cold -13.3 ± 16.7 (p=0.1747)
- llm-digest@27B − llm-zero: success +46.7 ± 16.2 (p=0.0001); cold +46.7 ± 16.2 (p=0.0001)
- llm-digest@27B − llm-fewshot: success +36.7 ± 15.7 (p=0.0001); cold +36.7 ± 15.7 (p=0.0001)
- llm-digest@27B − llm-digest: success +11.7 ± 11.6 (p=0.0957); cold +11.7 ± 11.6 (p=0.0957)
- llm-digest@27B − linucb: success +18.3 ± 13.1 (p=0.0136); cold +18.3 ± 13.1 (p=0.0136)
- llm-digest@27B − forecast-optimistic: success +16.7 ± 13.5 (p=0.0305); cold +16.7 ± 13.5 (p=0.0305)

## Long term (4 episodes, K=0): hybrids, Qwen3-8B (120 partners)

| policy | success % | cold % | wrong/step | ms/decision | ep1 | ep2 | ep3 | ep4 |
|---|---|---|---|---|---|---|---|---|
| hybrid-explore | 61.9 ± 5.1 | 60.8 ± 8.9 | 0.29 | 251.3 ± 2.6 | 61 | 63 | 58 | 65 |
| hybrid-shortlist | 67.9 ± 4.3 | 50.0 ± 9.3 | 0.30 | 246.5 ± 1.6 | 50 | 65 | 74 | 82 |
| hybrid-optimistic-digest | 64.2 ± 5.4 | 53.3 ± 9.1 | 0.30 | 362.7 ± 1.4 | 53 | 63 | 70 | 70 |
| linucb | 57.7 ± 5.0 | 59.2 ± 9.0 | 0.34 | 0.2 ± 0.0 | 59 | 50 | 58 | 63 |
| forecast-optimistic | 64.8 ± 4.1 | 49.2 ± 9.2 | 0.31 | 3.9 ± 0.1 | 49 | 65 | 68 | 78 |
| llm-digest | 34.4 ± 5.3 | 35.0 ± 8.5 | 0.37 | 246.4 ± 2.1 | 35 | 28 | 33 | 41 |
| llm-zero | 30.0 ± 5.5 | 35.8 ± 8.7 | 0.36 | 116.3 ± 1.0 | 36 | 33 | 20 | 31 |

Paired differences (success, points, ± U k=2, sign-flip p):

- hybrid-explore − linucb: success +4.2 ± 5.8 (p=0.1756); cold +1.7 ± 6.6 (p=0.8071)
- hybrid-explore − forecast-optimistic: success -2.9 ± 4.7 (p=0.2588); cold +11.7 ± 8.5 (p=0.0124)
- hybrid-explore − llm-digest: success +27.5 ± 5.8 (p=0.0001); cold +25.8 ± 10.7 (p=0.0001)
- hybrid-explore − llm-zero: success +31.9 ± 5.9 (p=0.0001); cold +25.0 ± 10.4 (p=0.0001)
- hybrid-shortlist − linucb: success +10.2 ± 4.7 (p=0.0002); cold -9.2 ± 8.3 (p=0.0409)
- hybrid-shortlist − forecast-optimistic: success +3.1 ± 3.6 (p=0.1152); cold +0.8 ± 8.2 (p=1.0000)
- hybrid-shortlist − llm-digest: success +33.5 ± 6.0 (p=0.0001); cold +15.0 ± 11.7 (p=0.0180)
- hybrid-shortlist − llm-zero: success +37.9 ± 5.9 (p=0.0001); cold +14.2 ± 11.1 (p=0.0187)
- hybrid-optimistic-digest − linucb: success +6.5 ± 5.9 (p=0.0361); cold -5.8 ± 11.2 (p=0.3766)
- hybrid-optimistic-digest − forecast-optimistic: success -0.6 ± 6.1 (p=0.8885); cold +4.2 ± 10.8 (p=0.5359)
- hybrid-optimistic-digest − llm-digest: success +29.8 ± 6.1 (p=0.0001); cold +18.3 ± 11.0 (p=0.0033)
- hybrid-optimistic-digest − llm-zero: success +34.2 ± 5.7 (p=0.0001); cold +17.5 ± 10.3 (p=0.0020)
