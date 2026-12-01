# Copilot evaluation (2026-11-30T13:56:39+00:00)

CUAD test split: 9 contracts, 27 positive and 9 negative questions. Model `gemini-3.5-flash-lite`, embeddings `gemini-embedding-2`, top-k = 6.

| Metric | Result |
|---|---|
| Retrieval recall@6 | 96.3% |
| Answers with a correct citation | 81.5% |
| Citations verified in source text | 100.0% |
| Correct "not in contract" on negatives | 88.9% |
| Wrongly said "not in contract" on positives | 7.4% |
| Avg. answer latency | 3.4 s |
