# Executive summary

**UniTRec + GBDT Exposure ranks first among 24 directly verified configurations and first among 26 configurations with direct or source-verified evidence.** The fixed reference scored **44.424910% nDCG@10** on the complete official Dev. Its 12-fit GBDT mean was **44.423043%**. The closest direct comparator is the original UniTRec reproduction at **43.939407%**, a paired gain of **+0.485503 pp** with 95% CI **[+0.4168, +0.5543]**. The highest distinct external published method admitted here is DIGAT at **43.39%**.

CAST-Rec's **54.19%** comes from an evaluation built on a filtered 1,809-user Small subset. ONCE's **44.48%** uses GPT-generated task inputs and its exact examination still needs to be linked to its score. IP2's **44.42%** uses a minimum history and cannot establish a tie. PCRec's **44.17%** has public code, but the paper-run selector and raw-score ties remain unresolved.

The directly verified collection includes project implementations and controlled variants. The project repository is private. The leaderboard identifies independently public author code separately from project-local implementations. Official Dev informed the earlier discovery of the GBDT family. Model-level claims are scoped to the audited set and the fixed November 15 examination.

[Full report](VERIFIED_BENCHMARK_REPORT.md) · [Direct table](DIRECTLY_VERIFIED_LEADERBOARD.csv) · [Source-verified table](SOURCE_VERIFIED_LEADERBOARD.csv)
