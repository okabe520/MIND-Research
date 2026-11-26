# UniTRec-CEP

CEP adds metadata signals to the reproduced UniTRec Epoch 2 model. The generative branch averages the decoder log probabilities for the scored candidate title tokens, conditioned on the user history. The discriminative branch applies the learned linear scorer to the candidate decoder end-of-sequence state. UniTRec ranks by the sum of the per-impression log-softmax scores from these branches. This ordering is equivalent in exact arithmetic to ranking by the sum of the branch logits. CEP uses that sum, denoted by $U_i$, before standardization.

```mermaid
flowchart LR
    U[Frozen UniTRec branch logits] --> Z[Standardize within impression]
    H[Supplied reading history] --> C[Category count and entity overlap]
    T[Eligible Train click counts] --> P[Empty-history popularity]
    Z --> F[Frozen CEP fusion]
    C --> F
    P --> F
    F --> R[Stable candidate ranking]
```

For a candidate $i$, $C_i$ counts the most recent 50 supplied clicked articles whose category matches the candidate's category. $E_i=|W_i\cap\bigcup_{h\in H_{50}}W_h|$, where $W_a$ is the set of distinct Wikidata IDs in the title and abstract entity fields of article $a$. An unmatched signal is zero.

For candidate vector $x$ in an impression, $Z(x_i)=(x_i-\bar{x})/\sqrt{\max(\operatorname{Var}(x),10^{-12})}$, with population variance over the full supplied candidate list. Constant signals standardize to zero. The frozen scoring rule is

$$
S_i=\begin{cases}
Z(U_i)+0.05Z(C_i)+0.05Z(E_i), & |H|>0,\\
Z(U_i)+0.15Z(P_i), & |H|=0.
\end{cases}
$$

$P_i$ counts clicked observations of the candidate in MIND-small Train through November 13, excluding all 2,500 author-holdout impressions. The cold-start branch uses both original UniTRec logits. Items unseen in eligible click logs contribute zero raw popularity. During rolling internal validation, an override with unavailable historical logs falls back to the saved original ranks. Stable descending CEP order breaks exact score ties by candidate position.

## Evaluation

The full 2,500-impression author holdout selected the method by user-disjoint, date-outer nDCG@10. The 1,490-impression common subset is a secondary comparison. The independent panel uses a fixed sample of 73,152 MIND-large Dev impressions from users absent from MIND-small Train and Dev. Its sampling procedure and seed were fixed before results were read.

The primary endpoint is impression-macro nDCG@10. Intervals use 10,000 paired user-cluster bootstrap draws. Two-sided tests flip paired user clusters, with Holm correction across AUC, MRR, and nDCG@5.

[Configuration](../configs/cep.json) · [Internal leaderboard](../experiments/selection/optimized_validation_leaderboard.csv) · [Small paired results](../results/small/paired.csv) · [Large paired results](../results/large/paired.csv)

## Research decision

- **Problem.** The NOVA direction used official Dev to discover the GBDT Exposure enhancement.
- **Evidence.** Corrected comparison on all 2,500 author-held-out impressions ranked CEP first at 51.662294% outer nDCG@10. Exposure fusion was 0.331198 pp below UniTRec.
- **Decision.** Adopt and freeze CEP after common internal validation.
- **Outcome.** The frozen recipe improved all four metrics on official Small Dev and on the preregistered user-disjoint Large panel.
