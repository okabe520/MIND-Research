# Code Provenance

| Component | Source | Reuse type | Implementation |
|---|---|---|---|
| BERT and tokenizer | [Transformers 4.44.2](https://github.com/huggingface/transformers/tree/v4.44.2/src/transformers/models/bert), `bert-base-uncased` | Imported library | `BertModel` and `AutoTokenizer` are called directly. |
| Tensor operations and optimization | [PyTorch 2.5.1](https://github.com/pytorch/pytorch/tree/v2.5.1) | Imported library | Torch modules, autograd and Adam. NumPy, SciPy, scikit-learn, Matplotlib and psutil are also imported. |
| Poly Attention, category weighting, weighted predictor and disagreement | [MINER, Li et al. (2022)](https://aclanthology.org/2022.findings-acl.29/) | Paper-based project implementation | [Full-BERT](../src/fullbert/miner.py) and [frozen](../src/frozen/formal_core.py) implementations of the model equations. |
| History-length interest count | [MIND/Tmall, Li et al. (2019), Eq. 9](https://arxiv.org/abs/1904.08030) | Paper-based project implementation | `formal_core.active` applies the length rule with integer/clamping conventions. |
| Spectrum allocation and reconstruction | [AirRec](https://doi.org/10.1145/3840395) | Paper-inspired project experiment | MINER attention spectra and a shared Gaussian projection in [structural modules](../src/structural/). |
| Preprocessing, sampling, training and saved state | [MIND data](https://aclanthology.org/2020.acl-main.331/), local modules | Project implementation | Temporal split, category handling, same-exposure negatives, gradient accumulation and local training. |
| Category pooling, scoring interventions, statistics and benchmarks | `src/simplified/`, `src/analysis/`, `tools/evaluate.py` | Project experimental code | Pooling controls, population fallback, user-cluster bootstrap and workload timing. |
| Short metric helpers and Win32 bindings | [MIND evaluator](https://github.com/msnews/MIND/blob/master/evaluate.py), local utilities | Origin uncertain | Available records do not establish whether these short blocks were adapted from source or implemented from definitions/API documentation. |
| Copied/adapted third-party source | No confirmed case | Source copying/adaptation | The helper origins above remain unresolved. |

Library terms: [PyTorch license](https://github.com/pytorch/pytorch/blob/v2.5.1/LICENSE), [Transformers Apache-2.0 license](https://github.com/huggingface/transformers/blob/v4.44.2/LICENSE). Data and pretrained model assets have separate terms.
