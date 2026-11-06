# GOLD PANNING: Strategic Context Shuffling for Needle-in-Haystack Reasoning

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.09770"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.09770-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.09770](https://arxiv.org/abs/2510.09770) |
|:---|:---|
| **Domain** | Long-context retrieval / black-box LLM inference |
| **TL;DR** | The paper exploits position bias as a calibrated signal to find relevant documents in long contexts with fewer repeated queries. |

## Summary

GOLD PANNING addresses needle-in-haystack retrieval where one relevant document is hidden among many distractors. It calibrates how reliable each context position is, then repeatedly reorders documents and performs Bayesian belief updates from model citations. The key finding is that anchoring high-belief documents in reliable positions beats both random permutation self-consistency and entropy-driven probing when position bias is exploitable.

## Problem

Long-context question answering and retrieval systems often receive many candidate documents but only a small subset contains the information needed to answer the query. The problem is to identify the relevant document or documents reliably when the model used to inspect the context may be sensitive to where evidence appears in the input.

## The paper's method

GOLD PANNING is a black-box inference-time framework that treats context positions as noisy detectors with calibrated true-positive and false-positive citation rates. It turns model position bias into a search signal instead of trying to remove or average it away.

## Key results of the paper

- GP-BELIEF matches PSC with 30-65% fewer queries in the paper's main long-context experiments.
- On Gemma-3-12B PIR, GP-BELIEF reaches about 0.88 F1 by round 4, exceeding PSC's round-8 result of about 0.82.
- Sparse `K=11` calibration approximates full diagnosticity profiles with mean absolute residual below 0.071 across reported models/tasks.

## Run it

```bash
pip install sciworld
sw research 2510.09770 --mode innovate --agent claude-code
sw evaluate 2510.09770
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

