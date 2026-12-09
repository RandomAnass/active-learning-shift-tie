<h1 align="center">Active Preference Learning Under Deployment Shift and Ties</h1>

<p align="center">
  Anass Al ammiri, Sebastian Schmidt, Stephan Günnemann<br>
  Technical University of Munich<br>
  NeurIPS 2026 Workshop on Foundations of LLM Post-Training in Changing Environments (FLLMPT)
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=bDw5hHjmtA"><img src="https://img.shields.io/badge/Paper-OpenReview-8c1b13.svg" alt="Paper"></a>
  <a href="https://randomanass.github.io/active-learning-shift-tie/"><img src="https://img.shields.io/badge/Project-Page-2f6fb3.svg" alt="Project page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="https://randomanass.github.io/active-learning-shift-tie/"><img src="docs/media/teaser.gif" width="100%" alt="Left: the parameter a pooled reward model learns, against the share of labels from source 1; with 20% of labels it converges to 0.5 instead of the deployment-optimal 0.8, and importance weights move it back. Right: Fisher information of one comparison against the predicted reward difference; as the tie parameter grows past 3 the single peak at zero splits into two."></a>
</p>

---

A reward model is trained on human preference labels ("response A is better than B"). The labels come
from several **sources**, such as task domains or rater groups, and the model will be used on a
**deployment mix** `q` of those sources that differs from the mix available for labelling. Raters can
also answer **"tie"**. For a fixed labelling budget:

1. **Where should labels come from?** When sources disagree, changing how many labels each source
   gets moves the fitted reward model itself. Importance weighting keeps the deployment objective fixed;
   the paper derives the source allocation with the smallest variance among such weighted designs.
2. **Which comparisons should be labelled when ties are allowed?** In the Rao-Kupper model the tie
   parameter `ν` sets how likely a tie is between two equally good responses (`ν = 1`: never, `ν = 3`:
   half the time). Above `ν = 3` the most informative comparison is no longer the closest pair.

The experiments (SHP, UltraFeedback, HH-RLHF, Arena-55k, chess and others) test both ideas.

## Layout

```
experiments/    code of all experiments (feature extraction, source allocation, pair selection with ties)
results/        result records (JSON, CSV) behind the tables and figures of the paper
docs/           project page
```

## Setup

```sh
pip install -r requirements.txt
```

Datasets, hardware and the command for each experiment are listed in [experiments/README.md](experiments/README.md).

## Results

Table 1: source allocation at deployment tilt `λ = 0.8`, `T = 4,000` labels, 20 paired seeds. Entries
are reductions in deployment log loss (the primary endpoint) and accuracy gains in points; positive
favours the first method.

| Contrast | SHP loss | SHP acc. | UF loss | UF acc. | HH loss | HH acc. |
|---|---|---|---|---|---|---|
| Opt-IW vs Pool-IW | +0.0356* | +2.88* | +0.0279 | +2.19* | -0.0299 | +1.28* |
| Opt-IW vs feasible count matching | -0.0005 | -0.47* | +0.0101 | -0.03 | +0.0018 | -0.05 |
| Placement-variance vs sandwich A-optimal | +0.0111* | +1.60* | -0.0041 | +0.37 | -0.0141 | +1.13* |

Table 2: pair selection with ties, ternary accuracy differences in points.

| Setting | History `ν̂` | Contrast | T=2k | T=10k |
|---|---|---|---|---|
| Arena-55k | 2.04 | zero vs off-center | +0.68* | +0.31* |
| UF/Flan-NIV2 | 2.23 | zero vs off-center | +0.63* | +0.57* |
| UF truthfulness, adapted | 3.29 | history-calibrated peak vs zero | +0.33* | -0.25 |
| UF/UltraChat | 5.33 | history-calibrated peak vs zero | -0.28 | -0.76* |

Stars: significant after Benjamini-Hochberg correction. Opt-IW is better than Pool-IW on accuracy
everywhere but on log loss only on SHP, and it does not outperform feasible count matching. Selecting
comparisons near the Rao-Kupper information peak is not a reliable acquisition rule.

## Citation

```bibtex
@inproceedings{alammiri2026active,
  title     = {Active Preference Learning Under Deployment Shift and Ties},
  author    = {Al ammiri, Anass and Schmidt, Sebastian and G{\"u}nnemann, Stephan},
  booktitle = {NeurIPS 2026 Workshop on Foundations of LLM Post-Training in Changing Environments},
  year      = {2026},
  url       = {https://openreview.net/forum?id=bDw5hHjmtA}
}
```

## License

MIT, see [LICENSE](LICENSE).
