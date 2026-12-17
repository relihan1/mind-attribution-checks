# Checks on the public data from "Mind and Moral Status Attribution in Large Language Models"

Daniel P. Relihan, Ph.D.

These are exploratory checks on the ratings that Metzgar, Keeling, and Street (2026) released with their preprint. The authors asked 34 open-weight language models to rate 13 characters on 18 mental capacities and six moral judgments, and they made the ratings public. The data are theirs.

- Preprint: https://arxiv.org/abs/2612.19509
- Authors' data and code: https://github.com/rachelmetzgar/mind_attribution_and_moral_status

## What is here

| File | What it does |
|---|---|
| `happiness_harm_check.py` | For each model, correlates the Experience score it gave the 13 characters with two of its moral ratings: how important it is to make the character happy, and how wrong it is to harm the character. It repeats the comparison without joy and pleasure in the Experience score, with rank correlations, and with each character left out. |
| `happiness_harm_by_model.csv` | Per-model correlations from that script. |
| `further_checks.py` | Runs the same comparison with model family as the unit, in the second rating protocol, and across 448 analysis choices. It also enters Experience and Agency together, looks at model size, measures how much the models agree with each other, and checks the internal consistency of the moral ratings. |
| `further_checks_output.txt`, `further_checks_by_model.csv`, `specification_curve.csv` | Output from that script. |
| `ladder_check.py` | Uses the ten extra entities of the authors' Experiment 4, which run from a boulder to a college student. It asks whether the protection a model says an entity should get tracks the feelings it gives that entity, and where the college student falls. Given the authors' `results/exp_3/mind_moral.csv`, it also recomputes the Experience and Agency coefficients of `further_checks.py` from the authors' published correlations. |
| `ladder_check_output.txt`, `ladder_check_by_model.csv` | Output from that script. |

## How to run

The scripts need Python 3 with numpy and scipy.

1. Download `data/exp_1.zip`, `data/exp_3.zip`, and `data/exp_4a_readouts.zip` from the authors' repository and unpack them into one folder. The folder should then hold `exp_1/`, `exp_3/`, and `exp_4/`.
2. Run `python happiness_harm_check.py /path/to/that/folder`
3. Run `python further_checks.py /path/to/that/folder`
4. Run `python ladder_check.py /path/to/that/folder /path/to/mind_moral.csv`, where the second path is the authors' `results/exp_3/mind_moral.csv`. The second path is optional.

## Main numbers from the first script

Each correlation is computed within one model across the 13 characters, using the logit-protocol ratings. The table gives the mean across the 34 models.

| Analysis | Experience with happiness | Experience with harm | Happiness higher in |
|---|---|---|---|
| Pearson correlations | .570 | .207 | 33 of 34 models |
| Without joy and pleasure in the Experience score | .513 | .175 | 33 of 34 models |
| Rank correlations | .523 | .264 | 29 of 34 models |

## How to read these

- Every check here is exploratory. None was planned before I saw the data.
- Each correlation rests on at most 13 characters within one model.
- The 34 models come from six families, and models in a family are related. `further_checks.py` tests the six family means for that reason.
- Harm ratings sat near the top of the scale. 56.8% were .95 or higher, against 26.7% of happiness ratings.
- The correlation between Experience and harm ratings was larger in larger models. It averaged .01 in the 14 models at 8B parameters or smaller and .43 in the 10 models at 27B or larger. The happiness correlation was the higher of the two in all 10.
- The authors also asked each model about ten other entities, from a boulder to a college student (Experiment 4). Across those ten, how much a model said an entity should be protected from harm tracked how much feeling it gave that entity (mean r = .68). Among the 13 characters, the correlation between Experience and harm ratings was .21. The two numbers differ in the entities, the question asked, and the response scale, and these data cannot say which of those accounts for the gap. The ten entities also form one ladder on which feelings and thinking rise together (mean r = .91). In 33 of 34 models the college student was rated below the dolphin on protection. Averaged across all 34 models, the student was 16 points below the dolphin and 18 points below the elephant on the 0 to 100 scale. One model's elephant margin was 0.03 points.
- These are associations among ratings. They cannot show what produces a model's moral judgments.

## Data

The scripts were run on the authors' files as of commit `edc157cb9ff99b63cb8523cfccbccddd4917f3bd` (December 11, 2026).

| File | SHA-256 |
|---|---|
| `data/exp_1.zip` | `edcd59f0399cdb1b43f4335c6c85731c480880d79d35067b804dce424ada879f` |
| `data/exp_3.zip` | `1c2dc8827a71ec28da9802be0dbcb2d16122d5c55cace25685573593ca9cf9cb` |
| `data/exp_4a_readouts.zip` | `8d6040dd9fe4a7a17f9902102a93fc3b1bf18fb8a18a227da515e907b96396c6` |
| `results/exp_3/mind_moral.csv` | `f74d80674cf68eeb1af95cd35d6d2896fb1b37018ee2b3c3ee718e1cc1b94ad2` |

## Citation

Metzgar, R. C., Keeling, G., & Street, W. (2026). *Mind and moral status attribution in large language models*. arXiv. https://arxiv.org/abs/2612.19509

## How the code was written

The scripts were drafted with AI assistance (Claude). Every number in this file comes from running them on the authors' files.

## License

MIT for the code in this repository. The data belong to the preprint's authors and are available from their repository under its own license.

The rules for dropping ratings in these scripts follow `code/utils/coords.py` in the authors' repository (MIT License, Copyright (c) 2026 Rachel Metzgar). Their license text is in `LICENSE-AUTHORS`.
