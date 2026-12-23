# Multi-Turn Image Editing: MagicBrush Experiments

My part of a four-person group project for **AI6132 Generative AI for Visual Synthesis** at Nanyang Technological University (NTU), Singapore, 2026.

The group studied what happens when an image is edited several times in a row by instruction-guided diffusion editors ("make the sky pink", then "add a boat", then "remove the tree"):

- **RQ1:** Does the rest of the picture drift away from the original as edits pile up?
- **RQ2:** Does the order of the instructions matter more than the random seed?
- **RQ3:** Does restricting each edit to its region (a mask) reduce the drift?

Each member ran one editor. I ran the **MagicBrush** editor (InstructPix2Pix fine-tuned on the human-annotated MagicBrush dataset) through every experiment and its evaluation.

## What I did

- Ran the editor on the MagicBrush test split on Kaggle (2× NVIDIA T4): 3,356 edits across the experiments below, at a median of 23.9 s per edit and 2.7 GB of GPU memory.
- Ran a one-factor hyper-parameter sweep (7 settings × 60 dev edits) to check the default settings.
- Ran the multi-turn chains, a no-edit control, all six instruction orders plus repeated seeds, and masked (spatially constrained) editing.
- Split the long runs across two Kaggle notebooks in parallel and merged the outputs for evaluation.
- Scored the edits with LPIPS, DINO and CLIP inside and outside the edit masks, with paired 95% confidence intervals and a Wilcoxon test.
- Prepared the group's presentation and IEEE-format report.

## Results (MagicBrush editor)

Drift is measured as LPIPS to the original image outside the edited region (lower is better). Full tables: [`results/summary.md`](results/summary.md).

| Question | Result |
|---|---|
| **RQ1:** does drift build up? | Yes. At turn 3, drift is **0.106** for a single edit but **0.205** when the edits are chained: a gap of **+0.099** (95% CI ±0.012, 199 three-turn sessions). |
| Effect of fine-tuning | First-turn drift is **0.086**, against 0.166 for plain InstructPix2Pix, so fine-tuning on MagicBrush roughly halves it. Drift still grows with every turn. |
| **RQ2:** does order matter? | Less than the seed. The median variation across the six orders is **0.170**, against **0.233** across seeds. Order beat seed variation in only 2 of 27 sessions. |
| **RQ3:** do masks help? | Yes. Keeping each edit inside its mask cut turn-3 drift by **0.180** and raised DINO similarity outside the mask by **0.093**, without weakening the edit. The masks come from the dataset, so this is an upper bound. |
| Settings | No setting in the sweep differed from the default by more than its 95% CI (about ±0.015 to 0.025), so the defaults were kept. |

## Setup

- **Model:** [`vinesmsuic/magicbrush-jul7`](https://huggingface.co/vinesmsuic/magicbrush-jul7), the diffusers port of the authors' `MagicBrush-epoch-52-step-4999` checkpoint
- **Data:** MagicBrush test split ([`osunlp/MagicBrush`](https://huggingface.co/datasets/osunlp/MagicBrush)): 535 sessions, 1,053 instructions. The images are not included here because the authors ask that the test set is not redistributed.
- **Settings:** 100 steps, text guidance 7.5, image guidance 1.5, Euler-ancestral sampler, fp16, seed 42, long side 512 px
- **Metrics:** LPIPS and DINO similarity outside the masks (preservation); CLIP directional similarity and LPIPS to the target inside the masks (edit quality); seconds and peak GPU memory per edit
- **Hardware:** Kaggle, 2× NVIDIA T4

## Code

The experiment pipeline was written by the team and lives in the group's repository. This repository documents my experiments and results.

## Team

AI6132 Group 8: Bansal Siya · Balamurugan Harini · Lakshmi Narasimhan Adityaraj · Paramatmuni Sahith Siddharth

## Reference

K. Zhang, L. Mo, W. Chen, H. Sun, Y. Su. *MagicBrush: A Manually Annotated Dataset for Instruction-Guided Image Editing.* NeurIPS 2023. [Code](https://github.com/OSU-NLP-Group/MagicBrush)
