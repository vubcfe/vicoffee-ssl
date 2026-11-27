# Local versus global self-supervised pretraining for smallholder coffee mapping

Code and per-run results for the paper

> Bui, C.V. *Local versus global self-supervised pretraining for smallholder coffee mapping from Sentinel-2 time
> series with scarce labels and persistent clouds.* (manuscript in preparation)

The study pretrains a small pixel time-series transformer as a masked autoencoder (MAE) on unlabelled Sentinel-2
imagery of the study region. It compares this local model with training from scratch and with global pretrained
encoders: Presto, Galileo and TESSERA. All experiments use the ViCoffee-S2 benchmark (Bui, 2026) and its fixed
evaluation protocol:
- 10 labelled sites tested in 5 spatial folds;
- nested label subsets of 5, 10, 50 and 100%;
- 3 seeds;
- the test site as the statistical unit.

## Contents

| Path | Content |
|---|---|
| `common.py` | Paths, encoder, MAE, masking strategies, monthly composites |
| `pretrain_mae.py` | MAE pretraining on the unlabelled windows (masks `rand`, `span`, `cloud`, `season`, `cloudsame`; date or monthly input; window subsets) |
| `finetune.py` | Fine-tuning and linear probes: scratch, local MAE, Presto, Galileo |
| `rf_sites.py` | The dataset paper's random-forest baseline with per-site metrics |
| `tessera_fetch.py`, `tessera_eval.py` | TESSERA v1.1 embeddings for the labelled sites; linear / MLP heads on them |
| `robust_eval.py` | Test-time perturbations: thinned dates, missing season, uncorrected co-registration, simulated shifts |
| `cross_year_eval.py` | 2025 models applied unchanged to 2023 and 2024 |
| `analyze.py`, `robust_analyze.py`, `xyear_analyze.py` | Site-level contrasts, bootstrap CIs, Wilcoxon and sign-flip tests, Holm correction |
| `paper/make_figures.py`, `paper/make_supplement.py` | Figures 2–6 and Supplementary Tables S1–S9 |
| `runs/ft/`, `runs/robust/`, `runs/xyear/` | Raw results: one row per method × year × fold × seed × label share × test site |
| `runs/pretrain/` | Logs of every pretraining run |
| `runs/analysis/` | Analysis outputs as used in the paper |
| `runs/norm.npz` | The fixed per-band normalisation statistics |

Method names in the result files: `scratch`, `scratch-mon` (monthly input), `mae-<mask>` (local MAE),
`*-ps3` (three pretraining seeds, fine-tuning seed s uses pretraining seed s), `data-<subset>` (span MAE on a subset
of windows), `presto`, `galileo-<size>`, `tessera-<head>`, `rf`. The suffix `-lin` marks a frozen encoder with a
linear head, `@lr<x>` a non-default fine-tuning learning rate, and `-orig` a model trained on the uncorrected
co-registration arrays.

## Reproducing the tables and figures from the stored results (no GPU)

```bash
conda env create -f environment.yml && conda activate vicoffee-ssl
python analyze.py                 # -> runs/analysis/report.md, primary.csv, secondary.csv, summary_*.csv
python robust_analyze.py          # -> runs/analysis/robust_*.csv
python xyear_analyze.py           # -> runs/analysis/xyear_*.csv
python paper/make_figures.py      # -> paper/figures/
python paper/make_supplement.py   # -> paper/supplement.md
```

## Re-running the experiments

1. **Data.** Download ViCoffee-S2 v3 (doi:[10.17632/x72bs74bg6.3](https://doi.org/10.17632/x72bs74bg6.3), CC BY 4.0)
   and point `VICOFFEE_DATA` at its `data/` folder. See `env.example.sh` for all variables.
2. **Global models.** Run `./setup_external.sh`. It clones Presto and Galileo at the commits used and downloads the
   Galileo tiny and base weights.
3. **TESSERA** (optional). In a separate environment (`environment-tessera.yml`), run `python tessera_fetch.py`. It
   reads the public TESSERA v1.1 store anonymously from AWS. Missing embeddings (< 0.1% of labelled pixels) are set
   to zero before standardisation in `tessera_eval.py`.

Example commands:

```bash
# pretraining (one run per seed s = 0, 1, 2)
python pretrain_mae.py --tag mae-span_s0 --mask span --ratio 0.45 --seed 0
python pretrain_mae.py --tag mae-rand75_s0 --mask rand --ratio 0.75 --seed 0
python pretrain_mae.py --tag mae-cloud_s0 --mask cloud --seed 0
python pretrain_mae.py --tag mae-mon_s0 --input monthly --mask rand --ratio 0.45 --seed 0
python pretrain_mae.py --tag data-n14_s1 --mask span --ratio 0.45 --windows n14 --subset-seed 1 --seed 1

# fine-tuning ({seed} is replaced by the fine-tuning seed)
python finetune.py --name scratch --init scratch --years 2025 --out runs/ft/scratch_2025.csv
python finetune.py --name mae-span-ps3 --init "runs/pretrain/mae-span_s{seed}/ckpt.pt" --years 2025 --out runs/ft/mae-span-ps3_2025.csv
python finetune.py --name presto --init presto --input monthly --years 2025 --out runs/ft/presto_2025.csv
python finetune.py --name galileo-tiny --init galileo-tiny --input monthly --years 2025 --out runs/ft/galileo-tiny_2025.csv
python finetune.py --name galileo-base-lin --init galileo-base --input monthly --freeze --years 2025 --ratios 0.05 --out runs/ft/galileo-base-lin_2025.csv
python tessera_eval.py --head lin
python rf_sites.py

# robustness and cross-year transfer of the saved 2025 models
python robust_eval.py --methods scratch,mae-rand,mae-span-ps3,presto --ratios 0.05,1.0
python cross_year_eval.py --methods scratch,mae-span-ps3,galileo-tiny --ratios 0.05,1.0
```

`finetune.py` also accepts `--folds`, `--ratios` and `--lr`, so runs can be split across GPUs. Its output CSVs can be
concatenated, because the analysis scripts read every file in `runs/ft/`. The reported runs used 2 × RTX 4090; one
pretraining run takes about 25 minutes. Results can differ in the last digit between GPUs and library versions.

The pretrained MAE checkpoints are not stored in git and will be attached to the archived release.

## Licences and credits

- **Code:** MIT (see `LICENSE`).
- **Results in `runs/`:** CC BY 4.0.
- **ViCoffee-S2:** CC BY 4.0 (Bui, 2026, *Data in Brief* 69, 113453, doi:10.1016/j.dib.2026.113453).
- **Presto, Galileo and TESSERA:** these belong to their authors and are used under their own licences. Cite:
  - Tseng et al., 2023 (arXiv:2304.14065);
  - Tseng et al., 2025 (ICML, PMLR 267);
  - Feng et al., 2026 (CVPR).
