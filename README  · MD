# TADE: Task-Aware Denoising of 12-Lead ECGs for Decision Preservation
 
Code for the paper
 
> S. Singha, P. Dhar, and A. H. Irfan, "TADE: Task-Aware Denoising of 12-Lead ECGs for Decision Preservation,"
> submitted to *IEEE Journal of Biomedical and Health Informatics*.
 
ECG denoisers are usually selected by waveform fidelity (SNR, PRD), but their output is read by diagnostic
classifiers. TADE trains a 1-D U-Net denoiser against a **frozen 12-lead diagnostic teacher**, so that the denoised
ECG keeps the diagnosis the clean ECG would receive. The objective is
 
```
L_total = L_rec + λ1·L_logit + λ2·L_feat + λ3·L_morph        (λ1, λ2, λ3) = (0.1, 0.03, 0.3)
```
 
- `L_rec`: mean absolute reconstruction error
- `L_logit`: binary cross-entropy against the teacher's soft outputs on the clean ECG
- `L_feat`: mean squared error between teacher features (512-d) of denoised and clean ECGs
- `L_morph`: absolute error weighted on P, QRS, T and R regions
 
The evaluation is decision-level: the record-level flip rate, newly induced false normalization (pathological ECGs
called normal only after processing), macro-AUC, F1 and calibration. All tests are patient-clustered, use five
training seeds, and are repeated with three held-out classifiers that never take part in training.
 
| Component | Model | Parameters | Role |
|---|---|---|---|
| Teacher (T3) | XResNet1D-SE | 5,930,637 | 5-class classifier (NORM, MI, STTC, CD, HYP), trained on clean ECGs, then frozen |
| Student (TADE) | 1-D U-Net with global residual | 2,365,516 | denoiser |
| Control (A0) | same U-Net, `L_rec` only | 2,365,516 | reconstruction-only baseline |
| H1 / H2 / H3 | Inception1D / CNN-Transformer / CNN-BiGRU | 490,117 / 635,205 / 564,485 | held-out evaluators, never used for training or selection |
| Classical | band-pass 0.5–40 Hz, median baseline + low-pass, wavelet db6 | – | baselines |
 
## Repository layout
 
```
TADE-ECG/
├── notebooks/
│   ├── 01_data_preparation.ipynb          # PTB-XL-HQ, NSTDB noise, test grid, LOO sets, Chapman–Shaoxing, LUDB, morphology targets
│   ├── 02_tade_main.ipynb                 # classifiers, teacher, λ search, A0 + TADE × 5 seeds, test grid, hypothesis tests
│   ├── 03_tade_stage1_ablation_ludb.ipynb # loss-term ablation (18 runs) + LUDB morphology   (STAGE = 1)
│   └── 04_tade_stage2_loo_external.ipynb  # leave-one-noise-out (18 runs) + external test  (STAGE = 2)
├── scripts/
│   ├── make_fig4_conditions.py            # Fig. 4 from the logged values (no data needed)
│   └── make_fig4_from_table.py            # Fig. 4 from tade_ml/results/tables (after running the notebooks)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```
 
All notebooks are stored **with their outputs** from the runs reported in the paper, so every number can be checked
against the logs without re-running anything. Notebook 01 writes the helper modules it needs
(`signal_metrics.py`, `classical_denoisers.py`, `delineation.py`, `morphology_metrics.py`) into its output folder
`code/`; notebooks 02–04 import them from there.
 
## Data
 
No data are redistributed here. All four databases are public on PhysioNet:
 
| Database | Version | Use |
|---|---|---|
| [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) | 1.0.3 | training, validation and test (quality-controlled subset PTB-XL-HQ, 15,672 ECGs, patient-disjoint folds 1–8 / 9 / 10) |
| [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/) | 1.0.0 | baseline wander (BW), electrode motion (EM), muscle artifact (MA); split by time 60 / 20 / 20 % |
| [Chapman–Shaoxing (PhysioNet/CinC Challenge 2020)](https://physionet.org/content/challenge-2020/1.0.2/) | 1.0.2 | external test, 1,995 ECGs × 9 conditions = 17,955 inputs |
| [LUDB](https://physionet.org/content/ludb/1.0.1/) | 1.0.1 | expert P/QRS/T boundaries, 200 ECGs × 9 conditions = 1,800 inputs |
 
Notebook 01 resamples every ECG to 250 Hz, band-passes it (0.5–40 Hz, zero phase), z-scores each lead over the
10-s window and builds fixed noisy/clean pairs at 0, 3, 6, 9 and 12 dB (training and validation) and 0, 6 and 12 dB
(test: 1,565 ECGs × 3 noise types × 3 levels = 14,085 inputs). All random draws use seed 0, so the record lists,
noise manifests and arrays are regenerated exactly; `data_fingerprint.csv` in its output lets you confirm this.
 
## Environment
 
The paper's results were produced on Kaggle with Python 3.13, PyTorch 2.11.0 (CUDA 13.0) and one NVIDIA Tesla T4
(16 GB), with mixed precision.
 
```bash
pip install -r requirements.txt
```
 
## How to reproduce
 
The notebooks are written for Kaggle (12-hour session limit). Each one resumes from the output of the previous one
attached as an **Input**, and finished trainings are never repeated. A time budget (`TRAIN_BUDGET_H = 10.5`) stops
new trainings before the session limit; anything unfinished continues when the same notebook is run again with its
own previous output attached.
 
| Step | Notebook | Attach as Input | Produces | Time (T4) |
|---|---|---|---|---|
| 1 | `01_data_preparation.ipynb` | PTB-XL, NSTDB, Chapman–Shaoxing, LUDB | `tade/` data release: `data/`, `code/`, `config/`, `tables/` | CPU |
| 2 | `02_tade_main.ipynb` | output of step 1 | classifiers, teacher, λ, A0 + TADE (seeds 0–4), test-grid evaluation, tests | ≈ 6 h |
| 3 | `03_tade_stage1_ablation_ludb.ipynb` | outputs of steps 1 and 2 | ablation A1–A3, A5, B2, B3 (seeds 0–2), LUDB morphology | ≈ 9.5–10 h |
| 4 | `04_tade_stage2_loo_external.ipynb` | outputs of steps 1 and 3 | leave-one-noise-out A0/TADE (seeds 0–2), Chapman–Shaoxing test | ≈ 9.5 h |
 
On Kaggle: GPU T4 and Internet on, then *Save Version → Save & Run All*. Notebooks 03 and 04 are the same code with
a different `STAGE` switch in Step 1; they replace runs 2–4 described at the top of notebook 02.
 
**Running elsewhere.** Change the dataset paths in the first cell of notebook 01 (`PTBXL_DIR`, `NSTDB_DIR`,
`EXT12_DIR`, `LUDB_DIR`, `WORK`) and `ROOT` / `OUT` in Step 1 of notebooks 02–04. Notebooks 03 and 04 look for the
earlier output under `/kaggle/input`; elsewhere, set `RUN1_OUTPUT` in their Step 1 to the folder that contains
`teacher/teacher_best.json`. `FAST_DEV = True` runs the whole pipeline on a small subset in about ten minutes.
 
## Where each result in the paper comes from
 
Notebook 01 writes its tables to `tade/tables/`; notebooks 02–04 write everything to `tade_ml/`, with result tables
in `tade_ml/results/tables/`.
 
| Paper | File | Notebook / step |
|---|---|---|
| Table I (data and exclusions) | `table1_hq_selection_flow.csv`, `table2_cohort_by_split.csv` (in `tade/tables/`) | 01 |
| LUDB, classical filters | `table7_ludb_morphology_snr6.csv`, `table7d_record_level_bootstrap.csv` (in `tade/tables/`) | 01 |
| Table II (classifiers) | `P1_teacher_candidates.csv`, `P1_clean_test_classifiers.csv` | 02, Steps 8–9 |
| Table III (λ search) | `P3_lambda_search_val.csv` | 02, Step 13 |
| Table IV (test grid) | `T9_test_grid_signal.csv`, `T9_T11_T14_test_grid_diagnostic.csv`, `HT_student_tests.csv` | 02, Steps 15–16 |
| Table V (TADE vs A0 across seeds) | `HT_student_across_seeds.csv` | 02, Step 16 |
| Table VI (per class) | `PC_student_test_grid_per_class.csv`, `HT_student_per_class.csv` | 02, Step 17 |
| Table VII (unseen noise, external) | `T12_unseen_noise_mean.csv`, `T12_tests_*.csv`, `T13_internal_vs_external.csv`, `T13_external_*.csv` | 04, Steps 21–22 |
| Table VIII (ablation) | `T10_mean_sd.csv`, `T10_tests_vs_A0_across_seeds.csv` | 03, Step 18 |
| LUDB morphology (Sec. IV-G) | `T15_ludb_median_by_lead.csv`, `T15_ludb_tests_TADE_vs_A0.csv` | 03, Step 23 |
| Fig. 4 (noise conditions) | `results/figures/fig3_conditions.pdf` | 03/04, Step 25 (printed there as "Fig. 3"), or `scripts/` |
 
Fig. 4 can be rebuilt in two ways:
 
```bash
python scripts/make_fig4_conditions.py   # uses the experimental values logged by the notebooks (embedded in the script)
python scripts/make_fig4_from_table.py   # reads T9_T11_T14_test_grid_diagnostic.csv; edit OUT at the top if needed
```
 
## Protocol safeguards
 
- PTB-XL's patient-wise folds are the only split; no patient appears in two splits (checked in notebook 02, Step 3).
- Noisy inputs are fixed arrays, so every method sees exactly the same samples and every comparison is paired.
- All selection uses validation data only: classifier checkpoints and thresholds, the teacher, λ and the denoiser
  checkpoints (highest median validation SNR improvement, identical for every denoiser).
- Decision thresholds are tuned once on clean validation ECGs and never re-tuned per condition.
- Statistics: clustered DeLong (Obuchowski) for AUC, clustered McNemar (Durkalski) for flips and false normalization,
  one-sample *t*-tests across seeds, Holm correction within each family.
 
## Trained models and data-release files
 
Checkpoints (teacher, held-out classifiers, A0, TADE and ablation students) and the data-release CSV files (record
lists and noise manifests) are too large for git and are provided as assets of this repository's Releases.
 
## Citation
 
```bibtex
@article{singha2026tade,
  title   = {{TADE}: Task-Aware Denoising of 12-Lead {ECG}s for Decision Preservation},
  author  = {Singha, Swandip and Dhar, Pranta and Irfan, Afif Hossain},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  note    = {Submitted},
  year    = {2026}
}
```
 
Please also cite the databases used: PTB-XL (Wagner et al., 2020), NSTDB (Moody et al., 1984), the Chapman–Shaoxing
database (Zheng et al., 2020), LUDB (Kalyakulina et al., 2020) and PhysioNet (Goldberger et al., 2000).
 
## License
 
Code: MIT (see `LICENSE`). The databases keep their own PhysioNet licenses.
 
