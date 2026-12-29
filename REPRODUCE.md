# Reproduction guide

## 1. What can be reproduced

The portable release reproduces the **statistical analyses** from the paired indicators, score summaries, negative counts, timing ledgers and selection records. No network connection, GPU, model downloads or new training are required after installation. The data include the original results, two training-order repetitions and the follow-up on two individual transformations.

The optional image pipeline in [method/](method/) contains the loss and attack implementations, the decoder fitting loop, latent sampling, rendering and reader evaluation. It can be run with external inputs. Private signatures, source assignments, prompts, original image sets, individual logits and learned weights are excluded. The figures include a rendered example. A run on different inputs is a new study. Only the archived observations identify the published samples.

## 2. Install the analysis environment

Use **Python 3.12.10** for the recorded version combination. Run the following in PowerShell from the extracted project root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B scripts/verify_release.py --output outputs
```

On Linux or macOS, use the following commands.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B scripts/verify_release.py --output outputs
```

Run from the project root. Use a fresh output directory. Without `--output` the verifier creates only temporary files. Use `--checksums-only` to check the shipped files before installing Python dependencies. Assertions must be enabled. A complete run ends with PASS. Text and rendering in regenerated plots can vary with fonts and backends. Numeric comparisons use absolute tolerance 1e-9 and relative tolerance 1e-12.

## 3. What the verifier recomputes

The paths below start at the project root in this repository and in the accompanying `ASTTCSDIW_Zenodo.zip`. The [cited Zenodo release](https://doi.org/10.5281/zenodo.25738909) includes the [scores](strength/scores.npz) and [analysis code](strength/analyze.py) for Supplementary Table S4. It uses earlier table numbers. In that release, the results for the current Table 5 are in [analysis/secondary_checks.json](analysis/secondary_checks.json). This repository also provides a [Table 5 CSV](tables/table5_secondary.csv).

| Article item | Data | Executable |
|---|---|---|
| Fig. 1 and the decision on development data | analysis/development_candidates.csv, analysis/repeat/data.npz, analysis/repeat/selection.csv | analysis/uniform_check.py, analysis/repeatability.py |
| Tables 1–4, Fig. 2 | analysis/design.json, analysis/counts.csv, analysis/effects.csv, analysis/fpr.csv, analysis/quality.csv | analysis/reproduce.py, analysis/repeatability.py |
| Table 5, joint detections, simpler choice and guidance | analysis/joint_detection.json, analysis/paired_moments.json, analysis/counts.csv | analysis/secondary_checks.py |
| Table 6, contrasts by key | analysis/effects.csv, analysis/repeat/data.npz | analysis/repeatability.py, analysis/sensitivity.py |
| Tables 7–8, Fig. 3, routing errors | analysis/policies.csv, analysis/counts.csv, analysis/paired_moments.json | analysis/reproduce.py, analysis/routing_audit.py, analysis/paired_intervals.py |
| Table 9, resource use and equal storage | analysis/costs.csv, analysis/paired_moments.json, analysis/repeat/data.npz | analysis/paired_intervals.py, analysis/engineering.py |
| Table 10, decoder time | analysis/sensitivity_inputs.json | analysis/sensitivity.py |
| Tables 11–12, Fig. 4 | analysis/repeat/data.npz, analysis/repeat/selection.csv, analysis/repeat/effects.csv | analysis/repeatability.py, analysis/plot_repeat.py, analysis/engineering.py |
| Table 13 | Literature comparison | No empirical ranking |
| Table S1, error direction | analysis/paired_moments.json | analysis/paired_intervals.py |
| Table S2, refits | analysis/repeat/data.npz, analysis/repeat/effects.csv | analysis/repeatability.py, analysis/uniform_check.py |
| Table S3, matching components | analysis/repeat/data.npz | analysis/route_detail.py |
| Table S4, milder settings | strength/scores.npz, analysis/repeat/data.npz | strength/analyze.py |

The secondary comparisons moved from Table 9 to Table 5. The former Tables 5–8 are now Tables 6–9. The linked CSV extracts use the current numbering. These edits leave the paired outcomes, estimates, intervals and decisions unchanged. The primary analysis used S0. The two other training orders, S1 and S2, reused the same sources. Table S4 only concerns S0.

Figure 1 is an explanatory diagram. The check reconstructs its counts. Figures 2, 3 and 4 are replotted from numerical records. See [the data dictionary](analysis/RECORDS.md) and [software information](environment.json). The following command prints only the additional analysis.

```sh
python -B strength/analyze.py
```

### Score archive

The first 9,684 rows of `strength/scores.npz` contain interleaved H0 and H1 results for the 4,842 sources in the same anonymous order as `analysis/repeat/data.npz`. The next 4,842 rows hold unmarked generated references, in that order. The last 1,783 hold unmarked natural images in a separate anonymous order. The second axis is JPEG quality 70 followed by a 384-pixel intermediate size. The third axis indexes the three registered signatures.

- `agreements` is an unsigned 8-bit array of shape (16309, 2, 3). Each element is the number of equal bits among all 48 positions.
- `prefix_exact` is a Boolean array of the same shape. It records equality of all 32 prefix bits with each candidate.
- `stratum` has 4,842 key indices, one per positive source. It is not a set of signature bits.

Use 36/48 for a detection. An exact recovery additionally requires the true key to be the unique maximum and its prefix to match. The denominator includes misses, ties and wrong keys. The false detection gate counts all detections on unmarked images. False acceptance additionally requires a unique match and a complete winning prefix.

### Interval interpretation

All comparisons retain pairing within a source. The three strata each contain 1,614 sources. Averages weight keys equally. For sample variances s₀², s₁² and s₂² of the paired source differences, the standard error is √[(s₀² + s₁² + s₂²)/(9 × 1,614)]. We use a two-sided 99.5% interval with 1,613 degrees of freedom for each primary contrast. The supplementary settings reuse this confidence level. The additional intervals do not extend the original family-wise guarantee. Each unmarked group uses its own exact one-sided binomial upper bound with tail area 0.003125. Every new bound must be at most 1%. See [the fixed follow-up plan](strength/plan.json).

## 4. Optional image-level pipeline

This section is unnecessary for the archive checks. The recorded platform used Windows, an NVIDIA GeForce RTX 5080, CUDA 12.8 and the versions in [environment.json](environment.json). A compatible GPU and the external model files below are needed. Install the following packages in the analysis environment.

```sh
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r method/requirements-model.txt
python -B -m method.check_loss
python -B -m method.fit --help
python -B -m method.render --help
python -B -m method.evaluate --help
```

The optional loss check compares scalar and vectorized losses and checks directional derivatives on fixed synthetic tensors. It runs on CPU with no parameter updates. For inference from existing PNGs only, the reader, the matching signatures and a manifest are sufficient. See [Stable Signature](https://github.com/facebookresearch/stable_signature) for the 48-bit extractor. The recorded checkpoint is identified by SHA-256 in `analysis/design.json`. Provide a local Stable Diffusion 2.1-base Diffusers snapshot for fitting or generation. LPIPS needs the VGG weights. Use appropriately licensed assets. The original image and caption source was [COCO 2017](https://cocodataset.org/#download). Split training, development, calibration, positive prompts and natural negatives by source before selection. The public analysis contains no file paths for these data.

### Fit and render with your own inputs

Use a UTF-8 training list of 500 paths relative to the list, one image per line. A signatures JSON file must hold three arrays of 48 binary integers with distinct first 32 bits. Keep it private. A prompts JSONL file has one object per line with `prompt`, a zero-based `key` and an optional integer `seed`. This command fits one configuration for one key.

```sh
python -B -m method.fit --model inputs/sd21 --reader inputs/reader.pt --train-list inputs/train.txt --signatures inputs/signatures.json --key 0 --arm H0 --repeat 0 --output weights/H0_0.pt
```

Fit a fresh decoder per arm and key, changing both flags and the output filename. For the additional comparison use H0 and H1 with keys 0, 1 and 2. For the five-arm primary set use U0, H0, G0, H1 and G1. U1 belongs only to the development panel. Each fit uses 50 updates, batch size 34, 17 micro-batches of two, AdamW and gradient clipping. The repeat index controls the order of the same training examples. Use separate directories for different repeats. The portable driver uses the study loss and batch sequence, without the original machine's job scheduler and checkpoint service.

```sh
python -B -m method.render --model inputs/sd21 --weights weights --prompts inputs/prompts.jsonl --out rendered --arms H0 H1
python -B -m method.evaluate --reader inputs/reader.pt --inputs rendered/inputs.jsonl --signatures inputs/signatures.json --natural inputs/natural.txt --output strength.jsonl
python -B -m method.evaluate --reader inputs/reader.pt --inputs rendered/inputs.jsonl --signatures inputs/signatures.json --natural inputs/natural.txt --original --output original.jsonl
```

The natural list contains one image path per line relative to the list. Each render manifest line holds a key index and relative PNG paths, for example `{"key":0,"reference":"ref.png","H0":"h0.png","H1":"h1.png"}`. Rendered files must be 512 × 512 RGB. Existing manifests can skip rendering. The reader outputs one JSON record per input and operation. The new operations are independent. JPEG uses 4:2:0 subsampling. Resize uses bicubic interpolation twice. `--original` selects the original four conditions. This tool does not append external runs to the fixed analysis.

The study calibrated the original threshold on two separate groups of 1,000 images. For a different reader or key set, conduct a new calibration and keep the evaluation data independent. The reported operating point applies to the archived system.
