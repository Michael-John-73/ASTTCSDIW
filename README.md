# Attack-Specific Trade-offs and Training Configuration Selection in Diffusion Image Watermarking

[Reproduce the results](REPRODUCE.md) · [Data dictionary](analysis/RECORDS.md) · [Additional settings](strength/results.json) · [Software versions](environment.json) · [Checksums](SHA256SUMS)

A service that knows how an image will be processed can choose a watermarking decoder before release. Does that choice recover enough intact identifiers to justify storing more decoders? We paired each source with every configuration and processing route in the primary study. The design distinguishes three questions.

1. **Training schedules.** Does the schedule that helps after compression also help after resizing?
2. **Choice before release.** How much does a rule chosen on development images gain over the strongest fixed decoder chosen on the same panel?
3. **Loss components.** How much do spatial weighting and a fixed gradient target contribute within schedule 0?

![Figure 1. Decoder selection, four primary processing paths and accounting for complete identifiers gained or lost.](figures/fig1.png)

**Figure 1.** The development panel fixed G1 as the default and G1, G0 and H1 for JPEG, resizing and resizing followed by JPEG. The diagram shows the primary study. The additional strength check used only the original H0 and H1 images.

## 1. Experimental design

The primary study used Stable Diffusion 2.1-base and a frozen 48-bit Stable Signature reader. We trained five decoder configurations for each of three fixed signatures. For a source we reused one sampled latent across configurations. We used the source as the unit for paired inference and kept its transformed copies together.

**Table 1. Held-out configurations**

| Code | Spatial cost | Gradient target | Training schedule |
|---|---|---|---|
| U0 | Uniform | None | Single-view (0) |
| H0 | HILL | None | Single-view (0) |
| G0 | HILL | Fixed | Single-view (0) |
| H1 | HILL | None | Paired-view (1) |
| G1 | HILL | Fixed | Paired-view (1) |

The schedules differ in view count, JPEG approximation, inclusion of a compound operation and loss weighting. The comparison estimates their joint effect. A sixth candidate, U1, was evaluated only on the development panel.

- **Development.** We used 100 sources with one key. The winning fixed decoder led by one recovery in 300 opportunities.
- **Evaluation.** Each of the 4,842 sources belonged to one of three fixed key strata of 1,614 sources. The primary evaluation used 24,210 marked images and four conditions. JPEG used quality 50. Resizing went from 512 to 256 pixels per side and back. The compound route resized first.
- **Endpoint.** The reader must agree on at least 36 of 48 bits, return the assigned key as the unique best match and recover every one of the 32 prefix bits. A detection alone does not count as an intact identifier.
- **Constraints.** Unaltered exact recovery must reach 90%, PSNR at least 30 dB and LPIPS at most 0.10. Paired differences may not exceed 2 percentage points, 1 dB and 0.01, respectively. Each one-sided upper bound for false detections must be at most 1%.

## 2. Results from the primary study

**Table 4. Paired contrasts across the three fixed keys.** We use nominal 99.5% intervals from paired contrasts stratified by key. All entries are in percentage points.

| Comparison | Estimate | Lower | Upper |
| --- | ---: | ---: | ---: |
| J · H1 vs H0, JPEG | +27.220 | +25.323 | +29.118 |
| R · H1 vs H0, resize | −6.671 | −7.846 | −5.495 |
| V · policy vs G1 | +2.210 | +1.710 | +2.710 |
| W · H0 vs U0 | +2.079 | +1.518 | +2.641 |
| T · G0 vs H0 | −0.048 | −0.440 | +0.343 |

![Figure 2. Recovery and discordant counts for H0 and H1 on the four primary paths.](figures/fig2.png)

**Figure 2.** H1 gained 1,378 JPEG recoveries and lost 60 relative to H0. After resizing, it gained 55 and lost 378. Both primary directional intervals cleared the five-point margin. The result describes the average over these keys. The resize loss for key 2 alone was only 4.09 points.

The release rule produced **7,029** complete recoveries versus **6,708** for G1 across 14,526 source–route pairs, despite 17 fewer detections. The 321 additional recoveries came from pairs detected by both policies. The mean improvement of 2.210 points was smaller than the five-point practical margin. Spatial weighting improved average recovery at a quality cost. The mean contribution of gradient guidance was uncertain.

**Table 5. Exploratory comparisons with known routes.** For JPEG, resizing and resizing followed by JPEG, the selected rule assigns G1/G0/H1 and the simpler rule assigns G1/H0/G1. The first row includes only pairs detected by both policies. The second includes every source–route pair. The remaining rows compare the two schedule 0 configurations on the same sources.

| Comparison | First | Reference | Pairs | First exact | Ref. exact | Net | Diff. (pp) | 95% lower | 95% upper |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint detections | Selected | Fixed G1 | 14259 | 7029 | 6708 | +321 | +2.251 | +1.896 | +2.607 |
| All routes | Selected | Simpler | 14526 | 7029 | 7022 | +7 | +0.048 | −0.195 | +0.292 |
| JPEG | G0 | H0 | 4842 | 989 | 990 | −1 | −0.021 | −0.547 | +0.506 |
| Resize | G0 | H0 | 4842 | 3275 | 3283 | −8 | −0.165 | −0.452 | +0.121 |
| Resize then JPEG | G0 | H0 | 4842 | 559 | 557 | +2 | +0.041 | −0.532 | +0.614 |

Intervals are unadjusted paired 95% intervals. The joint-detection denominator differs from the primary comparison in Table 4. [Download Table 5](tables/table5_secondary.csv).

## 3. What changes at a different strength?

S0 denotes the original training order. We reused the marked H0 and H1 images from that order. Each new transformation started from the unprocessed marked PNG. JPEG used quality 70 and 4:2:0 subsampling. Bicubic resizing reduced the side to 384 pixels and restored it to 512. No decoder was retrained or reselected.

**Supplementary Table S4. Additional paired results.** H0 and H1 entries are exact recovery percentages. Differences and 99.5% intervals are in percentage points. The JPEG interval must lie above +5 and the resize interval below −5 for both margins to hold.

| Setting | H0 (%) | H1 (%) | H1 minus H0 | Lower | Upper |
| --- | ---: | ---: | ---: | ---: | ---: |
| JPEG Q70 | 33.81 | 66.36 | +32.549 | +30.644 | +34.453 |
| Resize 0.75x | 90.75 | 86.56 | −4.192 | −5.065 | −3.320 |

H1 gained 1,624 identifiers and lost 48 on JPEG Q70. At three-quarter resizing, it gained 16 and lost 219. The ranking reversed for each of the three keys. The resize interval excluded zero but included −5 points, so **only JPEG cleared the practical margin**. The largest additional false detection upper bound was 0.446%. There were no false acceptances or incorrect unique attributions. The original decisions remain unchanged.

The additional checks use 19,368 positive evaluations and 13,250 negative evaluations. Repeated observations share sources with the primary study. These checks do not extend the original family-wise coverage or estimate a new routing policy.

## 4. What a second decoder buys

At fixed decoder use, matching decoders to routes gained 6.63 points over the six-assignment average. Changing the mix of decoder use cost 4.42 points relative to G1. Matching alone therefore overstates the net value of switching.

**Table 9, panel B. Same storage budget, two decoders per key.** We compare G1/G0/G1 with G1/G1/H1. The first reserves the additional decoder for resizing alone. The second reserves it for resizing followed by compression. The differences below subtract the second policy from the first. For true routes JPEG, resize and combined, forward errors predict resize, combined and JPEG. Reverse errors predict combined, JPEG and resize.

| Forecast | Expected net recoveries | Difference (pp) | 95% lower | 95% upper |
| --- | ---: | ---: | ---: | ---: |
| Exact | +291 | +2.003 | +1.651 | +2.356 |
| Forward, 80% | −38.8 | −0.267 | −0.559 | +0.024 |
| Reverse, 80% | +77.6 | +0.534 | +0.256 | +0.813 |

With known routes, allocating the second decoder to resizing alone recovered 291 more identifiers. At 80% forecast accuracy, the estimated difference changed sign with the direction of the errors. The forward interval included zero.

<img src="figures/fig3.png" alt="Figure 3. Modeled gain over the fixed decoder as a function of forecast accuracy." width="60%">

**Figure 3.** With equally frequent routes and symmetric forecast errors, the selected policy breaks even with fixed G1 at 77.79% forecast accuracy. With perfect forecasts, it gains 2.21 percentage points in exact recovery. These are modeled estimates. We did not evaluate a route classifier.

![Figure 4. Source–route recoveries gained and lost under fixed and reselected assignments across the three orders.](figures/fig4.png)

**Figure 4.** Two refits changed the order of the same training examples while preserving the sources and keys. A positive gain persisted even though the selected mappings varied. The three orders are dependent.

The [CSV tables](tables/) include the [primary effects](tables/table4_primary.csv), [secondary comparisons](tables/table5_secondary.csv), [equal-storage comparison](tables/table9B_equal_storage.csv) and [strength check](tables/tableS4_strength.csv). All four manuscript figures are in [figures/](figures/).

## 5. Reproduce the calculations

The repository and the accompanying ZIP use the same paths. Start at the directory containing this README. The [release guide](REPRODUCE.md) maps the article tables to the data and scripts. Run these commands with Python 3.12.10.

```sh
python -m pip install -r requirements.txt
python -B scripts/verify_release.py --output outputs
```

The verification script checks file hashes, compares the computed statistics with the archived values and redraws Figures 2–4. Use a new output directory for each run. The original workflow diagram is included as an image.

The [reproduction guide](REPRODUCE.md) explains the records and the optional [training and evaluation code](method/). The score summaries support independent analysis without distributing the private codebook, underlying images, prompts, per-bit logits or trained weights. Model-level experiments require separate inputs. The comparisons do not establish a ranking across watermarking systems.
