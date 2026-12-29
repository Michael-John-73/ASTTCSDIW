# Analysis records

These paths are relative to the analysis directory. Run the top-level verification script before rebuilding any plots. Table numbering follows the revised article. The five secondary contrasts are in Table 5, the key strata in Table 6, the routing scenarios in Tables 7–8, and the storage comparison in Table 9. The added strength analysis is documented separately in REPRODUCE.md at the project root.


- design.json contains selected fields from the analysis specification frozen before evaluation, plus software identifiers, training settings and hashes of the original inputs. Only key indices are used.
- development.json records the per-route rankings and the selected rule on 100 development sources. dev_contrasts.csv contains four-way paired counts for the five planned comparisons and a development-only H1/U1 comparison. The latter is excluded from held-out inference.
- counts.csv contains positive, negative and paired outcomes. Each paired row has arm_a first. Both recover in n11, only A in n10, only B in n01 and neither in n00. Each source occurs in one key stratum and its pooled row. Do not add pooled and stratum rows.
- quality.csv contains configuration means and signed differences before transformation. The eligibility unit is the aggregate across the three fixed keys. The 95% clean threshold is a sensitivity check.
- fpr.csv contains all eight detection counts and one-sided Clopper–Pearson upper bounds. The rates in this table are proportions. Multiplying them by 100 gives percent.
- effects.csv supplies the five primary contrasts, per-key moments, projected limits for J minus R and descriptive contrasts. The five adjusted intervals use 1,613 degrees of freedom. The per-key variance is the sample variance of source contrasts. No inference across unseen keys is intended.
- policies.csv contains the full decision matrix and the symmetric routing-error scenarios. Route order is JPEG, resizing and resizing followed by JPEG. The unaltered condition is excluded from the policy mean.
- costs.csv records fit components, group subtotals, contrasts and insertion segments. Count shared target computation once for a key. Do not add GPU event timings to elapsed time or sum the group and fit rows. Decoder tensor bytes exclude optimizer and other checkpoint data.
- verification.json summarizes the earlier independent reconstruction of the primary tables from sealed records. The released aggregate tables support the consistency checks in reproduce.py. Repeating the reconstruction of individual events requires the source-level records.
- derived.json contains counts and resource sums for the fixed and selected rules. The two-configuration rule G1/G0/G1 and the empirical per-column maximum G1/H0/H1 are post hoc. The exploratory interval for the third configuration divides the within-key paired difference on the combined route by three and uses the unadjusted 95% critical value. It cannot establish noninferiority.

## Interpretation and scope

The primary comparisons use 4,842 paired sources, with 1,614 per key. Clean, JPEG, resize and combined identify four repeated conditions. The 14,526 altered observations per rule do not constitute 14,526 independent sources. The selection and inference stages use separate samples. The reader tests a bank of three fixed 48-bit signatures. Exact recovery additionally requires a unique correct winner and all 32 identifier bits. Detection and acceptance on negatives are distinct.

The top-level tables provide aggregate records. The repeat directory adds anonymously paired recovery indicators, quality measurements and key strata. The release omits original images, source IDs, reader logits, signature bit strings, model weights and training checkpoints. The linked implementations and source datasets retain their original licensing terms. The archived analysis does not train a model, produce marked images or use a network connection.

## Reproducing the secondary analyses

From this directory run the following command with Python 3.10 or later and assertions enabled.

    python routing_audit.py

The script uses the standard library. It reads the included aggregate files and prints the contents of routing_audit.json. It never changes a decision in effects.csv. The rule and the default come from development.json. All reassignment analyses and reduced policies were developed after scoring.

- The order is JPEG, resizing, then resizing followed by JPEG. A slash-separated label gives the chosen decoder in this order. The six bijections each use every decoder once per source. Their mean is the expectation of assigning those decoders independently of the route with equal probabilities. It is also the original symmetric scenario at q = 1/3. This reference only isolates matching. The registered baseline remains G1.
- The accuracy scenarios use equal route frequencies and errors independent of outcomes within a route. The two cyclic assignments preserve decoder use. The extrema with free shares enumerate the eight combinations of the two wrong predictions for each route. These numbers describe expected performance, not an observed classifier.
- The outcome-dependent example uses guaranteed discordant counts for the forward cycle. In the resize column the G0-only count against G1 minus the H1-only count against G1 bounds from below the number of G0 successes that would fail under H1. The same switch counts per key in all three columns preserve the number of each decoder's uses. Quality after image-dependent selection cannot be inferred from those counts.
- For the G0 and H1 switch intervals, the key-specific contrasts take values +1, 0 or -1. Use the per-key paired counts, average across the three keys and divide by three for the one affected route. Both intervals use the unadjusted 0.975 quantile of Student's t with 1,613 degrees of freedom. The separate descriptive matching interval uses independent bounded source contrasts. These post hoc intervals carry no simultaneous or selection-adjusted coverage claim.
- The guided resize contrast is the sum of the unguided schedule change and two signed guidance differences. Only signed counts are added. The four terms in guidance.bridge_counts include the combined-route increment last. The switches refer to separate route observations, not unique people or prompts.
- branch_costs accounts for shared gradient targets once within each key. The costs sum recorded training components. The alternate policies were evaluated by recombining existing outcomes, without timing a new deployment.

## Table 5. Secondary recovery comparisons

Run `python secondary_checks.py` from the analysis directory and compare stdout with secondary_checks.json. This calculation uses only aggregate data and does not write figures. The reported changes are the first policy or configuration minus the reference. Each pp_95 array lists the estimate and the lower and upper limits in percentage points. The five contrasts are exploratory, with no correction for multiplicity or policy selection. They do not change the primary decisions.

1. joint_detection.json gives a 3 by 3 table per fixed key and route. Rows refer to G1, columns to the selected G1/G0/H1 policy, in the state order supplied in the file. The lower-right 2 by 2 block is the common detection set. A detected but incomplete outcome can include a tie. The x_y_frequency entries count sources by (x, y, frequency). Here y counts jointly detected routes and x sums the selected minus fixed recovery indicators on those routes for that source. Sources with y equal to zero remain in the variance calculation. Divide the pooled sum of x by the pooled sum of y to get the difference d. For the linearized standard error, use source scores (x - d*y)/mean(y), with mean(y) across all sources. The histogram preserves dependence across routes. Marginal detection rates alone would be insufficient.
2. For the known-route comparison of G1/G0/H1 with G1/H0/G1, compute the source contrast (G0r - H0r + H1d)/3 from paired_moments.json, including cross-products. Each of those three columns already subtracts G1 on its route. The two policies use different amounts of storage. The default G1 retains guidance in both.
3. For G0 minus H0 on each route, read the three key-specific paired tables from counts.csv. For each key the sum of the signed source differences is n10 - n01 and their sum of squares is n10 + n01. Only the point estimates average to T. The interval for T uses the original within-source covariance and adjusted coverage.

For all five estimates, sum the three within-key sample variances of the source scores, divide by 9 times 1,614, and take the square root. Use the 0.975 quantile of Student's t distribution with 1,613 degrees of freedom. The unit of uncertainty is a source, including when a denominator counts source-route pairs.

## Paired intervals and the data behind Table S1

Run the additional calculation from the extracted folder.

    python paired_intervals.py

It prints JSON corresponding to paired_intervals.json. Compare numbers to a tolerance of 1e-9 percentage points across platforms. The analysis uses the signed binary exact-recovery result for a source, with all its configurations and routes kept together. The archived source-level event ledgers were used to construct the anonymous summaries in paired_moments.json. The moments file contains no individual rows, prompts, image identifiers or signature bits. For the paired binary results see repeat/data.npz.

### Design and moments

The six historical rows in development_candidates.csv give counts on the 100 development sources for each condition. The mean over the three altered routes determines the default. Their individual maxima determine the routed policy. The held-out estimators condition on these choices.

For every key stratum the JSON provides n, the column sums S of the source-level matrix X, and the integer matrix G = X^T X. These sufficient statistics retain the covariance needed for linear contrasts. The component order in the file determines all matrix indices. Each Y is one binary success. The letters j, r, d refer to JPEG, resize and resize followed by JPEG.

- G0j through G0d and H1j through H1d give the listed decoder's Y minus G1 on each route. H0r uses H0 minus G1 on resize.
- J and R use H1 minus H0 for JPEG and resize. W3 and T3 sum H0 minus U0 and G0 minus H0 across the three routes, respectively.
- det3 sums the policy minus fixed G1 detection indicator over all three routes. Detection does not require successful prefix recovery.
- For an integer coefficient vector a and divisor b, a source contributes X_i a/b. The stratum mean is a^T S/(nb). The variance estimate for that mean is [n a^T G a - (a^T S)^2]/[n^2(n-1)b^2]. The three stratum means have equal weight and the sum of their estimated variances is divided by nine. A single-key result uses its own stratum only. Every reported t critical value uses 1,613 degrees of freedom. No pooling of individual routes as independent units occurs.

### Direction of routing mistakes

At q = 0.80, a correct assignment contributes 4/5 of the expected outcome. The forward error choices are G0/H1/G1 and reverse choices are H1/G1/G0 in j, r, d order. The two estimates each subtract G1/G1/G1. The reverse-minus-forward contrast weights H1j, G0d, G0j and H1r by +1, +1, -1 and -1 with divisor 15. Its calculation cancels the common default and the common correct assignment, preserving covariance. No routing decisions are sampled. For the same two cycles at any fixed q, the mean and standard error of this contrast scale by (1-q)/0.20. That scaling does not apply to either gain over the default separately.

The primary intervals for J, R, V, W and T preserve the original error allocation. Table S1 uses unadjusted, exploratory two-sided 95% intervals for the three contrasts and the key strata. The separate sensitivity calculation uses tail area 0.025/3 for the three pooled comparisons only. It does not account for selection of scenarios after scoring. The other secondary intervals in the JSON are descriptive. The free-use extrema condition on the two assignments observed to be extreme. Their intervals do not estimate uncertainty over the choice of the extrema. No interval estimates classifier accuracy, variation across retraining or effects in new keys.

The first and second scripts are also usable with the new files present. Running paired_intervals.py alone requires SciPy and no figure generation.

### Table 9. Choosing one additional decoder

Run the same paired_intervals.py command above. It reports the equal-storage scenarios in table9 and their paired results in results under resize_minus_combined_exact, resize_minus_combined_forward and resize_minus_combined_reverse. Entries are exploratory, with two-sided, unadjusted 95% t intervals. Each policy uses the G1 default and one extra decoder per key. The resize policy uses G0 only for a resize forecast. The combined policy uses H1 only for a combined forecast. Both use the same forecast on each request.

- With exact labels the source contrast is (G0r - H1d)/3. Under 80% accuracy per route it is (4 G0r - 4 H1d + G0j - H1r)/15 for the forward errors and (4 G0r - 4 H1d + G0d - H1j)/15 for the reverse errors. These expressions use the signed columns defined above. The variance uses cross-products between all contributing columns before taking the square root.
- Each reduced policy uses its extra decoder on one third of requests under these balanced models. Equal storage does not fix mean input quality. The quality differences are the signed differences of two policy means before transformation. Costs include setup, shared guidance once per key, updates and saving. They omit serving costs.
- For equal actual and anticipated route frequencies, common accuracy q = 0.80 and forecasts independent of potential outcomes within each actual route, let lambda be the forward share of errors. The intercept of each expected count is the reverse case and the slope is forward minus reverse. The four lines describe the resize switch, the combined switch, their difference, and their sum. Their zeros are sample estimates. A null entry means no crossing within [0,1]. The fit for the combined switch stays positive on this range, with both endpoint intervals including zero.
- Forecast accuracy and traffic were specified, not estimated. A different route mix requires the actual route weights and conditional error probabilities. For outcome-dependent mistakes, estimate recovery within actual and forecast route cells. None of the thresholds estimates a service-level requirement, an economic return or a confidence limit.

## Calibration, key strata, processing sequences and measured decoder time

Run `python sensitivity.py` with assertions enabled and compare standard output with sensitivity.json. This calculation requires NumPy and SciPy. It reads existing aggregates, including sensitivity_inputs.json. It does not access images, launch inference or create figures. All contrasts in this section were computed after scoring. The registered threshold, joint decision rule, fitted models and assigned keys are unchanged.

### Section 6.1. What would a different calibration sample do?

The calibration and negative arrays in sensitivity_inputs.json have 49 entries. Element s gives the number of unmarked images whose maximum agreement across three signatures was s out of 48. Calibration used only clean images. The eight negative arrays are from held-out data. Each domain contains repeated transformations of the same subjects. Do not pool cells for a binomial bound. Detection and exact acceptance are distinct outcomes.

Independently draw 1,000 scores with replacement from each domain's own calibration histogram. The domain cutoff is the 999th ascending score plus one. It is at most a if at most one resampled score is at least a. With p the observed share at or above a, that probability is (1-p)^1000 + 1000 p (1-p)^999. Multiply the two probabilities for the maximum across domains. This evaluates the empirical resampling distribution without Monte Carlo error. The upper tail beyond the observed support cannot be recovered. The percentages do not estimate the probability of success in a new population.

For each fixed diagnostic cutoff 35, 36 and 37, sum the appropriate held-out upper tail. Apply the same one-sided Clopper–Pearson calculation as for Table 3 with a tail area of 0.025/8. Only 36 was registered. The adjacent cutoffs are descriptive, with no joint coverage claim across cutoffs. No positive recovery rates are re-estimated at 35 or 37. The hypothetical eighth false detection retains the original denominator of 1,783.

### Section 6.5. How much does each assigned stratum influence the effects?

Each row in the omitted dictionary excludes that key's 1,614 assigned sources and keeps the other 3,228. All three signatures remain in the reader. The development choices, threshold and model weights stay fixed. Use the J and R columns of paired_moments.json directly, (G0r + H1d)/3 for V, and W3/3 and T3/3 for W and T. Average the retained means equally. For each difference use the sum of the two source variances divided by 4 times 1,614 as its variance estimate. Arrays contain an estimate followed by unadjusted two-sided 95% t limits in percentage points with 1,613 degrees of freedom. The overlapping subsets are not independent replications. Only the primary fits enter this omission analysis. For within-key changes of training order, see the follow-up in Section 8.

### Section 7.2. How much does a second operation change the decoder contrast?

Compute the signed change in G0 minus G1 when adding JPEG after resizing as G0d minus G0r. For resizing before JPEG use G0d minus G0j. The combined route always resizes first. Cross-products in paired_moments.json retain covariance on the same source. As above, pp_95 gives the estimate and exploratory limits. Use all three key strata and the denominator 9 times 1,614 for the sum of the three variances. Net counts for these two contrasts are differences of differences. They do not count distinct people or images. The contrasts concern adding an operation at one setting. They cannot identify results at other JPEG qualities, resize ratios or operation orderings.

### Section 7.7 and Table 10. How long did one decoder call take?

For each period use all insert rows in costs.csv. Compute 1,000 times the sum of sum_insert_s divided by the sum of images. Compute the mean switch component by weighting each mean_switch_ms by images. Switching is included in elapsed time. The mean included loading time is averaged over all calls, even calls with no loading. A null for resident loading means setup was outside the timed window.

timer_ms in sensitivity_inputs.json reports totals and the two adjacent order statistics needed for each quantile. In each ranks entry the three values are the one-based lower rank, lower value and upper value in ms. For quantile q interpolate at one-based rank 1+(m-1)q for m calls. The archive permits reconstruction from these statistics. It does not release individual request logs. Percentiles describe calls observed in the rendering loop, with all five configurations run for each source. They are not independent observations for inference about a production workload. The two periods differ in both samples and timing boundaries. Their difference cannot estimate a speedup, the incremental cost of a policy, or end-to-end latency.

## Same-key follow-up (Section 8, Tables 11, S2 and 12 and Figure 4)

The primary study and its original development choices are retained in the top-level tables. The repeat directory contains a follow-up designed after the primary results were available. It uses the same development images, evaluation sources and three keys. It adds two training orders. None of its decisions revises the original policy, the primary hypotheses or the original error allocation.

From this directory, with the same dependencies and assertions enabled, run

    python repeatability.py
    python engineering.py
    python plot_repeat.py

The first script checks the ten CSV files in repeat, including the six-candidate rankings, aggregate eligibility checks, paired outcomes and the within-order intervals. The second prints the numbers in repeat/engineering.json for the additional exploratory analyses. Compare floating-point values to 1e-9. The third rebuilds figures/repeat.pdf. These scripts use only local files and do not refit the decoders. A program can open repeat/data.npz with numpy.load and allow_pickle=False.

### What a row represents

- Y has dimensions (3, 4842, 5, 4). The axes are training order S0, S1 or S2, anonymous evaluation source, decoder U0, H0, G0, H1 or G1, and condition clean, JPEG, resize or resize then JPEG. One means detected, unique correct winner and intact 32-bit prefix. Failed detections and ties stay in the denominator.
- k is a vector of 4,842 key strata, coded 0, 1 and 2, with 1,614 sources each. The same source position and stratum are used across orders, configurations and conditions. Source positions have been randomly permuted. No link to the original source IDs is supplied.
- quality has dimensions (3, 4842, 5, 2). The last two fields are PSNR in dB and LPIPS, measured before route processing against the same unmarked reference.
- B_y and B_quality follow these conventions for key 0 on panel B. Their dimensions are (3, 100, 6, 4) and (3, 100, 6, 2). Candidate order is U0, H0, G0, U1, H1, G1. Panel B was permuted separately, with identical positions across training orders. Only the development arrays contain U1.
- The public data provide individual binary recovery and quality, plus aggregate detection, misattribution and negative counts. Those counts can be checked against their margins. Reconstructing the reader decision itself requires the private logits and registered signatures. All eight false detection cells use a single set of 26,500 evaluations. Do not multiply the negative sample size by three.

### Development choice versus refitting

The earlier panel in development_candidates.csv used separate training runs. The same key 0 inputs were re-evaluated with the five primary decoders and a supplementary U1 decoder for S0. Only U0 had identical decoder tensors in both stages. The U0 bridge agreed on all 100 PNG hashes, 400 bit vectors and 400 recovery decisions. The absolute tolerances for PSNR and LPIPS were 1e-10 and 1e-6, respectively. The default in the earlier panel scored 159/300. The S0 default scored 157/300. They are different evaluations on the same sources.

For each key, S0 used its original order. For S1 and S2 a Python Random generator seeded at 20261009 + key + 3 × order shuffled the indices 0–499 three times from sorted order. It then shuffled the sorted set of the original final 200 indices for that key. Slicing the concatenation into groups of 34 fixed the order for all candidates. All fits began from the original decoder with an empty optimizer. The training RNG used 20261009 + key. Three gradient evaluations without updates preceded each new training block. The final two agreed and the initial weights were unchanged. Use S1 versus S2 for the comparison with common warm-up. The two additional training orders do not provide a population estimate of training variability.

Each new order used the six candidates on key 0 and the five evaluation configurations on each of the two other keys. Including the additional S0 U1 fit gives 1 + 2 × (6 + 10) = 33 fits. Reusing the new key 0 fits for evaluation avoids counting them twice. There were 1,800 new development images and 48,420 new marked evaluation images. The earlier 24,210 marked evaluation images enter once through the original observations. Every marked image has four conditions. The three-order total is 290,520 evaluation observations from 4,842 distinct sources.

Individually eligible candidates have at least 90 clean successes out of 100, mean PSNR at least 30 dB and mean LPIPS at most 0.10. The default maximizes the sum over altered routes. Each route uses its own maximizing candidate. The first tied candidate in the panel order above is used for scoring. The full tied set remains visible in selection.csv. An assigned match is weaker than a unique match. All six candidates passed the individual checks. U1 was never assigned and was not evaluated on the test sources.

### Reading the contrasts

- The order field s is 0, 1 or 2. Within each order the five original contrasts use paired 99.5% intervals. Reselection comparisons and the additional engineering comparisons use exploratory paired 95% intervals. The latter have no selection or multiplicity adjustment. The confidence limits quantify source uncertainty conditional on fitted weights. They do not cover all three orders jointly.
- Original means G1/G0/H1 in JPEG, resize, combined order. Each rule uses the indicated order's fitted decoders. G1 remained the unique default. Consequently reselected_vs_new_constant and reselected_vs_G1 coincide here. The paired net in reselected_vs_original is their policy gain minus V. A confidence interval on this direct contrast retains source covariance. Overlap between two other intervals is irrelevant.
- In effects.csv positive_gain refers to the positive direction of one effect. FH1 requires a positive JPEG effect above 5 pp AND a negative resize effect below −5 pp. Thus EXCLUDED for a positive R is compatible with support for FH1. For W and T equivalence concerns the three-route mean within ±5 pp. This margin is a study choice. The repeat-specific threshold sensitivity applies the 95% floor to evaluation alone without changing development choices.
- The trial gives the same importance to three fixed keys. In all CSV tables, stratum all is a pooled summary. The separate rows are its components. The pooled and component rows must never be summed together.
- Figure 4 uses n01 on the left and n10 on the right for the pooled rows of V and reselected_vs_original in policy_pairs.csv. The unaltered condition is excluded. For each comparison the right count minus the left count equals the corresponding net in effects.csv.
- In engineering.json the interval triplets are estimate, lower and upper in pp. G0_only denotes switching from G1 to G0 on resizing alone. H1_only switches from G1 to H1 on the combined route. Their signed net counts add to the original policy gain. For the two forecast directions the assumed accuracy is 80% in every route, with equal route frequencies and errors independent of outcomes within a route.
- The maxima in Table 12 use held-out outcomes retrospectively to bound the best observed recovery in a restricted class. Each assignment maps each of three known routes to a single shared configuration for all keys and images. With at most one, two and three stored configurations per key, there are 5, 65 and 125 admissible assignments. Direct enumeration agrees with maximizing each route separately for every allowed set of decoders. These maxima do not estimate expected service performance. Their differences compare the best assignments at successive budgets. They neither certify a two-decoder noninferiority claim nor limit the improvement available over a poorly chosen rule.


## Route distinctions and selection ties (Sections 7.6, 8.3, 8.5 and 9.2)

Run `python route_detail.py` from this directory and compare the printed JSON with route_detail.json. The anonymous arrays in repeat/data.npz are the only input. The title and primary comparisons follow the original study specification in design.json. The experiments, primary rule, decision criteria and source assignments remain unchanged.

These are post hoc analyses, including when applied to orders S1 and S2. For intervals, each triplet gives the estimate, lower and upper limits in percentage points. The paired t calculation averages within each source before estimating variability across sources within key. These are unadjusted 95% intervals conditional on the observed fits. Do not add marginal interval endpoints, pool the three orders as independent sources, or use these results to change the primary decisions.

- For each source, A is the rate across the three altered routes under G1/G0/H1. E exchanges the JPEG and combined assignments, H1/G0/G1. U averages all six permutations and Z averages A and E. With balanced routes, Z also represents the expected rate from using G0 for resizing alone and randomizing equally between H1 and G1 otherwise. The fraction of decoder use stays fixed in expectation. Z still requires access to all three configurations.
- Table S3 presents matching (A minus U), resize_first (Z minus U), remaining (A minus Z), and third_decoder (A minus the G1/G0/G1 rate). The direct swap is twice the remaining effect. In panel B, single_distinctions gives the mean of the two permutations keeping the original assignment on a given route minus U. Its last two entries compare fixing the resize assignment with fixing each other assignment on the same sources. Assigning G0 to resizing first is a post hoc choice. This is one ordering of the decomposition. The two-decoder alternative changes usage and is fixed across orders. It is distinct from the data-dependent maximum in Table 12.
- hits lists the six permutation totals per 14,526 pairs. bridge_counts uses resizing alone except for the explicitly marked combined column. In counts, G0 minus G1 equals (H0 minus H1) plus (G0 minus H0) minus (G1 minus H1). It also equals (U0 minus G1) plus (H0 minus U0) plus (G0 minus H0). These are accounting identities. change_of_resize_advantage is the difference of guided and unguided schedule contrasts per 4,842 resize observations. guidance_vs_schedule_increment scales that contrast by one third for the three-route average.
- development_ties covers the Cartesian product of all eligible route winners on the corresponding B re-evaluation in the original tie order. The first assignment is the one used in Table 11. available_gain_range_pp gives the observed minimum and maximum gain over G1, not a confidence interval. No test results are used to break the development ties.


## Workflow and uniform-cost development check

Figure 1 uses the archived reference and G1 image in the article source bundle.
Figures 2, 3 and 4 correspond to paired.pdf, route.pdf and repeat.pdf.
The file ../figures/fig1.png shows Figure 1 as rendered in the manuscript. No unblinded source list or model weights are distributed here.

Run python uniform_check.py with NumPy. Compare standard output with
uniform_check.json. Each vector is ordered clean, JPEG, resize, resize then
JPEG. The original counts come from development_candidates.csv. The S0 to
S2 counts use repeat/candidates.csv and the paired panel observations in
repeat/data.npz. The same 100 development sources and one key recur in
all four summaries. U1 has no held-out observations. The last block uses
the primary held-out S0 indicators for the three altered routes only,
in the order JPEG, resize, resize then JPEG. It verifies the counts in
Figure 1 independently of the uniform-cost development comparison.
