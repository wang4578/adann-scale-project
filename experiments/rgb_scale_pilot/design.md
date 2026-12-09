# RGB scale pilot design

## Decision

Add an inference-only subclass in adann/models/rgb_scale.py. Override the existing get_img_patches seam. Keep the upstream model and training loop unchanged. Pixel sampling, context sampling and writeback geometry share one theta. Preserve checkpoint parameter and buffer keys.

Usage: construct RGBScaleDeiTS with scale_mode fixed, rgb or random, load the existing checkpoint strictly, call eval(), then forward images with seq_l=2. Outputs additionally contain detached crop_trace tensors.

## Design comparison

Candidate A and B independently converged on the subclass. Both preserve original half-precision theta arithmetic, exclude large out-of-bounds windows and retain the original recovery-grid convention.

Rubric: baseline equivalence, one geometry owner, checkpoint compatibility, observable decisions and testable RGB signal. Both satisfy all five structural criteria. Use B as the base because native-pixel integral statistics avoid scale-dependent interpolation in the RGB score. Retain A's explicit trace output and optional random-size control.

An optional selector in the base class was rejected because it changes the upstream baseline. Copying the forward loop was rejected because it duplicates context and recovery logic. A per-size center clamp was rejected because it changes position as well as size.

Cross-family judging was skipped: configured runners inherit the parent and available model families do not include the skill's alternate-family defaults. Parent read both complete candidate designs and synthesized them.

## Frozen score

Denormalize ImageNet RGB and smooth with a 3 by 3 mean filter. Candidate sides are ordered 112,80,160. Inner side is 60 percent of candidate side. Ring means exclude the inner square.

C is root-mean-square channel difference between inner and ring means.
G is mean absolute neighboring RGB difference averaged over directions and channels.
V is mean channel standard deviation in the inner square.
score = C + 0.5 G - 0.25 V - 0.05 abs(log(side/112)).

Statistics use native input pixels and summed-area tables. Candidate windows outside the image are invalid. 112 is always retained as the legacy fallback and wins exact ties. These coefficients are frozen before accuracy results are inspected.

## Evaluation contract

Preselect seed42 and 300 shared classes. Each class contributes one positive-visible-area small image with maximum box fraction <=0.10 and one large image with fraction >=0.40. Fractions are measured after Resize(311), CenterCrop(288). No target boxes, labels or group membership enter the selector.

Use identical images, weights, preprocessing, batch size and two fixations. Compare fixed, RGB and random sizes. Include glance and both local stages. Later actor trajectories may diverge because the states differ. First-step positions must match.

Log selected sides, feasible candidates, actual windows, paired corrected/regressed predictions, group accuracy and paired bootstrap intervals. One pilot sample is exploratory. No claim of general improvement follows merely from a positive point estimate.

Timing includes the complete forward, selector and the retained auxiliary full-image branch, excludes disk I/O and host-to-device transfer, uses warmup and five alternating repetitions. Report amortized batch time rather than single-image latency. Compare with an actual loader-to-prediction pass and inspect a profiler pass outside reported timings.

## Phases

Ground: complete.
Sketch: complete with two isolated candidate designs.
Agree: automatic, user already authorized implementation and pilot.
Implement: complete.
Scrap: conditional, only if verification disproves the geometry or interface.
Arena frame, fan out, pick and graft: complete. Cross-judge: skipped as above. Verify: complete. Six geometry tests passed; full checkpoint and112-only outputs are bitwise equal;600-image pilot and five timing passes completed; verification.json recomputes counts and checks3600windows. No result-driven parameter changes occurred.

## Acceptance checks

Prove original112 crops and both grids are identical in float32, float16 and bfloat16 actions.
Prove fixed centers and shared theta on coordinate-ramp images.
Exclude infeasible large windows without shifting centers.
Uniform color selects112. Synthetic small and large coherent color regions exercise80 and160.
Strict checkpoint loading and all-stage logits equality for the fixed and112-only paths.
No nonfinite outputs, missing samples or trainable selector parameters.
