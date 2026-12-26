# Human annotation pilot (private local worksheet)
The blank CSV contains 12 review texts sampled across six of the 20 existing model-held-out games. It hides votes, game names/IDs, prior GPT labels, rule tags, and model predictions. This is NOT an invitation to publish the Steam texts. Keep it local.
- Mark zero or more explicit complaint aspects: performance (runtime FPS/stutter/optimization), stability (faults/crash/save/start), network (online connection/matching/access), gameplay (core mechanics/balance/difficulty), money (real payment/value), content_ux (repetition/story/UI/localization/operations).
- Copy the shortest *sufficient* exact quote per aspect. Do not omit negation, resolution or contrast. Topic mention or praise is not a complaint. If overall dissatisfied without actionable cause, mark vague/other; if none, mark none; if ambiguous, mark ambiguous rather than inventing.
- Example (fictional): "재밌는데 매칭이 매번 10분 걸림. 프레임은 안정적." -> network; quote "매칭이 매번 10분 걸림", not performance.
- Independently complete the labels before opening any model output or join key; two humans independently labeling is required for human agreement. Twelve rows only diagnose rubric and quote issues; do not tune thresholds on this batch or call it broad validation.
- No human evaluation has yet taken place.
