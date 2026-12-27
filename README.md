![Steam Review Intelligence](docs/cover.svg)

# Steam Review Intelligence: complaint aspect triage
A local pilot extending earlier recommendation classification to six multi-label complaint aspects and grounded triage.
## Scope
- Frozen 40 train / 40 weak-development / 20 test games, exact normalized deduplication. 1700 weak-labelled train rows, 500 weak dev rows.
- 76 GPT-annotated real reviews (40 per-game/rating stratified random, 36 rule-enriched), single AI reference, not a human-validated gold set nor a population estimate.
- Rule, character TF-IDF, frozen Qwen head and BF16 rank-8 LoRA; same heldout sample. Separate Gemma E4B local zero-shot JSON evidence. Class-weighted weak supervision is not independent truth. Fixed .5 primary threshold; weak-dev threshold diagnostic only. Exact quote checks establish provenance, not correct semantic interpretation.
- Source data, all review-level annotations/predictions, original review text, adapter weights, model files, local credentials and logs are deliberately excluded.
## Public aggregate check (no model or GPU required)

Run from the repository root with Python 3 (standard library only):

```sh
python validate_public.py
```

This recalculates counts and precision/recall/F1 for 18 recorded Wave 2 aggregate conditions. It does not rerun the model or establish human-validated accuracy.

## Owner-only full rerun (private assets required)
Python 3.12; PyTorch 2.11.0+cu128 (CPU/GPU matching hardware), scikit-learn 1.5.2, numpy, scipy, threadpoolctl, transformers 4.57.6, safetensors 0.7. Configure STEAM_REVIEW_ROOT to the original frozen corpus (data/expanded.jsonl, data/external.jsonl, holdout/data/new.jsonl). Put the locally retained gold-local.json adjacent to experiment.py. That file contains ordinal annotation labels and stays on the owner's computer. Set QWEN_ASSETS to locally verified Qwen2.5-0.5B-Instruct assets with model/, model-verified.json and project dependencies (deps/). Official pinned revision: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775 . No remote-code loading or paid API.
1. python experiment.py (RTX 5080; ensure idle; outputs local weights and aggregate JSON).
2. If GPU guard prevented LoRA launch after frozen head, independently verify idle and run resume_lora.py (only if no prior LoRA output exists). Do not replay an ambiguous job.
3. `python analyze_review.py --demo` (synthetic inputs, but requires the excluded local adapter and model assets); or pipe a short review to `python analyze_review.py` for local triage. This returns candidate quotes locally, not a production fact-checker.
4. python test_review.py. These tests use only fictional samples. Set QWEN_ASSETS if dependencies are located in project-local deps/.
5. Optional gemma_zero_shot.py requires the existing verified T41 managed local GGUF runner; configure LLAMA_T41_ROOT. It is not a standalone llama.cpp installer. Never export raw reviews/responses. Aggregate-only validation: python validate.py after all local experiment outputs are present.
The provided aggregate JSON/CSV can be inspected without access to actual reviews. Exact replication requires the user's existing private frozen corpus, gold labels and model assets. This public snapshot contains source and aggregate results only; the private corpus and trained adapter are not distributed.

## Wave 2: independent new review sample
See [wave2](wave2/README.md). Same 20 held-out games, new distinct 78 rows; previous 76 moved to calibration. A rule log-odds weight of zero was selected; raising LoRA threshold from 0.5 to 0.9 reduced false positives 32 to 2 but lowered recall 0.531 to 0.224 (F1 .486 to .355). The public archive contains aggregate-only measurements. No human gold; no original Steam review data, individual labels, URLs, author IDs, app IDs or model weights. No association with Valve or Steam. Run `python validate_public.py` without private corpus or model.


## Publication scope
Personal educational home-lab project, AI-assisted implementation and verification. Results are limited to the stated experiments, not production guarantees. Original implementation and approved synthetic fixtures/aggregate measurements are published; private data and third-party model weights, binaries and media are not. Dependencies and upstream sources retain their own licenses. No open-source license is granted for the original code by this portfolio publication.

**Verification:** [local checks and limits](VERIFICATION.md).
