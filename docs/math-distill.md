# Train and evaluate a math policy

[简体中文](zh/math-distill.md) · [Guide index](README.md)

The `transformers-math-onpolicy-v1` trainer generates fresh student responses and scores them in the trainer process. Use this reference backend for eager float32 training on CPU or replicated data-parallel GPUs. Tensor and pipeline parallelism are outside its scope.

## Install and run

From a Linux Git checkout with Python 3.10+, install the optional dependencies. Preview the bundled [OPD configuration](../examples/distill/opd.yaml) before training. Its tiny model and fake teacher require explicit fixture opt-in.

```bash
pip install -e '.[distill]'
harborrl distill train examples/distill/opd.yaml --allow-synthetic --dry-run
harborrl distill train examples/distill/opd.yaml --allow-synthetic
```

Paths resolve beside the YAML. Use a fresh output directory. SSH targets need identical absolute paths to code, data and models. For data parallelism the global batch must divide evenly across ranks. Evaluate a trusted checkpoint separately with `harborrl distill evaluate "$CONFIG" --checkpoint "$CHECKPOINT" --output "$RESULT"` (add `--allow-synthetic` for fixtures).

## Data and scoring

`exact_rational_v1` compares bounded numeric answers without executing generated text. Correct, incorrect, unparseable and unsupported answers receive +1, −1, 0 and 0 respectively. `reinforce` uses the outcome, `prm` assigns step reward-to-go, `opd` compares frozen teacher and behavior log probabilities on sampled tokens, and `prm_opd` combines both terms. Imported curated text lacks behavior scores and cannot enter an on-policy batch.

`hf_local` requires local causal models, matching fast tokenizers, vocabulary, special tokens and serialization, with no remote code. Vocabulary padding is unsupported. Before backward the trainer checks masks, identities and frozen behavior scores. To resume, point `--resume` at a trusted checkpoint, choose a new output directory and set `training.steps` to the total desired count. Preserve the objective and global batch settings.
