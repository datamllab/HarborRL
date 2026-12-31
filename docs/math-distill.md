# Train and evaluate a math policy

[简体中文](zh/math-distill.md) · [Guide index](README.md)

The `transformers-math-onpolicy-v1` trainer generates fresh student responses and scores them in the trainer process. It uses eager float32 on CPU or replicated data-parallel GPUs. Tensor and pipeline parallelism are outside its scope.

## First update with local pretrained weights

Run from the root of a Linux Git checkout with Python 3.10+ and the `distill` dependencies already available (PyTorch `>=2.5,<3`, Transformers `>=4.49,<5`). `python -m harborrl.distill.cli` invokes the same commands as `harborrl distill` without requiring a console script on `PATH`.

The [one-step OPD recipe](../examples/distill/first-update.yaml) requires two trusted, complete local Hugging Face causal LM directories with different pretrained weights. A candidate pair is DistilGPT2 (student) and GPT-2 small (teacher), **only if** both snapshots pass these checks. No Hub login, download, remote code or simulated teacher is needed.

- Both models must support eager FP32 and at least 128 positions. Their fast tokenizer serialization, special-token map, chat template and vocabulary must match exactly. Each model's vocabulary size must equal its tokenizer length, without padding. EOS is required and serves as PAD if PAD is absent. Prompts use literal text with special tokens, without applying a chat template.
- Supply the imported canonical `tasks.jsonl` (up to 16 MiB) with `train` rows. The tokenized prompt plus 8 response tokens must fit in 128 positions. The OPD recipe samples one trajectory from the first train row. It never uses imported answers as rollouts.
- For both recipes, `tasks.eval_split` must match the held-out rows. It defaults to `test`. For a `validation` split, set `tasks.eval_split` to `validation` in the chosen YAML before training, keeping `tasks.path` in place. This field is part of the checkpoint signature and must stay the same for evaluation and resume.
- The default is CPU. For one GPU change `--device cpu` to `--device cuda` on the train command, keeping `world_size: 1`. Both models, student gradients, AdamW states and activations must fit. The recipe makes no GPU capacity or performance claim.

Replace the input paths below. CLI paths resolve from the current directory and YAML paths from the YAML directory. Choose a fresh run folder. Append `--dry-run` to train for a data and launch preview only. It does not open the weights or create run files.

```bash
RUN=runs/math-first-update
python -m harborrl.distill.cli train examples/distill/first-update.yaml \
  --tasks /data/imported/tasks.jsonl --student-checkpoint /models/distilgpt2 \
  --teacher-checkpoint /models/gpt2 --device cpu --out-dir "$RUN"
python examples/distill/check_update.py "$RUN"
```

### With only one local checkpoint

Use the [REINFORCE recipe](../examples/distill/reinforce.yaml). `--student-checkpoint` switches the student to `hf_local`. No teacher, simulated scorer or `--allow-synthetic` is needed. Use `--device cuda` for one GPU. This command runs one step with the recipe's batch of 64 trajectories and at most one response token each. If every answer is unparseable, the rewards are zero and there may be no effective update.

```bash
RUN=runs/math-single
python -m harborrl.distill.cli train examples/distill/reinforce.yaml \
  --student-checkpoint /models/distilgpt2 --tasks /data/imported/tasks.jsonl \
  --out-dir "$RUN" --device cpu --steps 1
python examples/distill/check_update.py "$RUN"
```

### Recompute the verdict

The [standard-library checker](../examples/distill/check_update.py) reads the runtime, summary and rank-0 metrics for exactly one new step, including after resume. Exit codes are 0 for an effective update, 1 for no effective update and 2 for invalid or missing evidence. It checks checkpoint presence. Evaluation below reloads the trusted checkpoint and verifies its state digest.

In `metrics/000001-rank0.json` require a finite `gradient_norm > 0` before clipping, `optimizer_step_succeeded: true` (plain AdamW returned normally), and distinct `trainable_digest_before` and `trainable_digest_after`. The trainable SHA-256 digest excludes buffers, frozen parameters and duplicate tied weights. The trainer computes it alongside the full model version on load and after each update, reusing it as the starting value for the next step. A nonfinite norm aborts before AdamW. Zero gradient, even with momentum, or unchanged parameters yield `effective_update: false`. Identical teacher and behavior scores provide no OPD signal.

`summary.json` reports `optimizer_steps`, `nonzero_gradient_steps` and `effective_update_steps` for this invocation. `first_effective_step` is the absolute step or `null`. A completed run alone proves neither an effective update nor improved math accuracy. The JSON check cannot establish the origin of local weights.

### Evaluate and resume

Reuse the saved configuration and unchanged tasks and weights. Evaluation can also take `--device cpu`. Resume into a new directory with `--steps` set to the desired total. Keep the objective and global batch settings unchanged.

```bash
python -m harborrl.distill.cli evaluate "$RUN/config.json" \
  --checkpoint "$RUN/checkpoint-000001.pt" --output "$RUN/evaluation.json"
python -m harborrl.distill.cli train "$RUN/config.json" \
  --resume "$RUN/checkpoint-000001.pt" --steps 2 --out-dir "${RUN}-resume"
python examples/distill/check_update.py "${RUN}-resume"
```

## Synthetic CPU smoke test

The [fixture](../examples/distill/opd.yaml) uses randomly initialized `tiny_qwen`, a byte tokenizer and a fake teacher. It requires `--allow-synthetic` for training, evaluation and resume. Its results cover pipeline behavior only.

```bash
python -m harborrl.distill.cli train examples/distill/opd.yaml --allow-synthetic --steps 1
python examples/distill/check_update.py runs/math-opd-smoke
```

## Data and scoring

`exact_rational_v1` compares bounded numeric answers without executing generated text. Correct, incorrect, unparseable and unsupported answers receive +1, −1, 0 and 0 respectively. `reinforce` uses the outcome, `prm` assigns step reward-to-go, `opd` compares frozen teacher and behavior log probabilities on sampled tokens, and `prm_opd` combines both terms. Imported curated text lacks behavior scores and cannot enter an on-policy batch.

Before backward the trainer checks masks, identities and frozen behavior scores. For data parallelism the global batch must divide evenly across ranks. SSH targets need identical absolute paths to code, data and models.
