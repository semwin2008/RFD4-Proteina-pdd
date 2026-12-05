# Parallel decoding distillation

This guide trains a lower-step student from an existing RFD4-Proteina flow
checkpoint, then exports a normal RFD4 checkpoint for `rfd4-generate`.
The student keeps the teacher transformer and learns parallel velocity heads for
both backbone coordinates (`bb_ca`) and autoencoder latents (`local_latents`).

## 1. Prepare the environment and data

Use the repository's supported Linux/Python 3.12 NVIDIA environment. From the
repository root:

```bash
make setup
source .venv/bin/activate
```

Set `DATA_PATH` in `.env.local` (or export it), then download the model weights
and the tiny tutorial training set:

```bash
./scripts/download_assets.sh "$DATA_PATH" --with-test-dataset --skip-of3
bash skills/rfd4-proteina-setup/scripts/preflight.sh
```

The tutorial set is only for checking that the training path works. For useful
distillation, replace the tutorial experiment with a dataset representative of
the model's intended design tasks. The same `datasets.train` recipes used by
`rfd4-train` are available to `rfd4-distill`.

## 2. Choose the teacher checkpoint

Use a full RFD4 training checkpoint with its saved configuration and EMA weights,
or an `*-ema.ckpt` export. For a regular training checkpoint, `rfd4-distill`
loads the `SimpleEMA` weights and fails if the EMA state is missing. Set the
matching autoencoder path in the config if it cannot be resolved from the teacher
checkpoint.

The default [`configs/distillation.yaml`](../../configs/distillation.yaml)
inherits the RFD4 training architecture and uses the small tutorial dataset. Its
default distillation settings use 60 teacher intervals, 12 student heads, and a
5-step exported model. `N` must be divisible by `L_min` and `NFE`; the fused
block width `N/NFE` must not exceed `L_max`.

## 3. Train and export

```bash
ls -lh "$DATA_PATH/flow_checkpoints"
```

Replace `TEACHER.ckpt` below with the actual filename shown by `ls` (do not type
the placeholder literally). For example, if that directory contains the release
checkpoint named `rfd4-proteina-flow-release-2026-10-19.ckpt`:

```bash
rfd4-distill \
  pretrain_ckpt_path="$DATA_PATH/flow_checkpoints/rfd4-proteina-flow-release-2026-10-19.ckpt" \
  distillation.max_steps=10000 \
  distillation.output_dir=./runs/pd_student
```

The command writes:

- `student.pt`: parallel head and backbone state plus the effective config and
  teacher path;
- `student-fused-ema.ckpt`: a standard, strict-loadable RFD4 checkpoint. The
  output head weights are fused in time blocks for the configured NFE.

The training objective samples a start interval on the fixed schedule, rolls the
student's earlier heads forward with Euler updates, evaluates the frozen teacher
at each reached state, and applies masked velocity MSE to the selected student
head. The backbone starts from teacher weights and is optimized with the student
heads.

For a real run, use a training dataset matching the design task. For example,
choose another existing experiment configuration from `configs/experiment/`
with `experiment=<name>`; the selected experiment provides the `datasets.train`
composition. Keep output directories unique when changing settings.

## 4. Smoke-test the fused model

Run one short monomer design with the exported checkpoint. Set the autoencoder
path to the same AE paired with the teacher if necessary:

```bash
rfd4-generate \
  hf_ckpt_path=null \
  ckpt_path=./runs/pd_student \
  ckpt_name=student-fused-ema.ckpt \
  inputs=data/benchmarks/monomer/monomer-short.cif.zst \
  num_replicates=1 batch_size=1 \
  generation.args.nsteps=5 \
  out_dir=./runs/pd_student_smoke \
  '~metrics' compile_lengths=null
```

Check that the run produces a valid structure under
`runs/pd_student_smoke/inference_samples/`. For a teacher/student comparison,
run the same input and seed with the teacher and student in separate output
directories, then evaluate both with the same metric tags and oracle settings.
Refolding metrics require the corresponding configured oracle environment; basic
generation does not.

## Limitations and schedule semantics

`L_min` spaces candidate starting indices, and a start is sampled only when all
`L_max` future intervals fit inside the schedule. One sampled depth `k` selects
the single head whose velocity is supervised for that example. The current
implementation uses the evenly spaced schedule `linspace(0, 1, N+1)` and Euler
rollout, matching the described distillation procedure. Fused groups use the
actual interval widths to form their duration-weighted linear projections.

Fusion requires equally sized consecutive blocks (`N % NFE == 0`) and cannot
fuse more intervals per step than the student has heads. The inference
transformer still runs once per fused step; its recycle settings and other
sampling options remain those of the standard RFD4 inference config.
