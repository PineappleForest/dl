# Robust motion from six IMUs: backbone comparison on RunPod

Scripts that train and compare three pose backbones on AMASS, plus the GRU that repairs missing
sensor readings. Everything runs on the RunPod machine; nothing has to be installed on the PC.

| What is trained | What it is |
|---|---|
| **TransPose** | The network class of the cloned [TransPose repository](https://github.com/Xinyu-Yi/TransPose) (`net.TransPoseNet`), trained from scratch. |
| **LSTM** | The same three pose stages rebuilt in this project. Same sizes as TransPose, so it should land close to it: a check that the shared training code is sound. |
| **Transformer** | The three pose stages as Transformer encoders, each sized to the parameter count of the stage it replaces. |
| **GRU repair** | 2 layers x 128 units. Fills in the readings of a forearm or shank sensor that is silent for 100-500 ms. |

All three backbones keep TransPose's interfaces (IMU -> leaf joints -> all joints -> joint rotations)
and its two translation heads, so the repository's own inference and evaluation code runs on each.

## Run it

Copy this folder to the pod's volume (for example as `/workspace/dl`: upload a zip in Jupyter,
`runpodctl send`, or `scp`). Then, in a terminal on the pod:

```bash
cd /workspace/dl
bash runpod/00_setup.sh        # packages, git clone of TransPose, data and body-model checks, self-test
bash runpod/smoke_test.sh      # recommended, a few minutes: every step on a tiny subset
tmux new -s rmi 'bash runpod/run_all.sh'      # the real run; safe to restart, it resumes
```

`run_all.sh` runs these in order; each can also be run on its own:

| Script | Does |
|---|---|
| `runpod/00_setup.sh` | Installs missing Python packages (without touching the pod's PyTorch or NumPy), clones TransPose into `$TRANSPOSE_DIR`, checks AMASS, converts the SMPL model, runs `python -m rmi.selftest`. |
| `runpod/01_preprocess.sh` | AMASS -> synthetic IMU data: train / validation shards and the held-out test set. |
| `runpod/02_train_backbones.sh` | Trains TransPose, Transformer and LSTM, one after the other, with the same settings. |
| `runpod/03_train_gru.sh` | Trains the GRU repair and reports its error against holding the last reading. |
| `runpod/04_evaluate.sh` | Scores the three backbones with the TransPose repository's evaluator, offline and online. |
| `runpod/04b_evaluate_outages.sh` | Silences one forearm or shank sensor at a time in the test motions and scores each backbone on complete readings, on the last reading held, and with the GRU repair in front of it. |
| `runpod/05_visualize.sh` | Metric charts, training curves, GRU chart, outage charts, side-by-side motion videos, trajectories. |

### Afterwards: ablations of the Transformer

Not part of `run_all.sh`. When `run_all.sh` has finished:

```bash
bash runpod/smoke_test_ablations.sh                    # a few minutes, on the data of the smoke test
tmux new -s ablations 'bash runpod/06_ablations.sh'    # the real ablations; safe to restart, it resumes
```

| Study | Question | Rows | Extra trainings |
|---|---|---|---:|
| Stage swap | Which pose stage gains from attention? | LSTM or Transformer in each of the three pose stages: all 8 combinations, put together from the two finished runs. TransPose is listed next to them. | 0 |
| Frame order | Does the Transformer have to be told the order of the frames? | No frame positions / positions from frame 0 / positions with a random start (the design of the comparison). | 2 |
| Attention span | How much do the other frames add, and what does a model without look-ahead lose? | Own frame only / 20 past + 5 future frames per layer / past frames only / all frames (the design of the comparison). | 3 |
| Depth at equal size | Do more layers or wider layers help? | 2 / 4 (the design of the comparison) / 6 encoder layers. The feed-forward widths are solved so the parameter count stays the same: 2051 / 528 / 1045 at 2 layers, 340 / 88 / 175 at 6. | 2 |

An **extra training** is one more Transformer backbone trained from scratch with one setting
changed and everything else as in the main run (data, seed, windows, epochs, steps). Each takes
about as long as the Transformer did in `run_all.sh`; the command prints an estimate when it
starts. The Transformer of the main run is the reference of every study and is not trained again.

The table of the stage swap is written first, before any training starts (nine models are scored,
so it takes about three times as long as the offline part of `04_evaluate.sh`). The seven
trainings follow, one after the other, and the complete report is written at the end. Everything
goes to `$WORK_DIR/ablations` (see Results).

```bash
bash runpod/06_ablations.sh --studies swap           # only the study that needs no training
bash runpod/06_ablations.sh --studies swap order     # any selection of swap, order, span, depth
bash runpod/06_ablations.sh --no-train               # the report of what is trained so far
bash runpod/06_ablations.sh --set train.epochs=30    # shorter trainings for every variant
```

With `--set`, the settings no longer match the main run, so a reference with the same settings is
trained as well (8 shorter trainings) and the comparison stays like for like. Use `--out` to keep
such a set apart from full-length ablations.

### Body-surface videos: where on the body is a model wrong?

`06_ablations.sh` makes these first, from the weights of `run_all.sh`, and puts them into
`$WORK_DIR/ablations/mesh_videos` (they are no ablation; one command then gives all the evidence).
On their own, also only when `run_all.sh` has finished:

```bash
bash runpod/05b_mesh_videos.sh       # 3 motions, 10 s each, written to $WORK_DIR/vis
```

A video shows the ground truth, TransPose and the Transformer side by side as body surfaces (the
SMPL mesh of the mean body shape). A body is gray where its surface lies on the ground truth and
turns red with the distance from it; at 15 cm and beyond it is fully red (`--max-cm`). The line
below a body gives its mesh error for the frame and for the clip, measured like the mesh error in
`results.md`.

- Every body stands at its own place and keeps the true height of the pelvis. The way through the
  room is left out, and so is the translation a model predicts (`trajectory_*.png` shows that), so
  the colour shows the pose and nothing else.
- Hands and feet are kept straight in every body, also in the ground truth: none of the networks
  predicts wrists and ankles, and the repository's evaluator leaves them out the same way.
- The clip is the 10 seconds of a motion in which the true pose changes most, a rule that looks at
  no model. `--seqs`, `--start` and `--seconds` choose by hand.
- Every video comes with one picture (`.png`): the frame in which the models differ most. It is
  picked to show a difference, not a typical frame.

```bash
bash runpod/05b_mesh_videos.sh --seqs 0 7 21 --seconds 15                 # choose the motions and the length
bash runpod/05b_mesh_videos.sh --backbones transpose transformer lstm     # the LSTM as a fourth body
bash runpod/06_ablations.sh --videos 5 --video-seconds 15                 # more and longer videos with the ablations
bash runpod/06_ablations.sh --videos 0                                    # the ablations without videos
```

### Two things the pod needs

1. **AMASS (SMPL+H)** in one folder, either as the archives downloaded from the website
   (`ACCAD.tar.bz2`, `BMLhandball.tar.bz2`, ...) or already extracted, one folder per dataset:
   `AMASS/TotalCapture/s1/acting1_poses.npz`, `AMASS/ACCAD/...`, `AMASS/BMLhandball/...`
   The setup script extracts every archive that is not extracted yet into the same folder. If it
   is interrupted, running it again continues with the archive it stopped at. The archives can be
   deleted afterwards to save space.
   The default location is `/workspace/AMASS`. If yours differs: `export AMASS_DIR=/path/to/AMASS`
   before running, or edit [runpod/env.sh](runpod/env.sh).
   Only the folder name `TotalCapture` matters (it is the test set); other folders may be named
   differently from their archives. Motion files must be the SMPL+H ones (`..._poses.npz`).
2. **The SMPL body model**, which has to be downloaded by hand (licence): register at
   <https://smpl.is.tue.mpg.de>, download "SMPL for Python" version 1.0.0, and copy
   `smpl/models/basicmodel_m_lbs_10_207_0_v1.0.0.pkl` to `/workspace/smpl/` on the pod, or into
   the `smpl/` folder of this project on the pod. The setup script stops with these instructions
   until the file is there.
   Do not push the file to a public repository: the SMPL licence forbids redistributing it, which
   is why `.gitignore` excludes `*.pkl`. Copy it to the pod directly instead (the upload button in
   JupyterLab, `runpodctl send`, or `scp`).
   The SMPL+H model that ships with AMASS is a different model and does not work.

### Paths

Set in [runpod/env.sh](runpod/env.sh); export a variable before running to override it.

| Variable | Default | Meaning |
|---|---|---|
| `AMASS_DIR` | `/workspace/AMASS` | extracted AMASS datasets |
| `SMPL_FILE` | `/workspace/smpl/basicmodel_m_lbs_10_207_0_v1.0.0.pkl` | official SMPL model (male); if it is not there, `smpl/` in this project is used |
| `TRANSPOSE_DIR` | `/workspace/TransPose` | where the repository is cloned |
| `WORK_DIR` | `/workspace/rmi_work` | everything this project writes |
| `CONFIG` | `configs/default.json` | settings file |

## Results

| File | Content |
|---|---|
| `$WORK_DIR/eval/results.md` | The comparison: SIP error, angular error, positional error, mesh error and jitter for each backbone, offline and online, plus parameter counts and translation error. Also as `results.json` and `results.csv`. |
| `$WORK_DIR/eval/outage.md` | Sensor outages: the pose errors of each backbone inside an outage, in the first 0.5 s after it and over all frames, on complete readings, on the last reading held and with the GRU repair. Also by outage length and by silent sensor, and as `outage.json` and `outage.csv`. |
| `$WORK_DIR/vis/metrics_*.png` | The numbers of `results.md` as charts. |
| `$WORK_DIR/vis/outage_*.png` | The numbers of `outage.md` as charts: errors inside outages, and errors against the outage length. |
| `$WORK_DIR/vis/training_*.png` | Validation errors and training losses per epoch. |
| `$WORK_DIR/vis/motion_*.mp4` | Ground truth, TransPose, Transformer and LSTM side by side. |
| `$WORK_DIR/vis/trajectory_*.png` | Root trajectory from above. |
| `$WORK_DIR/vis/gru_repair.png`, `$WORK_DIR/runs/gru/gru_eval.json` | GRU repair against holding the last reading. |
| `$WORK_DIR/runs/<backbone>/` | Checkpoints (`best.pt`, `last.pt`), `history.json`, `params.json`. For TransPose also `transpose_weights_best.pt`, a weight file the repository loads as is. |
| `$WORK_DIR/ablations/ablations.md` | The ablations (`06_ablations.sh`): one table per study with the five error measures of the repository's evaluator, and on how many test motions each row beats the design of the comparison. Also as `ablations.json` and `ablations.csv`. |
| `$WORK_DIR/ablations/charts/` | The ablation tables as charts (`ablation_<study>_<test set>_<mode>.png`) and the validation errors of the trained variants per epoch (`ablation_<study>_training.png`). |
| `$WORK_DIR/ablations/runs/<variant>/` | The trained variants: checkpoints, `history.json`, `params.json`. The log of the command is `$WORK_DIR/ablations/ablations.log`. |
| `$WORK_DIR/ablations/mesh_videos/` | Body-surface videos of the main run, made by `06_ablations.sh`: ground truth, TransPose and Transformer side by side, red where a body is away from the ground truth (`mesh_<test set>_<n>.mp4`), one picture per video (`.png`) and `mesh_videos.json` with the mesh error of every model per clip. `05b_mesh_videos.sh` writes the same files to `$WORK_DIR/vis`. |

## The models in pictures

Every backbone is the same chain of five sub-networks. The three backbones differ only in what is
inside the three pose stages.

![The five sub-networks of every backbone](docs/model_pipeline.png)

One pose stage, built with LSTM layers (TransPose and the LSTM backbone) and with Transformer
layers (the Transformer backbone), and the sizes of the three stages:

![One pose stage as an LSTM and as a Transformer](docs/model_stages.png)

The GRU repair sits in front of a backbone and fills in the readings of a silent sensor:

![The GRU that repairs a silent sensor](docs/model_gru_repair.png)

[docs/gru_repair.md](docs/gru_repair.md) explains this drawing piece by piece, and the GRU repair
as a whole: its inputs, the network, the training, what is measured and its limits.

Each drawing is in [docs/](docs) twice: as `.svg` (sharp at any size, for PowerPoint, Word or a
drawing program) and as `.png` (1920 pixels wide, for Google Slides, LaTeX and everything else).
The `.png` is a picture of the `.svg`: after a change to an `.svg`, make the `.png` again.

## What is the same for the three backbones, and what differs

The same, from one settings file ([configs/default.json](configs/default.json)):

- training data, validation subjects and test set
- the windows each step sees (same seed, same window lengths 200 / 100 / 26 frames, same order)
- losses, optimiser (Adam), learning rate (1e-3, warm-up then cosine), 100 epochs, steps per epoch,
  batch size (256 windows of 200 frames), gradient clipping, input dropout, joint noise
- the two translation heads (TransPose's LSTMs) and all post-processing
- evaluation code, test motions, checkpoint rule (best validation joint-rotation error)

Different: only the three pose stages.

| Parameters | TransPose | LSTM | Transformer |
|---|---:|---:|---:|
| Pose-S1 (IMU -> leaf joints) | 2,656,015 | 2,656,015 | 2,656,783 |
| Pose-S2 (-> all joints) | 180,421 | 180,421 | 180,253 |
| Pose-S3 (-> joint rotations) | 700,762 | 700,762 | 700,798 |
| Trans-B1 + Trans-B2 | 1,261,573 | 1,261,573 | 1,261,573 |
| Total | 4,798,771 | 4,798,771 | 4,799,407 |

These are the counts the code is built to produce (the feed-forward width of each Transformer
stage is solved for: 768 / 198 / 393 at widths 256 / 64 / 128, 4 layers, 4 heads). The self-test and
every training run print the real counts; the self-test fails if a stage is off by more than 1 %.

To change a setting for all three, edit the settings file or pass it on the command line:

```bash
bash runpod/02_train_backbones.sh --set train.epochs=50 train.lr=5e-4
```

Pass the same `--set` to the later scripts too, or better, put the change in the settings file.

## How it works

- **Data** ([rmi/preprocess.py](rmi/preprocess.py)) follows TransPose's `preprocess.py`: 24 body
  joints of the SMPL+H poses, AMASS frame rotated to the DIP frame, six virtual sensors (forearms,
  shanks, head, pelvis), orientations from joint rotations, accelerations from finite differences
  of mesh vertices at 60 fps. The body model, kinematics and input normalisation are imported
  from the clone. Subjects are split before any windowing. Test set: the AMASS subset named in
  `data.test_datasets` (TotalCapture), never trained on.
- **Training** ([rmi/train_backbone.py](rmi/train_backbone.py)) uses the recipe of the TransPose
  paper, because the repository contains no training code: each sub-network has its own loss;
  Pose-S2 and Pose-S3 are fed ground-truth joints with Gaussian noise (sigma 0.04); the translation
  heads are fed the joints predicted by the pose stages.
- **Evaluation** ([rmi/evaluate.py](rmi/evaluate.py)) calls the repository's
  `normalize_and_concat`, `forward_offline`, `forward_online` and `PoseEvaluator`. For the
  Transformer and LSTM, the repository's network object is used with its five sub-networks swapped
  for ours ([rmi/tp_bridge.py](rmi/tp_bridge.py)), so pose reconstruction, translation fusion and
  scoring are the repository's code for all three.
- **GRU repair** ([rmi/train_gru.py](rmi/train_gru.py)): input is the 72 sensor features with the
  silent sensor held at its last reading, the mask and the gap age. The GRU is causal and changes
  only the missing readings. Outages grow from 100 ms to 500 ms during the first half of training.
  It is one network for all three backbones, trained on the sensor readings alone (the sensor-only
  stage of the proposal). Explained in full in [docs/gru_repair.md](docs/gru_repair.md).
- **Sensor outages** ([rmi/evaluate_outage.py](rmi/evaluate_outage.py)): every test motion gets
  outages the way the GRU saw them in training (3 per 200 frames, 6-30 frames long, one of the four
  limb sensors at a time), at the same places for every backbone. Each backbone then runs on three
  inputs: complete readings, the silent sensor held at its last reading, and the output of the
  GRU. The repository's evaluator scores the frames inside an outage, the first 0.5 s after the
  sensor returns, and all frames. In the proposal's evaluation plan this gives rows A (LSTM, last
  reading held), B (Transformer, last reading held) and E (Transformer, sensor-only GRU). Rows C
  and D need the task-aware GRU, which is not built.
- **Ablations** ([rmi/ablations.py](rmi/ablations.py)): the Transformer stage
  ([rmi/models/stages.py](rmi/models/stages.py)) has two switches. `model.tf_positions` sets the
  frame positions: `random` (they start at a random place in every training window), `fixed` (from
  frame 0) or `none`. `model.tf_past` / `model.tf_future` limit how many frames back / ahead a
  frame may attend to in every layer (-1 = no limit). Their defaults are the design of the
  comparison; every trained variant changes one of them, or the number of layers. The stage swap
  needs no training: every sub-network is trained on its own loss and from noisy ground-truth
  joints, so no stage was fitted to the output of another one, and Pose-S1 of one run can feed
  Pose-S2 of the other. Every row is scored like the backbones in `results.md`. Each row is a
  single training run; TransPose and "LSTM in all three stages" are the same network trained
  twice, so the gap between those two rows shows how much two runs differ by chance.
- **Body-surface videos** ([rmi/mesh_video.py](rmi/mesh_video.py)): the repository's body model
  turns the true pose and the pose of every model into the SMPL mesh of the mean body. The
  distance between the same point of the surface on a model's body and on the true one, with the
  pelvis of both at the same place, sets the colour; its mean over the surface is the mesh error
  of the repository's evaluator. Everything is drawn off-screen (no display, no OpenGL, no
  further package). matplotlib cannot hide what lies behind something else, so the module draws
  the bodies itself: every triangle that faces the viewer is filled pixel by pixel, the nearest
  one shows (a depth buffer), and the colours are blended smoothly. matplotlib adds the text and
  writes the video.

## Good to know

- **Nothing here was executed on the PC it was written on** (no Python there by choice). The setup
  self-test and the smoke test are the first real runs: do both before the long run and send back
  any error they print. The same holds for the ablations: run `runpod/smoke_test_ablations.sh`
  before `runpod/06_ablations.sh`.
- The ablations train seven more Transformers, so plan for about seven times the Transformer's
  training time in `run_all.sh`, plus the scoring of 16 models (offline only, unless `--modes
  offline online` is given). Interrupting is harmless: the same command continues where it stopped.
- A limit on the attention span costs GPU memory in training (PyTorch keeps a copy of the limit
  for every layer and window: by estimate about 2 GB more than the main run at the default
  sizes; this was not measured). Before the
  long trainings, `06_ablations.sh` therefore tries six training steps of such a variant. If they
  fail, it tries again with the training data kept in main memory (`train.data_device=cpu`, which
  changes no result) and trains the two variants concerned that way. If that fails too, it stops
  at once and says so; `--studies swap order depth` then leaves the attention span out.
- The body-surface videos are 300 pictures per 10 s clip and take some minutes (not measured).
  If they cannot be made, `06_ablations.sh` says so and goes on with the ablations;
  `05b_mesh_videos.sh` makes them alone afterwards.
- The test data is synthetic IMU data from AMASS TotalCapture, so the numbers are not directly
  comparable with the real-sensor numbers in the TransPose paper. A test set in the repository's
  own `test.pt` format (for example real DIP-IMU processed with the repository's `preprocess.py`)
  can be added with `bash runpod/04_evaluate.sh --test-set DIP=/path/to/folder`.
- TransPose's released weights can be scored next to the trained runs:
  `--runs transpose=$WORK_DIR/runs/transpose official=/path/to/weights.pt` (list every run you want).
- Online evaluation feeds one frame at a time and takes the longest (expect tens of minutes per
  backbone on TotalCapture). `--modes offline` skips it.
- The outage evaluation runs offline only. It scores every backbone on three inputs and on several
  sets of frames, so it takes several times as long as the offline part of `04_evaluate.sh`.
  `bash runpod/04b_evaluate_outages.sh --modes offline online` adds the frame-by-frame mode.
- The repository's evaluator builds the full body mesh of a whole motion at once: roughly 1 GB of
  RAM per 1,000 frames, so a 10,000-frame motion needs about 10 GB. If the evaluation is killed
  for lack of memory, use a pod with more RAM (not a bigger GPU).
- No `tmux` on the pod? `nohup bash runpod/run_all.sh > run.log 2>&1 &` does the same job; follow
  it with `tail -f run.log`. Each step also writes its own log to `$WORK_DIR/logs/`.
- If the scripts fail with `$'\r': command not found`, the files got Windows line endings on the
  way to the pod: `sed -i 's/\r$//' runpod/*.sh`.
- If the GPU runs out of memory, lower `train.batch_size` in the settings file (it applies to all
  three backbones, so the comparison stays fair).
- After changing data settings or adding datasets, run `bash runpod/01_preprocess.sh` again; it
  reprocesses what changed (`--force` rebuilds everything).
