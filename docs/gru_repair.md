# The GRU repair, explained

Every backbone needs 72 numbers from the six sensors in every frame. When one sensor stops sending
for a moment, the GRU repair fills in what that sensor would have sent, so the backbone still gets
all 72. It is one small network, trained once, and it works in front of any of the three backbones.

![The GRU that repairs a silent sensor](model_gru_repair.png)

The drawing is [model_gru_repair.svg](model_gru_repair.svg); the `.png` is a picture of it. The
code is in three files: [rmi/models/gru_repair.py](../rmi/models/gru_repair.py) (the network),
[rmi/outage.py](../rmi/outage.py) (the outages and the held readings) and
[rmi/train_gru.py](../rmi/train_gru.py) (the training).

## The problem it solves

- **The case.** One forearm or shank sensor is silent for 100 to 500 ms, which is 6 to 30 frames at
  60 frames per second. Only one sensor is silent at a time. The head and pelvis sensors always
  send.
- **Without a repair.** The simple answer is to repeat the last reading of the silent sensor until
  it sends again. This project calls that "last reading held", and it is the baseline. It is right
  only while the reading does not change: in a fast arm swing the held reading is soon far from
  the truth.
- **With the repair.** The GRU starts from the held reading and predicts how far the real reading
  has moved away from it since the sensor went silent.

A GRU (gated recurrent unit) is a recurrent network like an LSTM: it reads the frames one after
the other and keeps a memory of what it has seen. It is a little lighter than an LSTM.

## How to read the drawing

Everything in the drawing happens once per frame, from left to right.

| Part of the drawing | What it is |
|---|---|
| Three white boxes on the left | The inputs of the frame: the held readings (72 numbers), the gap age (6) and the mask (6). Joined, they are 84 numbers. |
| Violet box "GRU" | The trained network, 2 layers of 128 units. It carries a memory from frame to frame. It sees the past and the present frame, never the future. |
| Violet box "Linear" | One trained layer. It turns the 128 numbers of the GRU into 54 corrections. |
| Gray dashed box "Fill the gap" | Arithmetic without weights. It adds the corrections to the held readings of the silent sensor and leaves every real reading as it was sent. |
| White box on the right | The result: 72 numbers again, in the form every backbone expects. |
| Line over the top | The held readings also go around the network. The network does not output readings, it outputs corrections, and they are added to the held readings. |
| Line along the bottom | The mask also goes around the network. "Fill the gap" uses it to choose, for every sensor, between the real reading (mask 1) and the corrected one (mask 0). |
| The two notes under the drawing | Violet means trained (188,214 weights in all). Gray dashed means fixed, nothing in it is trained. |

## The three inputs

**Held readings, 72 numbers.** These are the numbers a backbone normally gets: for each of the six
sensors, 3 for the acceleration and 9 for the orientation (a 3 x 3 rotation matrix). They are in
TransPose's form: the readings of the forearms, shanks and head are given relative to the pelvis
sensor, and the acceleration is divided by 30. The first 18 numbers are the accelerations, the
other 54 the orientations. The sensors come in this order: left forearm, right forearm, left shank,
right shank, head, pelvis. For a silent sensor, its 12 numbers are those of the last frame in which
it sent.

**Mask, 6 numbers.** One per sensor: 1 if the sensor sent a reading in this frame, 0 if it is
silent.

**Gap age, 6 numbers.** One per sensor: the number of frames since the sensor last sent. It is 0
while the sensor sends. Inside the network it is divided by 30 and limited to 4, so half a second
of silence is the value 1.

One sensor around a short outage:

| Frame | Sensor sends | Mask | Gap age | Held reading |
|---:|---|---:|---:|---|
| 10 | yes | 1 | 0 | reading of frame 10 |
| 11 | yes | 1 | 0 | reading of frame 11 |
| 12 | no | 0 | 1 | reading of frame 11 |
| 13 | no | 0 | 2 | reading of frame 11 |
| 14 | no | 0 | 3 | reading of frame 11 |
| 15 | yes | 1 | 0 | reading of frame 15 |

The GRU gets the readings of all six sensors, not only of the silent one. The five sensors that
still send show how the body is moving, and that helps to guess the sixth.

## The network

| Part | Size | Weights |
|---|---|---:|
| GRU layer 1 | 84 numbers in, 128 units | 82,176 |
| GRU layer 2 | 128 in, 128 units | 99,072 |
| Linear layer | 128 in, 54 out | 6,966 |
| Total | | 188,214 |

That is about 4 % of one backbone (4.8 million weights). The GRU runs in one direction only, so it
never looks ahead and adds no delay.

## From corrections to repaired readings

The linear layer gives 54 corrections per frame: for each of the six sensors, 3 for the
acceleration and 6 for the orientation.

- **Acceleration.** Repaired acceleration = held acceleration + correction.
- **Orientation.** An orientation is a rotation matrix, and a rotation matrix with numbers added to
  it is no longer a rotation matrix. So the held matrix is written as 6 numbers (its first two
  columns, the "6D" form), the 6 corrections are added, and the result is made a proper rotation
  again: the first column is scaled to length 1, the second is made perpendicular to the first and
  scaled to length 1, and the third is the cross product of the two. The repaired orientation is
  therefore always a valid rotation.
- **Only the gap is filled.** Corrections come out for all six sensors, but only those of a silent
  sensor are used: output = mask x real reading + (1 - mask) x corrected reading. A reading that
  was sent passes through unchanged.

**It starts as the baseline.** The linear layer starts with all its weights at zero. All
corrections are then zero, so an untrained GRU repair gives exactly the held readings. Training
starts from the baseline, not from random output.

## Training

The training data are the same motions the backbones are trained on, with complete readings. The
outages are made during training, so the true reading behind every gap is known.

One training step:

1. Take 256 windows of 200 frames.
2. Hide readings. Each window is cut into 3 equal parts, and each part gets one outage of random
   length, at a random place, in one of the four limb sensors picked at random. Outages never
   overlap, and a frame with a real reading always comes before an outage.
3. Build the three inputs and run the network.
4. Loss: the squared difference between the repaired and the true readings, counted only where a
   reading was hidden. There is one term for the acceleration and one for the orientation (the 9
   numbers of the matrix), and they are added.
5. One step of the Adam optimiser.

The outages start short. The longest allowed outage grows from 6 to 30 frames during the first half
of the training and stays at 30 after that (a curriculum).

| Setting | Value | Name in [configs/default.json](../configs/default.json) |
|---|---|---|
| Layers, units | 2, 128 | `gru.layers`, `gru.hidden` |
| Epochs | 30 | `gru.epochs` |
| Window, batch | 200 frames, 256 windows | `gru.seq_len`, `gru.batch_size` |
| Learning rate | 1e-3, warm-up over the first 3 % of the steps, then a cosine down to 1e-5 | `gru.lr`, `gru.min_lr`, `gru.warmup_frac` |
| Gradient clipping | 1.0 | `gru.grad_clip` |
| Outage length | 6 to 30 frames | `gru.gap_min`, `gru.gap_max` |
| Outages per window | 3 | `gru.gaps_per_window` |
| Sensors that can go silent | 0, 1, 2, 3 = left forearm, right forearm, left shank, right shank | `gru.sensors` |
| Curriculum | the first half of the training | `gru.curriculum_frac` |
| Loss weights | 1.0 acceleration, 1.0 orientation | `gru.acc_weight`, `gru.ori_weight` |
| Seed | 0 | `gru.seed` |

**Which epoch is kept.** After every epoch the GRU is measured on the validation motions, with the
same outages every time. Two errors of the hidden readings are taken, for the GRU and for holding
the last reading: the acceleration error in m/s² and the orientation error in degrees (the angle
between the repaired and the true orientation). The score is the GRU error divided by the holding
error, for acceleration plus the same for orientation. 2.0 means no better than holding, lower is
better. `best.pt` is the epoch with the lowest score.

## What is measured, and where to find it

| File | What it holds |
|---|---|
| `$WORK_DIR/runs/gru/gru_eval.json` | The error of the hidden readings for the GRU and for holding the last reading, on the validation and the test set: overall, per sensor, and by gap age (1 to 30 frames). Also the share of the holding error that the GRU removes, in percent. |
| `$WORK_DIR/vis/gru_repair.png` | The same two errors as curves against the time since the sensor went silent. |
| `$WORK_DIR/eval/outage.md` | What counts in the end: the pose errors of every backbone on complete readings, on held readings and with the GRU repair. |
| `$WORK_DIR/runs/gru/` | `best.pt`, `last.pt` and `history.json` (the errors of every epoch). |

The first two files say how well the readings are repaired. Only `outage.md` says whether a better
reading also gives a better pose.

## How it works with the backbones

- **One GRU for all three.** No backbone takes part in the training of the GRU. It learns from the
  sensor readings alone, which the proposal calls the sensor-only stage. Its output has the form
  of the normal input, so it fits in front of TransPose, the LSTM and the Transformer without a
  change to them.
- **In the outage evaluation** ([rmi/evaluate_outage.py](../rmi/evaluate_outage.py)) every test
  motion gets outages like those of the training, at the same places for every backbone. The GRU
  runs once over the whole motion, frame after frame, and each backbone is then scored on three
  inputs: complete readings, held readings, repaired readings.
- **Not built.** The task-aware GRU of the proposal, trained through a backbone on the pose error,
  does not exist in this project.

## Run it

`runpod/run_all.sh` already does all of this. To run the steps alone:

```bash
# in a terminal on the RunPod pod
cd /workspace/dl
bash runpod/03_train_gru.sh            # trains the GRU; goes on from last.pt if there is one
bash runpod/04b_evaluate_outages.sh    # the backbones with and without the repair
bash runpod/05_visualize.sh            # the charts
```

To change a setting, edit the settings file or pass it on the command line, for example
`--set gru.epochs=50`. The outage evaluation takes its outages from the same settings, so a change
to the outage settings must be given to `04b_evaluate_outages.sh` too.

## Limits

- One sensor is silent at a time, and only a forearm or a shank. Outages of the head or the pelvis
  sensor are not trained. The pelvis is a special case: the numbers of the other sensors are given
  relative to it.
- Outages last 100 to 500 ms. Longer ones were never seen in training.
- Every training outage follows at least one real reading. A sensor that is silent from the first
  frame has nothing to hold: the code then fills zeros, and that case is not trained.
- The sensors are virtual. Their readings are computed from the AMASS motions, without the noise
  and drift of real sensors.
- The training lowers the error of the readings. Whether that lowers the pose error is a separate
  question, answered by `outage.md`.
