# Development log

The full record of the project: every experiment, including those that failed, how to rerun them, and data credits. For a summary of the current detector, see the [README](README.md).

A detector that takes one second of microphone audio at 16 kHz and produces a drone/no-drone score. Eventually it will run continuously, smooth consecutive decisions into alerts, and work on unfamiliar microphones and in unfamiliar places.

Source document: [Acoustic drone detection — project primer](<Acoustic drone detection — project primer.pdf>), especially the project plan (p.10) and real-data preparation (pp.30-32).

## Setup

Dependencies are managed with uv (`pyproject.toml` + `uv.lock`). Run everything from the project folder:

```bash
uv run check_setup.py          # confirms Python, librosa, torch and the GPU
uv run python your_script.py   # run any script with the project environment
```

Add packages with `uv add <package>`, never `pip install` (the next `uv sync` removes anything uv didn't install). On Windows uv installs the CUDA 12.8 PyTorch build, on Linux the default CUDA build from PyPI, on macOS the MPS build. Use `pathlib` for paths so code runs on every machine.

Code lives in `src/ml_project/` and is importable as `import ml_project`. Keep datasets in `data/`, which is ignored by Git.

## Milestone 1 results: random forest on DroneAudioDataset

Mean [min-max] over folds. Pd is read off the test ROC curve, not from a calibrated threshold.
Silent windows and fragments under 0.5 s are removed. Reproduce with `scripts/baseline_dad.py`.

| Feature set | Split | AUC | Pd@1% FA | Pd@5% FA |
|---|---|---|---|---|
| MFCC-only | Random clips | 0.997 [0.995-0.998] | 0.937 [0.911-0.963] | 0.992 [0.982-0.996] |
| MFCC-only | Published grouping | 0.994 [0.990-0.997] | 0.857 [0.757-0.911] | 0.976 [0.968-0.984] |
| MFCC-only | Strict grouping | 0.901 [0.809-0.974] | 0.220 [0.000-0.650] | 0.589 [0.087-0.929] |
| Full baseline | Random clips | 0.997 [0.996-0.999] | 0.935 [0.899-0.962] | 0.991 [0.982-1.000] |
| Full baseline | Published grouping | 0.994 [0.992-0.995] | 0.856 [0.760-0.903] | 0.975 [0.953-0.987] |
| Full baseline | Strict grouping | 0.875 [0.730-0.973] | 0.218 [0.000-0.647] | 0.576 [0.080-0.893] |

- **Random clips / Published grouping:** 5 folds; the latter uses EchoHawk's group rule.
- **Strict grouping:** 3 folds, each holding out one whole drone recording family and a third of the background recordings; training clips that share a mixed-in background with the test fold are removed. The held-out drone is also an unfamiliar one, so this drop mixes leakage with a harder task. Three folds make it noisy.

### Reproducing EchoHawk, and what its grouping misses

EchoHawk's own code, features and split rule (`scripts/reproduce_echohawk.py`):

| Protocol | AUC | Pd@1% FA | Pd@5% FA |
|---|---|---|---|
| published code, seed 0 | 0.980 [0.980-0.980] | 0.725 [0.725-0.725] | 0.908 [0.908-0.908] |
| published grouping, 10 splits | 0.964 [0.918-0.985] | 0.739 [0.653-0.813] | 0.882 [0.808-0.928] |
| random split, 10 splits | 0.983 [0.980-0.986] | 0.786 [0.760-0.809] | 0.920 [0.899-0.936] |
| fragments and silence removed, published grouping | 0.984 [0.974-0.990] | 0.814 [0.713-0.880] | 0.929 [0.888-0.965] |
| fragments and silence removed, random split | 0.990 [0.983-0.994] | 0.894 [0.866-0.923] | 0.963 [0.944-0.979] |
| fragments and silence removed, strict grouping | 0.951 [0.934-0.973] | 0.359 [0.018-0.548] | 0.733 [0.589-0.862] |

Issues found in the published protocol:

1. **Padded fragments.** Files are 1.024 s long, so cutting them into 1 s clips leaves 24 ms scraps padded with zeros: 1,088 of 2,420 "drone clips" hold under 0.1 s of audio.
2. **Background leakage.** 10,000 of the 10,372 background files are named as slices of ESC-50 clips (48 of 53 sampled slices matched by waveform). EchoHawk treats each slice as its own recording.
3. **Drone sessions.** The 257 "sessions" are mostly consecutive slices of a few long recordings: the audio is continuous across file boundaries in `B_S2_D1`, `Membo_0`, `Membo_1` and `Membo_2`. Assigning the `mixed_*` files to the same drones rests on their names and numbering.
4. **Background sounds inside drone clips.** 124 of the 134 `mixed_*` drone recordings contain an identifiable ESC-50 clip, and `mixed_N` and `mixed_membo_N` share the same one in all 57 pairs where both were identified (the other 10 are inferred from their partner). The same sound can therefore be labelled "drone" in training and "background" in testing. Found after a listener flagged one clip as an animal: it has a crying baby mixed in (`scripts/check_mixed.py`).
5. **Duplicates inside ESC-50.** 9 pairs of clips share audio despite different Freesound ids (`scripts/check_esc_duplicates.py`).

The EchoHawk table above isolates issues 1-3 only; our own table corrects all five.

**Listening check:** 39 of 40 random clips sounded correctly labelled, and the drone was audible in 19 of 20 further `mixed_*` clips. The two rejected clips are excluded, along with equally buried seconds of the same recordings and clips where the added background carries over 99% of the energy: 16 clips in all (`results/excluded_clips.csv`). Background share alone does not predict audibility: drones were still audible under 99% wind.

ESC-50 must not be added as if it were independent data: DroneAudioDataset already contains it.

## Results on unfamiliar drones

Ten drone sources, tested by hiding two whole sources at a time (`src/ml_project/pool.py`). Backgrounds are split by recording. Numbers average the ten sources. "Frozen threshold" means set on reserved background clips and then left alone, as in real use. The CNNs average 3 seeds, AST uses 1. Reproduce with `scripts/run_ladder.py`.

| Model | AUC | Pd@1% FA | Pd@5% FA | Pd, frozen threshold | FA, frozen threshold |
|---|---|---|---|---|---|
| RF | 0.845 | 0.018 | 0.188 | 0.020 | 0.011 |
| CNN | 0.912 | 0.317 | 0.542 | 0.366 | 0.017 |
| CNN + pitch | 0.936 | 0.403 | 0.627 | 0.465 | 0.018 |
| CNN + noise | 0.910 | 0.312 | 0.565 | 0.373 | 0.016 |
| CNN + mic | 0.928 | 0.339 | 0.615 | 0.408 | 0.018 |
| CNN + mask | 0.941 | 0.355 | 0.637 | 0.439 | 0.019 |
| CNN + all | 0.950 | 0.456 | 0.716 | 0.498 | 0.015 |
| AST | 0.975 | 0.693 | 0.883 | 0.738 | 0.013 |
| AST + all | 0.979 | 0.804 | 0.893 | 0.803 | 0.011 |
| RF, random split | 0.992 | 0.930 | 0.972 | 0.902 | 0.003 |
| CNN, random split | 0.999 | 0.986 | 0.995 | 0.983 | 0.009 |

![Model comparison](results/model_ladder.png)

- The random-split rows show how misleading the easy test is: the same random forest scores 0.93 there and 0.02 on unfamiliar drones.
- The hardest source is `cooee`, where even AST + all catches only 22%.

### Trying to improve AST (`scripts/tune.py`)

Longer training, a lower learning rate and louder added noise were compared using training drones only (nested cross-validation), then each fold's choice was scored on its hidden sources with 3 seeds.

| Model | AUC | Pd@1% FA | Pd@5% FA |
|---|---|---|---|
| AST, chosen settings, one model (mean of 3 seeds) | 0.979 | 0.782 | 0.898 |
| AST, chosen settings, average of 3 models | 0.985 | 0.827 | 0.932 |

- No setting was clearly better than the original one, which was chosen in 3 of 5 folds.
- Single-model Pd@1% FA was 0.759, 0.780 and 0.808 across the seeds, so the 0.804 for "AST + all" above is at the lucky end of normal variation.
- Averaging three models helps, at three times the compute.
- `cooee` stays at 23%.

### Adding more kinds of drones (`scripts/run_extra.py`)

Training also on 17 drones from the Polish outdoor set and the DJI Flip set, with the same settings, seeds and hidden sources. The Matrice 300 and Yuneec H520 are left out when Salford is tested, because Salford appears to contain them.

| Model | AUC | Pd@1% FA before | after | Pd@5% FA before | after |
|---|---|---|---|---|---|
| One AST model (mean of 3 seeds) | 0.985 | 0.782 | 0.803 | 0.898 | 0.932 |
| Average of 3 AST models | 0.988 | 0.827 | 0.834 | 0.932 | 0.950 |

The gain at 1% false alarms is small: per seed it was 0.759, 0.780, 0.808 before and 0.795, 0.786, 0.827 after. With the threshold frozen in advance, detection rose from 0.821 to 0.867 for the 3-model average, but measured false alarms also rose from 1.2% to 1.6%.

Before retraining, the AST models caught 89-100% of the clips of each Polish drone model (5-13 m away) but raised false alarms on 14% of field background from the DJI Flip microphones, against a 1% target. An unfamiliar microphone needs its own calibration.

### Adding everyday noises (`scripts/run_extra.py noise`)

Training also on 5,903 one-second windows from FSD50K and TAU Mobile did not help. The average of 3 AST models fell from 0.827 to 0.799 at 1% false alarms (0.834 with the new drones alone), and every small model trained with the noises scored lower than its counterpart without them. The noises are not used in the final model.

## The small deployed model

The live detector uses YAMNet, a 3.2M-weight network pretrained by Google on everyday sounds. Its 521-sound output is replaced by one drone score, it is retrained gently (learning rate 1e-4) on our data plus the new drones, with three averaged AST models as teacher, then exported to ONNX and compressed to INT8 (`scripts/improve_small.py`).

Fifteen designs were compared on training drones only (nested cross-validation), and the same one won in all 5 folds. These validation scores were used for choosing, so they are not test results:

| Design | Validation Pd@1% FA | with new drones | with new drones and noises |
|---|---|---|---|
| Small CNN (24 filters, the old design) | 0.370 | 0.578 | |
| Small CNN, 48 filters / trained longer | 0.376 / 0.416 | | |
| Small CNN, 96 filters | 0.381 | 0.597 | 0.548 |
| YAMNet, learning rate 1e-3 | 0.372 | 0.551 | |
| YAMNet, 3e-4 | 0.500 | 0.642 | 0.628 |
| YAMNet, 3e-4, trained longer | | 0.633 | 0.607 |
| **YAMNet, 1e-4** | | **0.716** | |

Test on the ten hidden sources, scored after that choice (mean of 2 seeds):

| Model | AUC | Pd@1% FA | Pd@5% FA | Pd, frozen threshold | FA, frozen threshold |
|---|---|---|---|---|---|
| Old small model, INT8 (85 KB) | 0.951 | 0.455 | 0.704 | 0.483 | 0.012 |
| New, without a teacher | 0.972 | 0.745 | 0.856 | 0.782 | 0.018 |
| New, taught by AST | 0.964 | 0.781 | 0.873 | 0.802 | 0.017 |
| **New, taught by AST, INT8 (3.4 MB)** | 0.965 | **0.777** | 0.869 | 0.799 | 0.016 |

- The two seeds scored 0.820 and 0.734, so expect several points of luck either way. Both beat the old model.
- 8 of 10 sources improved; `kul` and `kumamoto` stayed level. `cooee` rose from 0.00 to 0.33 and is still the hardest.
- The teacher added about 4 points at 1% false alarms, similar in both seeds. INT8 cost under half a point, so quantization-aware training was not needed.
- It takes about 0.8 ms per one-second clip on this desktop CPU.
- The rule for replacing the old model was fixed in advance: at least 5 points better, at least 7 sources up, at most 10 ms. The old settings are in `config/detector_v1.json`.

### False alarms

Held-out continuous background (3.4 hours), 1% threshold, seed 0. "Drone time in alert" uses held-out drone recordings, mostly made close to the drone.

| Alert rule | False alerts per hour, old | new | Drone time in alert, old | new |
|---|---|---|---|---|
| 1 of 1 | 18.7 | 29.8 | 51% | 87% |
| 2 of 3 | 6.7 | 7.9 | 52% | 89% |
| 3 of 5 (previous rule) | 2.6 | 3.2 | 52% | 89% |
| 4 of 5 | 0.6 | 0.9 | 47% | 85% |

IDMT-Traffic and drone-mounted-microphone speech, never used for training or thresholds, with the shipped models. **Traffic is where the new model is worse:**

| Sound | Wrongly flagged, old | new | Windows |
|---|---|---|---|
| bus | 8.5% | 26.4% | 212 |
| motorcycle | 6.2% | 23.6% | 860 |
| truck | 2.9% | 5.1% | 2,044 |
| car | 1.6% | 2.7% | 15,608 |
| empty road | 1.5% | 4.7% | 16,288 |
| all traffic | 1.8% | 4.4% | 35,012 |
| speech on drone mic, motors off | 0.0% | 0.0% | 295 |

Is it just more trigger-happy? No: with both held to the same traffic false-alarm rate, the new one still catches far more hidden drones (`scripts/traffic_check.py`, seed 0, run after seeing the table above and not used to choose anything):

| Traffic windows wrongly flagged | Drones caught, old | new |
|---|---|---|
| 0.5% | 43% | 68% |
| 1% | 49% | 75% |
| 2% | 53% | 80% |
| 5% | 59% | 84% |

Near a road, recalibrate on site (`--calibrate`) while traffic is passing.

![What fools it](results/what_fools_it.png)

### Distance

![Detection by distance](results/range_curve.png)

| Distance | 0-25 m | 25-50 m | 50-75 m | 75-100 m | 100-150 m | 150-250 m |
|---|---|---|---|---|---|---|
| Old small model | 26% | 13% | 7% | 3% | 2% | 0% |
| New small model | 71% | 64% | 43% | 29% | 16% | 0% |

From 14 Salford flyovers at a documented 15 m/s and 10 m height, with the closest pass located by loudness, so distances are estimates (`scripts/range_curve.py _v2`, seed 0). Salford and its drone models were left out of training here.

### Averaging models and seconds (`scripts/average_small.py`)

**The live detector used this until 2026-12-26** (now see [Running the detector](#running-the-detector))**:** the average of three copies of the small model (`models/drone_cnn_v2`, `_s1`, `_s2`), averaged again over the last 5 seconds, with the threshold set for 3 false alerts per hour on TAU Mobile (`scripts/install_average.py`). The false-alarm and distance results above were measured with one copy and the earlier 3-of-5 rule.

**Three copies of the small model.** The number three and the pass mark (3 points) were fixed in advance. INT8, ten hidden sources:

| | AUC | Pd@1% FA | Pd@5% FA | Pd, frozen threshold | FA, frozen threshold |
|---|---|---|---|---|---|
| One copy (mean of 3 seeds: 0.820, 0.734, 0.773) | 0.966 | 0.776 | 0.863 | 0.793 | 0.015 |
| Average of the 3 copies | 0.971 | 0.813 | 0.885 | 0.825 | 0.015 |

**Alert rule.** Share of drone seconds in alert, at equal false alerts per hour, on 6,000 TAU Mobile clips (10 hours after warm-up) and 8 continuous drone sources, including Salford flyovers within about 100 m:

| False alerts per hour | One copy, single seconds | One copy, 3 of 5 (previous rule) | One copy, mean of 5 | 3 copies, 3 of 5 | 3 copies, mean of 5 (live now) |
|---|---|---|---|---|---|
| 1 | 28% | 54% | 57% | 55% | 60% |
| 3 | 44% | 67% | 67% | 70% | 72% |
| 10 | 60% | 75% | 78% | 78% | 79% |

Averaging 2 seconds did worse than the previous 3-of-5 rule at every level. Choosing the rule on the other folds picked "mean of 5" almost every time.

**A new microphone matters more than either.** At the previous settings, one copy raises about 15 false alerts per hour on these recordings (`scripts/street_check.py`), against 3.2 on the TUT background above. One of the nine recording devices, "c", is flagged 10% of the time and the others 0.1-2.4%. Calibrate on the microphone you will use.

### Training on simulated distance (not used in the live detector)

Some training clips, drone and background, are made to sound far away: air absorption, a ground echo and added outdoor noise (`augment.far_away`). Pass marks were fixed in advance: Salford at 50-100 m up by 10 points, traffic false alarms not up, normal Pd@1% FA down by at most 3 points. **Neither attempt passed.**

| Attempt | Salford 50-100 m, before | after | Normal Pd@1% FA, before | after | Traffic flagged, before | after |
|---|---|---|---|---|---|---|
| 40% distant, noise up to 10 dB louder than the clip, one copy (`scripts/far_test.py`) | 36% | 39% | 0.820 | 0.681 | 4.4% | 2.7% |
| 30% distant, noise never louder, average of 3 (`scripts/far_tune.sh`) | 34% | 40% | 0.813 | 0.778 | 4.2% | 3.5% |

The second setting was chosen from three without scoring Salford. With both models held to 1% false alarms on traffic, it caught 32% at 50-100 m against 20% (95% interval of the change: 5 to 19 points). That was a secondary measure, not the deciding one. Salford's 14 flights have now been used for two tests, so further tuning needs other recordings with known distances.

### Training on real distant drones (not used in the live detector)

About 91 minutes of the DDL set (a DJI Mini 2 and a Phantom 4 Pro at 0-150 m) were added to training, with the same pass marks. DDL has no drone-free audio, and that caused trouble. Averages of 3 copies, Salford at 1% false alarms on the reserved clips:

| Version | Salford 0-50 m | 50-100 m | 100-260 m | Normal Pd@1% FA | Traffic flagged | Verdict |
|---|---|---|---|---|---|---|
| Live recipe | 63% | 34% | 7% | 0.813 | 4.2% | |
| With DDL (`scripts/ddl_test.sh`) | 73% | 82% | 93% | 0.794 | 3.5% | **False pass** |
| Rumble filter only (`scripts/rumble_test.sh`) | 63% | 28% | 9% | 0.803 | 3.8% | Failed on distance |
| Rumble filter and DDL (`scripts/rumble_test.sh`) | 67% | 58% | 55% | 0.772 | 3.8% | Failed on normal clips |

**Why the first result is false.** Detection rose with distance, which a real drone detector should not do. The models had learned that wind rumble means "drone": with everything below 60 Hz removed from the test clips, 50-100 m fell from 82% to 30%, no better than the live recipe (32%). The second experiment therefore removes sound below 60 Hz in training and in use, and adds two pass marks: detection must not rise with distance, and rumble added to drone-free sound must not raise false alarms. The remaining gain with DDL also shrinks as more low sound is removed (at 200 Hz: 17% against 19%), so it is not trusted either.

The filter alone did make the model steadier in wind: loud added rumble raised false alarms from 1.5% to 1.8%, against 1.7% to 3.8% without it. Salford has now been used for four tests. Further work needs recordings with and without a drone from the same microphone and place.

### Training on a quiet drone in a field (not used in the live detector)

Two Western Sydney flights (a DJI Air 3 up to 75 m away) were added to training, this time with drone-free sound from the same microphones and days (`scripts/wsu_test.sh`). Tested on two other flights, with the "2 or 30 seconds" rule and pass marks fixed before scoring:

| | Live recipe | With Air 3 | Needed | |
|---|---|---|---|---|
| Time in alert at 25-75 m | 30% | 54% | at least 40% | Passed |
| False time, held-out field sound (8 minutes) | 0% | 16% | at most 0.5% | **Failed** |
| False time, road traffic | 0.15% | 34% | at most 0.25% | **Failed** |
| Hidden drones, close by | 83% | 77% | at least 80% | **Failed** |
| DDL, 0-50 m | 96% | 96% | at least 93% | Passed |

**The longer range is not real.** With thresholds raised until both versions stay within the traffic and field limits (`scripts/wsu_equal.py`), the gain is gone and other drones suffer:

| At similar false alarms | Live recipe | With Air 3 |
|---|---|---|
| November / October flight, 25-75 m | 12% / 47% | 12% / 46% |
| DDL, all distances | 51% | 40% |
| Hidden drones, close by | 83% | 72% |

The likely reason is that beyond 50 m this drone is about as loud as the field, so many "drone" clips are mostly background. That was not tested separately. Adding real distant clips has now failed twice, so a better or directional microphone, or several spread over the area, looks more promising than more training of this kind.

### Live detector on the Berne flights

Eight flights with GPS distances, never used for training or tuning (`scripts/berne_test.py`). Share of time in alert at the live threshold:

| | 0-50 m | 50-100 m | 100-150 m | beyond 150 m |
|---|---|---|---|---|
| Every second scored | 84% | 50% | 31% | 0% |
| As the live program runs | 80% | 38% | 20% | 0% |

This table is for the previous live version (5-second mean). The current one, run as the live program does (`scripts/berne_live.py`), scores 89% / 62% / 42% / 2%, counted from the moment an alert is possible.

These recordings are very quiet, and the live program does not score seconds below -80 dBFS: 16-bit rounding there turns plain background into false alerts (`scripts/quiet_check.py`). Set the microphone level well above that.

## Running the detector

```bash
uv run python -m ml_project.live --file recording.wav   # replay a recording
uv run python -m ml_project.live --mic                  # listen live
uv run python -m ml_project.live --mic --calibrate      # reset the threshold for your room and microphone
uv run python scripts/field_range.py flight.wav distances.csv   # your own distance test
```

**The default setting is "2 or 30 seconds"** (since 2026-12-26, `scripts/install_2or30.py`). Three two-second models are averaged, and an alert is raised if the mean of the last 2 or the last 30 scores is over its own threshold. The previous default, the mean of 5 seconds on one-second models, is kept in `config/detector_v3.json`. Both raise 1.8 false alerts per hour on city sound from nine devices. The results above were measured with the previous one unless stated.

| | Previous (5 s) | Default (2 or 30 s) |
|---|---|---|
| DDL drones arriving within 25 m, caught in 2 s / 3 s | 8% / 87% | 94% / 94% |
| DDL, time in alert at 50-100 m, never closer in the last 30 s | 33% | 51% |
| Western Sydney (DJI Air 3), 0-25 / 25-50 / 50-75 m | 69% / 23% / 8% | 74% / 31% / 15% |
| Western Sydney, 15 minutes of field sound without a drone | no false alert | no false alert |
| DJI Flip set's field background, time in false alert | 0.35% | 1.9% |

DDL also helped choose this rule. An alert stays on for about 17 seconds after a near drone has gone. The Air 3 is about as loud as the field itself beyond 50 m (`scripts/field_check.py`), so little can be heard further out with one ordinary microphone. Calibrate with at least 30 minutes of your own background.

Model, threshold and alert rule are in `config/detector.json`. The live detector has been checked on recordings only, not yet with a real microphone.

### Direction of the drone (needs several microphones)

With 3 or more microphones on one device, the live program also shows where the drone is during an alert. It lines up the sound waves of all microphones and picks the direction where they agree best (`src/ml_project/direction.py`). At 15 cm spacing the time differences are under half a millisecond, so they come from the sound itself, not from the once-a-second detections.

```bash
uv run python -m ml_project.live --mic --array config/array_example.json
```

Put your own microphone positions in that file. Angles are degrees clockwise from the array's forward direction, or from north if `heading` is set. Separate USB microphones do not work, because their clocks drift apart.

Tested on the Berne flights against GPS (`scripts/direction_test.py`), with 4 microphones about 15 cm apart. Settings come from 3 flights, results from the 5 others, for seconds in alert:

| Horizontal distance | Median error | Within 15° | Within 30° | Seconds |
|---|---|---|---|---|
| 10-25 m | 5° | 80% | 98% | 608 |
| 25-50 m | 5° | 96% | 99.7% | 877 |
| 50-100 m | 3° | 91% | 94% | 587 |
| 100-150 m | 6° | 58% | 63% | 161 |

All 8 microphones did no better overall (88% within 15° for both).

- **Corrections to the dataset:** the array was turned about 150° from the stated north, and channels 6 and 7 are swapped against the published positions. Both were worked out on the 3 setup flights, but the swap was found after a first run, so the 5 test flights were scored twice.
- **Limits:** it gives a direction, not a distance or position, and points at the loudest sound around, drone or not. The height angle has not been checked and is not shown. The example's flat square and other sizes have been tested only on simulated sound or not at all.

## Rerunning everything

```bash
uv run python scripts/download_data.py        # DREGON/SPCup files must be downloaded by hand
uv run python scripts/extract_kumamotech.py
uv run python scripts/check_esc_duplicates.py
uv run python scripts/check_mixed.py
uv run python scripts/check_buried.py
uv run python scripts/baseline_dad.py
uv run python -m ml_project.pool
uv run python scripts/run_ladder.py           # GPU, about 45 minutes on an RTX 5070
uv run python scripts/distill_and_export.py   # GPU
uv run python scripts/range_curve.py
uv run python scripts/false_alarms.py
uv run python scripts/tune.py                 # GPU, long
uv run python -m ml_project.extra              # the two extra datasets
uv run python scripts/run_extra.py            # GPU, long; needs tune.py's results
uv run python -m ml_project.noise             # the everyday noises
uv run python scripts/run_extra.py noise      # GPU, about 70 minutes
uv run --with h5py python scripts/convert_yamnet.py
uv run python scripts/improve_small.py        # GPU, several hours; trains and installs the new small model
uv run python scripts/range_curve.py _v2
uv run python scripts/false_alarms.py _v2
uv run python scripts/traffic_check.py
uv run python scripts/average_small.py        # GPU, about 40 minutes
uv run python scripts/street_check.py
uv run python scripts/make_charts.py
```

Start long jobs through `scripts/safe_run.sh`, so that running out of memory ends only the job and not tmux:

```bash
scripts/safe_run.sh uv run --no-sync python scripts/two_seconds_full.py
```

## Limitations

- Ten drone sources is few, and results swing widely between them. One hard source moves the average by several points.
- Most drone clips were recorded close to the drone. In the flyover test the small model catches under half of the seconds beyond 50 m and none beyond 150 m.
- Buses and motorcycles set off about a quarter of their one-second windows. Insects, washing machines, engines and chainsaws are the next worst.
- The shipped model trains on all ten sources plus the new drones, so its own accuracy on a new drone can only be estimated from the held-out tests above.
- The threshold does not carry over reliably to a new microphone (see "Averaging models and seconds").
- Not done: a real microphone demo, Raspberry Pi timing, and a field flight.

## Data, licences and credits

This is an **educational, non-commercial** project. Do not use the data, or models trained on it, commercially or for security or defence purposes.

| Source | Use | Licence |
|---|---|---|
| [DroneAudioDataset](https://github.com/saraalemadi/DroneAudioDataset), Al-Emadi et al., IWCMC 2019 | drone + background | Educational / non-commercial academic use only; no military, defence, security or commercial use |
| [ESC-50](https://github.com/karolpiczak/ESC-50), Piczak 2015 | background | CC BY-NC 3.0 |
| [DroneNoise Database](https://salford.figshare.com/articles/dataset/DroneNoise_Database/22133411), Ramos-Romero et al. | drone | CC BY 4.0 |
| [Drone fault dataset](https://doi.org/10.5281/zenodo.7779574), Yi et al. 2023 | drone | CC BY 4.0 |
| [TUT Acoustic Scenes 2017](https://doi.org/10.5281/zenodo.1040168), Mesaros et al. | background | Non-commercial |
| [DDL](https://zenodo.org/records/6459183) | extra drones, experiments only | CC BY 4.0 |
| [Western Sydney UAV localization set](https://research-data.westernsydney.edu.au/published/1f8cceb0801b11f189a547c836cf5bee/), Rodríguez et al. 2026 | drone + field background with GPS | CC BY-SA 4.0 |
| [Berne flights](https://zenodo.org/records/17525811), Fraunhofer IDMT 2025 | distance and direction tests only | CC BY 4.0 |
| [IDMT-Traffic](https://doi.org/10.5281/zenodo.7551553) | background | CC BY-NC-ND 4.0 |
| [UAV and speech signals](https://zenodo.org/records/15190811), Mięsikowska 2023 | extra drones (speech clips not used) | CC BY 4.0 |
| [16-channel small-drone dataset](https://zenodo.org/records/23613504), Wang et al. 2026 | extra drone + background | CC BY 4.0 |
| [FSD50K](https://zenodo.org/records/4060432), Fonseca et al. 2022 | background for training | Creative Commons, set per clip |
| [TAU Urban Acoustic Scenes 2020 Mobile](https://zenodo.org/records/3819968), Heittola et al. | background for training | Non-commercial |
| [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet), Google | pretrained small model | Apache 2.0 |

The code here was written for this project using librosa, scikit-learn, PyTorch and Transformers. The blade-pass method and synthetic data come from the primer, the augmentation recipe from Reuter et al. (arXiv 2605.31329), and the comparison protocol from [EchoHawk](https://github.com/shulm/echohawk) (MIT, arXiv 2606.29589).
