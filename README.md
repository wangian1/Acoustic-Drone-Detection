# Acoustic drone detection

Listens to a microphone and raises an alert when it hears a drone. With several microphones on one device, it also shows the drone's direction.

This is an educational project. It has been tested on recordings only, not yet with a live microphone outdoors.

## The current model

| | |
|---|---|
| Model | 3 small neural networks (YAMNet), scores averaged |
| Size | 10 MB in total |
| Speed | About 5 ms per check on a desktop CPU, no GPU needed |
| Input | The last 2 seconds of 16 kHz audio, checked every second |
| Alert | When the average score of the last 2 **or** the last 30 seconds is high enough |

The 2-second average catches nearby drones quickly. The 30-second average picks up fainter, more distant ones.

## How it works

The model never works on the raw sound. It looks at a picture of it, called a **spectrogram**: time runs left to right, pitch runs bottom to top, and darker means louder.

![What the model sees: a drone nearby, the same drone far away, and birdsong](results/spectrogram.png)

1. **Draw the picture.** Every second, the last 2 seconds of sound are turned into a spectrogram with 64 pitch bands. The volume is evened out first, so being loud is not a clue by itself.
2. **Look for patterns.** Spinning propellers hum at a steady pitch, with overtones above it, which shows up as level lines stacked on top of each other. Birds, voices and passing cars usually leave marks that move or change. Nobody programmed these rules: the networks learned from examples what separates drones from other sounds.
3. **Score it.** Each of the 3 networks gives a score, and the three are averaged. High means "sounds like a drone".
4. **Decide.** The alert depends on the average over several seconds, so one odd sound is less likely to set it off.

This is also why distance is hard. Far away, the lines fade into the background noise, as in the middle picture, and there is little left to recognise.

<sub>Examples picked for clarity. Drone: Berne flights, Fraunhofer IDMT (CC BY 4.0). Birds: soundbytez, freesound.org (CC BY), via ESC-50.</sub>

## Results

**Accuracy: about 90% for drones within 50 m** (likely range 86-93%), on about 24 hours of recordings the model was never trained on. It is the average of two scores, so long quiet stretches cannot inflate it:

| Drone within | Detection: alert on while a drone is there | Quiet: no alert while there is none | Accuracy |
|---|---|---|---|
| 50 m | 79% | 99.6% | **90%** |
| 100 m | 60% | 99.6% | 80% |
| 150 m | 55% | 99.6% | 77% |

It varies a lot between drones: within 50 m, detection was 98% on the DDL recordings, 89% on Berne and 51% for a quiet DJI Air 3 (Western Sydney). The range above does not cover new kinds of drones. Each set counts equally; the drone-free sound is traffic, a field and everyday noises (`scripts/live_accuracy.py`).

**Detection by distance:** share of the time a drone was flying that the alert was on. None of these recordings were used to train the model.

| Recordings | 0-50 m | 50-100 m | 100-150 m |
|---|---|---|---|
| Berne: 8 flights, DJI Phantom 4 and Mavic among others | 89% | 62% | 42% |
| DDL: DJI Mini 2 and Phantom 4 Pro | 97% | 51% | 9% |

A quieter drone is much harder to hear, so this test uses shorter distances:

| Recordings | 0-25 m | 25-50 m | 50-75 m |
|---|---|---|---|
| Western Sydney: 4 flights in a field, DJI Air 3 | 74% | 31% | 15% |

**Other measures**

| | |
|---|---|
| Drones arriving within 25 m (DDL) | 94% caught within 2 seconds |
| Unfamiliar drones, mostly close by | Alert on 83% of the time, averaged over 8 sources left out of training |
| False alerts, city sound | 1.8 per hour (22 hours, 9 recording devices) |
| False alerts, road traffic | 1.2 per hour |
| False alerts, everyday sounds, mostly ones likely to fool it | 4.2 per hour |
| Direction, 4 microphones about 15 cm apart | Typically 4° off; within 15° for 88% of the seconds in alert |

How far to trust these:

- The alert thresholds were set on the same city sound, and DDL helped choose the alert rule, so those numbers may be slightly optimistic.
- An alert stays on for about 17 seconds after a near drone leaves, which raises the figures at longer distances somewhat.
- The Phantom 4 may resemble drones the model was trained on.
- Results vary a lot between drones and microphones. Calibrate on your own microphone before relying on the alerts.

## How it was made

1. **Data.** Public recordings of drones from ten sources, 17 further drone models, and background sound such as streets, weather and animals.
2. **Starting point.** YAMNet, a small Google network that already recognises 521 everyday sounds, retrained to give one drone score.
3. **Learning from a bigger model.** Three large audio models (AST) were trained first, and the small ones learned to copy their judgement.
4. **Variety.** Training clips were altered with added noise, different microphone responses and pitch changes, so the model copes with new places and drones.
5. **Shrinking.** The networks were compressed to a quarter of their size (INT8), with almost no loss in accuracy.
6. **Honest testing.** Whole drone sources were hidden during training. Random splits looked far better (93% against 2% for the first simple model) because the test then contains drones, and even recordings, the model has already heard.

Every experiment, including the ones that failed, is in the [development log](DEVELOPMENT_LOG.md).

## Running it

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv run python -m ml_project.live --file recording.wav    # check a recording
uv run python -m ml_project.live --mic                   # listen live
uv run python -m ml_project.live --mic --calibrate       # set the threshold for your microphone
uv run python -m ml_project.live --mic --array config/array_example.json   # also show direction
```

Direction needs at least 3 microphones on one device; put their positions in the array file. Settings are in `config/detector.json`.

### With the microphone box

A box with four microphones and an ESP32 plugs into a laptop by USB. The laptop shows the alert and a compass with the drone's direction: see [laptop/README.md](laptop/README.md). This has been tested with recordings only, not yet with the real box.

## Data and licences

Educational, non-commercial use only. Some of the training data forbids commercial, security and defence use, and that applies to the models too. All sources are credited in the [development log](DEVELOPMENT_LOG.md#data-licences-and-credits).
