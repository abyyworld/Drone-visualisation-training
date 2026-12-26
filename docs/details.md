# Drone Inspection: the long version

The short page is the [README](../README.md).

Analysis of wind turbines, solar panels, crowds and wildfires, from drone photographs or
video.
Static site, no server, hosted on GitHub Pages, and installable on a tablet as an app with an
icon.

### [⬇ Latest build (.apk)](https://github.com/abyyworld/Drone-visualisation-training/releases/latest/download/drone-inspection.apk) · [⬇ Previous build (.apk)](https://github.com/abyyworld/Drone-visualisation-training/releases/download/old/drone-inspection-old.apk)

**Or open it in a browser:** https://abyyworld.github.io/Drone-visualisation-training/

Two builds, on purpose, and both links are permanent.

**Latest** is the newest build, rebuilt when the app changes. It carries every fix but the newest
of them have not been flown.

**Previous** is an earlier build kept deliberately, because a change that measures better
does not always fly better and the older one is worth being able to go back to. It installs
BESIDE the latest rather than over it - a second icon, **Drone Inspection OLD**, in red -
so both can be on the controller at once and compared on the same flight. The only things
changed from that commit are its application id, its name and its icon colour, which is what
Android needs to treat it as a separate app; the code is exactly what it was.

**As .zip instead**, for anything between here and the controller that refuses a .apk -
a proxy, a mail attachment, a browser's download filter. Same files, plus a note saying
which is which:
[latest](https://github.com/abyyworld/Drone-visualisation-training/releases/download/latest/drone-inspection.zip) ·
[previous](https://github.com/abyyworld/Drone-visualisation-training/releases/download/old/drone-inspection-old.zip)

Copy the file to the tablet, open it with the file manager, and allow installs from that
source when Android asks. Full instructions, and the reasons to prefer one route over the
other, are in [`INSTALL-tablet.md`](INSTALL-tablet.md).

## Three engines

| | On device | Trained defect models | Provider API |
|---|---|---|---|
| Where it runs | This device: a detector plus a computed flame scan | This device, ONNX Runtime Web | Anthropic, Google or OpenAI |
| Ready now | **Yes** | **Crowd and wildfire.** Solar runs in the web version but has not been tested. No turbine model | With a key |
| Cost | Nothing | Nothing | Per image |
| Offline | Android app: yes. Browser: no | Android app: yes. Browser: no | No |
| Images leave the device | Never | Never | Yes |
| Speed | Tablet: up to 5 looks a second, real speed not measured | Not measured on a tablet | One every few seconds |
| **Tracks across frames** | **Yes** | Possible | No, and never will |
| Finds | people, and vehicles in the browser, plus flame and smoke regions | its trained classes | anything it can describe |
| Cannot find | cracks, corrosion, soiling | anything outside its classes | - |

None of the trained models here were trained here. People, fire and solar panel defects have
all been done already by somebody else and published, so
[`.github/workflows/model.yml`](../.github/workflows/model.yml) searches for the weights,
fetches them and converts them on a runner, which can reach the hosts this project's own
environment cannot. Blade damage is the one subject that search comes back empty on, so it is
the one subject still needing a key.

**On device** is the default because it is free and needs no key.
It is two engines at once, and the detector half is not the same model in both places.

On the tablet it is YOLO finetuned on **VisDrone**, which is aerial footage full of people a
few pixels tall seen from overhead. That is this job rather than an approximation of it, and
somebody else had already done the work and published the weights. 9.4 MB, 640 px, plain
float, driven through LiteRT.

Both of those numbers used to be smaller and both were making it worse. int8 puts a hard lid
on every score the model can produce, 0.5045 against the float export's 0.8984, and lands
box coordinates on a grid 21 real pixels wide; the top third of the sensitivity slider
selected nothing at all and did it silently. And 320 was chosen so that a sixth of the frame
arrived roughly one to one, which meant looking at one sixth of the frame per cycle and
leaving everyone else as a guess until their tile came round. The same weights at 640,
looking at half the frame twice a cycle, reach 49% of the people in a crowd where the old
shape reached 36%, at the same milliseconds and the same megabytes.

Ultralytics releases these weights under **AGPL-3.0**. This project has no licence of its
own yet. See
[`web/models/PERSON-640.md`](../web/models/PERSON-640.md) for the method and the numbers, and
`tools/fly.py` with `tools/score_flight.mjs` to re-run them.

In the browser the live view still runs a COCO-trained EfficientDet-Lite2 through MediaPipe,
which finds people and vehicles at ground level and loses people from altitude. See
[`web/models/DETECTOR.md`](../web/models/DETECTOR.md). The **Crowd** inspection type in the
analysis screen also runs the aerial model. From reading the code, the two sets of boxes are
added together there, so one person can appear twice. That has not been checked on a picture.

Flame and smoke: on the tablet, a trained model looks for them. A simpler scan that needs no
model runs only if that model did not load.

The model took two attempts. The first returned the same score for black, white, noise, a
flame-coloured block, sixty real drone photographs and fifty frames of the demo clip alike:
it could not mark fire because it could not mark anything, and every check the conversion
workflow made passed it. [`tools/model_liveness.py`](../tools/model_liveness.py) now stands
between that and shipping, and the workflow keeps trying candidates until one gets past it.
The person, fire and solar models are YOLO. The browser's live view uses EfficientDet-Lite2,
which is Apache-2.0.

**Recall on real fire is measured now, and it is not good.** Scored on a runner against 120
published pictures with fire in them and 150 real drone frames with none, at the 640 the
model now runs at ([`metrics-wildfire.txt`](metrics-wildfire.txt)). That test ran on a computer, not a tablet:

| confidence | found, of 120 fires | marked, of 150 drone frames |
|---|---|---|
| 0.15 | 79 | 17 |
| 0.20 | 72 | 11 |
| **0.25** | **66** | **9** |
| 0.35 | 55 | 5 |
| 0.50 | 40 | 4 |

It misses about half of them, and it does mark clear ground: roughly one fire-free frame in
seventeen at the threshold it ships at. At 320 there was a threshold with no false alarms at
all and that is why 0.15 used to be the number here; at 640 no such threshold exists, so
0.25 is a judgement written down rather than a knee in a curve. 0.15 finds 79 and marks 17,
about one frame in nine, which is where an operator stops reading the boxes at all.

Two things that number is not. It is not coverage: a frame with nothing marked has not been
cleared of anything. And it is not aerial. The pictures are ground level, because the sets
that would match how this flies (FLAME, FLAME2) are behind an IEEE DataPort account no
machine here can reach.

There is a newer test on video ([`metrics-fire-video.txt`](metrics-fire-video.txt)). On 9
clips of real fire the model marked 249 of 301 frames. It also marked 18 of 118 frames from
clips labelled as having no fire. None of it was real fire filmed from a drone.

On the computer-made clip in `demo/assets` (not real fire), the web version's model marked
the flame in 205 of the 424 frames that have it (216 in one earlier run), first at 7.76 s when the flame starts at
3.04 s, and never marked the smoke. The numbers are in
[`media/fire_detection.json`](../media/fire_detection.json) and
[`scripts/make_fire_detection.py`](../scripts/make_fire_detection.py) rebuilds them.

The computed scan is now the fallback rather than a second opinion, and that is measured
too. On five real VisDrone flights with nothing burning in any of them it marked 113 of 213
frames, three of the five sequences at confidence 1.00, against the model's 9 frames in 150
on the same family of footage: a drone is always moving, so every patch changes between
looks whatever is in it, and that is exactly what the scan reads as fire. The tablet runs it
only when no fire model loaded. The browser's live view still runs it alone, because the
engine there has no fire class at all.

How it works, for where it does run. Colour finds the candidates; time decides. Fire burns in place and
churns inside its own outline, so the flame fraction of a patch changes on nearly every
frame, while a red van crossing the shot changes it further but only twice and holds
perfectly still in between. The test is how often a patch changes, not how far, which is
what keeps a sunset, a tiled roof and a parked red car out of the results. What it produces
is a region to look at, not a verdict, and a single photograph carries no motion at all, so
a still is capped at 0.60 confidence and says why. See
[`web/js/firescan.js`](../web/js/firescan.js).

## Live tracking

**Start camera** on the site. Real time, on the device, no key: each person or vehicle gets a
number that tries to follow it, trails behind it and survives a frame the detector missed.
The total is a rough guess and can be too high or too low: on 5 real drone clips with 314
people, the tablet's person model, run on a computer, found 208 and gave out 494 numbers
([`metrics-video.txt`](metrics-video.txt)). Record and it saves the video with the boxes on it.

The browser's live view does not use the trained fire model. For fire it runs only the colour
scan. The trained model runs on photos and videos you upload, with **Inspection type** set to
**Wildfire**.

### What a flight leaves behind

Press record and it saves three kinds of file, all named after the same timestamp. On Android
10 or newer they are in the app's own Movies folder, and uninstalling the app deletes them. On
older Android, if you allowed storage access, they are in a folder called `DroneInspection` at
the top of the tablet's storage.

| | |
|---|---|
| `flight-<time>.mp4` | the video, with the boxes drawn into it |
| `flight-<time>.csv` | one row per detection: seconds in, how many were in view, how many different people had been seen by then. The last line is the total. |
| `flight-<time>-<n>-people.jpg` | a still with its boxes, saved as the total passes each ten, up to twenty of them |

The two numbers in the table are different questions and it keeps them apart: a running
total that goes down is nonsense, and an in-view count that only ever climbs is a lie. The
stills are capped because a busy square would otherwise write a full-resolution photograph
every few seconds for the whole flight.

Nothing here can interrupt a flight. A log that will not open is reported once and the
recording carries on, because losing the numbers is a nuisance and losing the footage is the
flight.

Detection and drawing are decoupled - drawing runs every animation frame so boxes move with
the video, detection runs as fast as the device manages, and the tracker coasts between.
Nothing queues behind itself, so a slow device degrades instead of spiralling.

**People are counted on every subject**, not just crowd - someone at the base of a turbine
or near a fire is the most important thing in the frame. A model that reports people answers
for them itself; one that does not, such as a defect model on a turbine blade, has no idea
what a person is, so the count comes from the on-device detector instead. Either way one
frame gets one answer rather than two that can disagree. It appears as a footnote on each card, under the
batch summary, in the JSON export and in the PDF.

**People count** is a toggle on the live view. Two numbers: how many are in view now, and how
many numbers have been given out since the camera opened. Both are rough. People who are small,
distant, overlapping or turned away are missed, some people are counted twice, and some things
that are not people are counted too.

**Trails** are a toggle too, and off by default.

`web/js/track.js` is IoU association with a centre-distance fallback and a short memory. The
fallback is what makes it survive a person walking: detection runs a few times a second, so
between two looks someone can move most of their own width and the boxes then do not overlap
at all. IoU alone lost them and issued a new number, which is what "person #1, then #2, then
#3" looked like from the outside.

Not SORT, which is GPL-3.0 and not something to inherit by accident.

An API cannot do any of this at any price: one round trip takes seconds, so there is nothing
to associate between frames. That is the difference between watching something and
describing a photograph of it.

The browser cannot open RTSP, so this is the tablet's or laptop's own camera. The drone's
own feed is RTSP and is handled natively by the Android app's camera screen.

Pick one in the app. The header badge stops claiming local processing the moment an API engine
is selected, because that claim would then be false. The key is held in the tab, never written
to disk, and sent only to the provider chosen.

For batch work and for building training data, `tools/vlm_inspect.py` does the same thing on
the command line with the same prompt (`web/prompts/inspection.json`, read by both, so the
page and the tool cannot grade the same photograph differently).

## Video

Drop an MP4 or WebM clip. It is sampled, scored for sharpness by Laplacian variance,
deduplicated by difference hash, and reduced to a couple of dozen distinct in-focus frames.
Five minutes at 25fps is 7,500 frames and most of them are the same photograph.

It selects for coverage, not for interest: a defect visible in exactly one blurred frame can
be dropped. Upload a still of anything suspicious.

## On the tablet

[`INSTALL-tablet.md`](INSTALL-tablet.md). Two routes:

- **From the browser.** Add to home screen. Updates itself, needs a current Chrome and a
  connection.
- **APK.** The Analyse screen is the same as the website. The Camera screen, which shows the
  drone's video, is only in the Android app. Download it from the
  [releases](https://github.com/abyyworld/Drone-visualisation-training/releases/latest/download/drone-inspection.apk).
  Take this one when the tablet has no Play Store, no install option, or may never see WiFi.

The Android app has its models inside it and is built to work with no signal. That has not been
tested in flight mode. The browser version needs internet. The API engines cannot work offline,
and the app says so rather than queueing work that will never send.

## Why the trained model is not the default

`archive/turbine-v2/` holds the previous detector. It scored mAP50 0.759 on a split with zero
near-duplicate leakage and 0.5% false positives across 400 healthy blades, and then reported
"no defects" on a photograph of a turbine with a blade severed in half. Both facts are true,
and the second is the one that matters.

Three things caused it, and a replacement dataset has to fix all three:

**The class list did not contain the failure.** `corrosion`, `crack`, `surface_peeling`. A
severed blade is none of them, so a perfect model with those classes still outputs nothing.

**Every defect example was a close-up.** Blade surface at arm's length. A whole turbine across
a field is a different scale entirely, and detectors do not bridge that gap.

**The negatives were the wrong domain.** The "nothing here" examples were wide aerial shots, so
wide framing is precisely what the model learned means *no defect*. That was the framing of the
photograph it failed on. `tools/rebuild_turbine.py` printed this caveat on every run.

## The plan: get back to a trained model, with the right data

The API is not the destination. It is what makes the destination reachable.

Every inspection writes a label sidecar. `tools/vlm_to_yolo.py` turns a pile of those into a
YOLO dataset - split by whole inspection so validation is not a memorisation test, reviewed
sidecars only, refusing to run on a label with no place in the class table rather than
guessing one.

That dataset is made of the operator's own photographs, at the operator's own framing, from
the operator's own drone. It is the one thing the failed model never had. When it reaches the
size below, train on it and the API becomes optional.

From the app: analyse a batch, then **Save as training data**. That downloads a zip laid
out exactly as an inspection, so it drops straight into `inspections/`.

From the command line, for a folder of photographs:

```bash
python3 tools/vlm_inspect.py photos/ --provider anthropic --domain turbine
```

Either way, the rest is the same:

```bash
# review the annotated copies, correct the sidecars, set "reviewed": true in each
python3 tools/vlm_to_yolo.py inspections/ --dry-run          # how much is there
python3 tools/vlm_to_yolo.py inspections/ --out datasets/turbine_field
python3 tools/audit_dataset.py datasets/turbine_field
```

## What a replacement dataset needs

- **A class list covering the damage that matters**, structural failure included. Decided
  before collection, not after.
- **Negatives from the same domain as the positives** - healthy blade, same range, same camera,
  same framing. This is the single biggest fix.
- **Range coverage matching the capture hardware**, so the training distribution and the
  deployment distribution are the same one.
- **Out-of-domain images in the test set.** A benchmark that cannot fail measures nothing. Every
  metric quoted above was computed inside the domain the data defined, which is why none of them
  predicted the failure.

## Pipeline

```
new dataset  ->  tools/rebuild_turbine.py   group-aware split, polygons to boxes, negatives
             ->  tools/audit_dataset.py     7 structural checks; do not train on a failure
             ->  tools/train_turbine.py     config lives here, not in the notebook
             ->  tools/evaluate.py          per-class AP, not aggregate mAP
             ->  tools/false_positive_check.py   boxes drawn on healthy frames
             ->  tools/export_onnx.py       ONNX + int8, into web/models/
             ->  tools/publish_results.py   commits the model and its metrics
```

Run it on Kaggle with `training/turbine/turbine_kaggle.ipynb` - **Save Version → Save & Run
All (Commit)**, never a Draft Session. All hyperparameters live in `tools/train_turbine.py`,
which the notebook clones fresh each run, so a stale notebook cannot produce a stale model.

Before the first run, set `CLASS_REMAP` and `V2_NAMES` in `tools/rebuild_turbine.py` from the
new `data.yaml`. Both are empty and the script refuses to run until they are filled: they
encoded the old dataset's class indices, and reusing them would relabel every box.

### The audit

`tools/audit_dataset.py` checks for source-family shortcuts, cross-split leakage,
near-duplicate frames, class-imbalanced box scales, thin test classes, mixed label formats and
duplicate files. It failed 6 of 7 on the original export and passed 7 of 7 after the rebuild.
Run it on anything new before spending GPU time.

## Web app

`web/` is static, no build step. `web/models/manifest.json` is the deploy switch: drop an
`.onnx` beside it, set `labels` and `severityWeights`, and the app picks it up. A missing model
is reported as unavailable rather than failing silently.

```bash
npm run serve          # http://localhost:8080
npm test               # browser checks + the provider adapters (needs playwright)
npm run test:vlm       # provider adapters only, no browser, no network
python3 -m pytest tests/                # Python tests
python3 tests/test_export_contract.py   # proves the JS decoder matches Ultralytics
```

The turbine model and the model that sorts photos by subject are not built.
