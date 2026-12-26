# Drone Inspection

An app that finds people, fire and smoke in drone video, with a rough tally of the people.

[![A computer-made view from above of a forest with a small fire and a long grey smoke plume. A box labelled fire appears on the flame, disappears and comes back. The smoke is never marked.](media/fire_detection.webp)](media/fire_detection.mp4)

That clip is computer-made, not real fire. The detection is real: the web version's own fire model marked the flame in about half of the frames that have it (205 of 424), and never marked the smoke.

## What it found on real pictures

These tests ran on a computer, not on a tablet.

- **People.** On five real drone clips with 314 people, it found 208.
- **Fire and smoke.** On 120 pictures with fire or smoke, it marked 66. On 150 drone pictures with no fire, it wrongly marked 9. The fire pictures were not taken from drones.

## Run it

**Android tablet or drone controller:** [download the app](https://github.com/abyyworld/Drone-visualisation-training/releases/latest/download/drone-inspection.apk) (117 MB, Android 7 or newer). Open it on the tablet and allow the install when Android asks. If you already have an older version, copy your flights off the tablet and uninstall it first: uninstalling can delete them. Then:

1. Tap **Camera**, then **Settings**.
2. Type in your controller's video address.
3. Pick the subject `crowd` (people) or `wildfire` (people, flame and smoke), and tap **Save**.

Tap **Record** to save the video with the boxes on it, plus a table of the counts. Without an API key the bar says `no API key, so nothing is being analysed`. That is about the paid services only: the app still looks on the tablet.

**Browser:** [open the web version](https://abyyworld.github.io/Drone-visualisation-training/). It uses your device's own camera, or photos and videos you choose. It cannot show live video from the drone, and it needs internet. To run the fire model, set **Inspection type** to **Wildfire** and add a file. The live camera view does not use that model.

**From the code:** `npm run serve`, then open http://localhost:8080

## What is real

- **No internet.** The Android app has its models inside it, so finding people and fire is built to need no connection. Not tested in flight mode.
- **Other people's models.** The person, fire and solar models were trained by other people. This project is the app around them.

## What isn't

- The clips in the `demo` folder are computer-made.
- The people total is a rough guess. On those five clips it gave out 494 numbers for 314 people, because it counted some people twice and some things that were not people.

## What doesn't work yet

- **Wind turbine damage.** There is no working model. An older one missed a blade that had snapped in half.
- **Solar panels.** A model is in the web version, but its accuracy has not been tested here.
- **Fire seen from a drone.** Not tested on real footage.
- **Speed on a tablet.** Not measured. The app looks at most five times a second.

If nothing is marked, that does not mean nothing is there. Do not use this for safety decisions.

You can also send photos to Anthropic, Google or OpenAI with your own key. That costs money and sends the photos to them.

## More

[The long version](docs/details.md): how it works, how it was measured, earlier builds.

## Credits and licence

This project has no licence yet. The person and fire models are AGPL-3.0; where they come from is in [PERSON-640.md](web/models/PERSON-640.md) and [WILDFIRE-640.md](web/models/WILDFIRE-640.md). The browser's live detector is EfficientDet-Lite2, Apache-2.0 ([DETECTOR.md](web/models/DETECTOR.md)).
