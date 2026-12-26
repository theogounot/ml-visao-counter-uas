# Counter-UAS: 5-Minute Conference Presentation Script

- **Duration:** just under 5:00 (incl. 0.45 s scene transitions + side-by-side bird/drone footage and thermal/4K demos)
- **TTS Model:** Kokoro-82M (`kokoro-onnx`, voice `am_michael`, speed `1.05`)
- **Format:** 1920x1080 @ 30 fps (H.264 + AAC)
- **Source of every number:** `experiments/results/*.csv` and `docs/video/clips/clips_summary.json`

---

### Scene 1 — Title & Problem Statement
**[Visual: Tactical optical reticle with drone and bird targets + 4 headline metrics]**

Small, low-flying drones are a growing risk for airports, power grids, and public events. Radar can mistake them for birds, and radio sensors cannot see drones that do not transmit. We built Counter-UAS: a passive camera system that detects drones, tracks them, and estimates where they may go next, in daylight and thermal video.

### Scene 2 — How the System Works
**[Visual: Animated 6-layer pipeline with stage descriptions, course links, datasets, and hardware]**

Our pipeline connects six layers inspired by our machine learning course. First, it identifies daylight or thermal video, with an optional denoiser. Modern detectors then locate small targets, with Adaptive SAHI for 4K images. BoT-SORT tracks objects across frames, LiFT-Track predicts possible future paths, and virtual geofences score intrusion risk on a tactical display.

### Scene 3 — Clean Data & Honest Splits
**[Visual: val/test near-duplicate bars, external DUT score before/after re-splitting, and DINOv2 Drone vs. Bird manifold]**

Good models start with honest data. We merged four public datasets and audited the drone and bird benchmark with DINOv2 embeddings. There, 93 percent of validation and test images shared near-duplicate groups, and most bird labels had the wrong class. We repaired the labels and split again by group. On an unseen drone dataset, the new split doubled the score, from 12 to 25 percent. That is still low, and the training mix also changed, so we do not credit duplicate removal alone.

### Scene 4 — Spotting Tiny Drones Quickly
**[Visual: Detector comparison bars + 4K full-frame vs. SAHI Pareto figure]**

Across nearly 24 thousand test images, all detectors landed between 94 and 95 percent mean average precision. YOLO26 runs at 76 frames per second on a laptop GPU, counting the detector alone. For 4K images, Adaptive SAHI slices the full image only every fifth frame. It is 1.7 times faster than slicing every frame, with 45 percent fewer false alarms. Still, a single full-frame pass at 1280 pixels was faster and more accurate in our test.

### Scene 5 — Telling Drones Apart from Birds
**[Visual: 3 real HUD frames (crows labelled bird, seagull not detected, drone alert) + false alarm bars at matched resolution]**

The biggest headache in real surveillance is birds. A detector trained without birds called 63 of them drones. Adding bird images cut that to one, and adding small synthetic birds and empty backgrounds cut it to zero, out of about 3,800. On real drone videos, that recipe gave 25 percent fewer false alarms than raw bird data at the same resolution. But the drone-only model was still slightly quieter, so learning birds has a cost.

### Scene 6 — Thermal Vision & Noise Cleanup
**[Visual: Daylight-to-thermal adaptation (22% -> 92%) + synthetic noise recovery (Rectified Flow vs. U-Net)]**

A daylight detector drops to 22 percent on thermal video, but fine-tuning it on thermal footage reaches 92 percent. When we add strong synthetic noise, detection falls to 40 percent. A U-Net denoiser brings it back to 84 percent, and a 4-step Rectified Flow to 85. That small gain appeared at all four noise levels, but the flow model is four times slower.

### Scene 7 — Tracking & LiFT-Track Prediction
**[Visual: Adaptive loop depth K=2/6/8 + mean-path error bars (Kalman, LSTM, LiFT-Track) + sampled future paths]**

BoT-SORT links detections over time, with fewer identity switches than ByteTrack. Waiting for consistent detections removes 44 percent of background false alarms, but only 9 percent of all false alarms. We also designed LiFT-Track, which samples sixteen possible paths. Its best sample lands close to the truth, but its mean path only ties with an LSTM, and on unseen videos a simple Kalman filter is still better. Its 90 percent cone covers only about 70 percent of real paths.

### Scene 8 — Side-by-Side: Real Birds and Real Drones
**[Visual: Split-screen HUD playback — (A) Perched crows vs. DUT drone; (B) Distant geese vs. unseen public-domain outdoor drone]**

Now, the same system on real footage. On the left, crows sit inside the restricted zone. The system labels a bird, at low confidence, and raises no alarm. On the right, a real drone triggers a critical alert, a predicted path cone, and a 4x zoom. Next, distant geese raise no alarm, but the detector did not pick them up at all. On the right, a drone from an unseen public video is detected in most frames, although the tracker loses it and finds it again.

### Scene 9 — Demo: Thermal & 4K Images
**[Visual: 1080p HUD playback of Anti-UAV thermal infrared followed by 4K Det-Fly Adaptive SAHI]**

The same pipeline also runs on thermal video. In this daytime clip, it holds a steady track on a drone inside the no-fly zone. On 4K aerial images, Adaptive SAHI finds a drone covering less than one percent of the picture. Here the drone jumps between sampled frames, so the tracker confirms it in only about a third of them.

### Scene 10 — Conclusion & What's Next
**[Visual: Scorecard with what worked and what did not + engineering card + next steps]**

Counter-UAS brings audited data, detection, tracking, and path forecasting into one open-source system. The full pipeline runs at about 17 frames per second on an H100 GPU. On the laptop, we have only timed the detector. Next steps are calibrating the path cone, testing on real bird trajectories, and timing the full system on edge hardware. Thank you for watching.
