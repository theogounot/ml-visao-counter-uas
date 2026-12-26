# Counter-UAS: 5-Minute Conference Presentation Script

- **Duration:** 4:45 (incl. 0.45 s scene transitions + side-by-side bird/drone footage and thermal/4K demos)
- **TTS Model:** Kokoro-82M (`kokoro-onnx`, voice `am_michael`, speed `1.05`)
- **Format:** 1920x1080 @ 30 fps (H.264 + AAC)
- **Source of every number:** `experiments/results/*.csv` and `docs/video/clips/clips_summary.json`

---

### Scene 1 — Title & Problem Statement
**[Visual: Tactical optical reticle with drone and bird targets + 4 headline metrics]**

Small, low-flying drones are a growing risk for airports, power grids, and public events. Radar can mistake them for birds, and radio sensors cannot see drones that do not transmit. We built Counter-UAS: a passive camera system that detects drones, tracks them, and estimates where they may go next, in daylight and thermal video, running end to end on a laptop.

### Scene 2 — How the System Works
**[Visual: Animated 6-layer pipeline with stage descriptions, course links, datasets, and hardware]**

Our pipeline connects six layers inspired by our machine learning course. First, it identifies daylight or thermal video, with an optional denoiser. Modern detectors then locate small targets, with Adaptive SAHI for 4K images. BoT-SORT tracks objects across frames, LiFT-Track predicts possible future paths, and virtual geofences score intrusion risk on a tactical display.

### Scene 3 — Clean Data First
**[Visual: val/test near-duplicate bars, external DUT score before/after re-splitting, and DINOv2 Drone vs. Bird manifold]**

Good models start with honest data. We merged four public datasets and audited the drone and bird benchmark with DINOv2 embeddings. Most bird labels had the wrong class, and 93 percent of validation and test images belonged to shared near-duplicate groups. We repaired the labels and rebuilt the split by group. Trained on the new split, the same detector doubled its score on an unseen drone dataset, from 12 to 25 percent.

### Scene 4 — Spotting Tiny Drones Quickly
**[Visual: Detector comparison bars + 4K full-frame vs. SAHI Pareto figure]**

Across nearly 24 thousand test images, our detectors reach 94 to 95 percent mean average precision. YOLO26 alone runs at 76 frames per second on a laptop GPU. For 4K images, Adaptive SAHI slices the full image only every fifth frame. It runs 1.7 times faster than slicing every frame, with 45 percent fewer false alarms. And a single pass at 1280 pixels gives the best overall balance: 93 percent at 23 frames per second.

### Scene 5 — Telling Drones Apart from Birds
**[Visual: 3 real HUD frames (crows labelled bird, two drone alerts) + false alarm bars]**

The biggest headache in real surveillance is birds. A detector trained without birds called 63 of them drones. Our recipe adds real birds, small synthetic birds, and empty backgrounds. The result: zero out of about 3,800 test birds labelled as drones. On real drone videos, the synthetic birds and empty backgrounds cut false alarms by 25 percent, and higher resolution brings the total reduction to 44 percent.

### Scene 6 — Thermal Vision & Noise Cleanup
**[Visual: Daylight-to-thermal adaptation (22% -> 92%) + synthetic noise recovery (Rectified Flow vs. U-Net)]**

A daylight detector drops to 22 percent on thermal video. Fine-tuning it on thermal footage lifts that to 92 percent. We also tested strong synthetic sensor noise, which cuts detection to 40 percent. A 4-step Rectified Flow denoiser recovers it to 85 percent, ahead of a U-Net at all four noise levels, while the U-Net remains the faster option.

### Scene 7 — Tracking & LiFT-Track Prediction
**[Visual: Adaptive loop depth K=2/6/8 + mean-path error bars (Kalman, LSTM, LiFT-Track) + sampled future paths]**

BoT-SORT links detections over time, and cuts identity switches from 84 to 40 compared with ByteTrack. Waiting for consistent detections removes 44 percent of background false alarms. Then comes LiFT-Track, our looped transformer with flow matching. It spends more compute on risky targets, and samples sixteen possible futures. On the Anti-UAV benchmark, its mean error is half that of a Kalman filter. On new scenes Kalman is still ahead, so generalization is our next target.

### Scene 8 — Real Birds and Real Drones
**[Visual: Split-screen HUD playback of perched crows and a DUT drone, then full-screen public-domain outdoor drone processed on the laptop]**

Now, the same system on real footage. On the left, crows sit inside the restricted zone. The system labels a bird, and raises no alarm. On the right, a real drone triggers a critical alert, a predicted path cone, and a 4x zoom. Next, a drone from a public video outside our datasets, processed end to end on a laptop. It is detected in every image of this sequence, and the alert level rises as it enters the zone.

### Scene 9 — Demo: Thermal & 4K Images
**[Visual: 1080p HUD playback of Anti-UAV thermal infrared followed by 4K Det-Fly Adaptive SAHI]**

The same pipeline switches to thermal video automatically. Here, it keeps a steady track on a drone inside the no-fly zone. On 4K aerial images, Adaptive SAHI detects a drone covering less than one percent of the picture in every frame of this sequence, and zooms in for human verification.

### Scene 10 — Conclusion & What's Next
**[Visual: Scorecard + engineering card + next steps]**

Counter-UAS brings audited data, detection, tracking, and path forecasting into one open-source system. The full pipeline runs at about 24 frames per second on a laptop GPU, and 39 on thermal video. Next steps are calibrating the path cone, expanding the tests with real bird trajectories, and tracking coordinated drone swarms. Thank you for watching.
