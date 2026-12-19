# Counter-UAS: 5-Minute Conference Presentation Script

- **Target Duration:** ~4:55 – 5:05 (incl. 0.4 s scene transitions + ~60 s live HUD demo showcase)
- **TTS Model:** Kokoro-82M (`kokoro-onnx`, voice `am_michael`, speed `1.10`)
- **Format:** 1920x1080 @ 30 fps (H.264 + AAC)

---

### Scene 1 — Title & Problem Statement (`0:00 – 0:22`)
**[Visual: Dark C2 HUD title card with animated radar/optical reticle, target lock, and project metrics]**

Low-altitude microdrones threaten airports, grids, and critical sites. Radar confuses slow quadcopters with birds, while RF sensors miss autonomous or fiber-optic drones. We present Counter-UAS: a six-layer passive optical pipeline that detects, tracks, classifies, and predicts drone trajectories in real time across RGB, 4K, and thermal infrared.

### Scene 2 — Six-Layer Architecture & Course Foundations (`0:22 – 0:48`)
**[Visual: Animated 6-layer pipeline flow with glowing data pulses from Layer 0 to Layer 5 + MLiE_3–11 badges]**

Our pipeline builds directly on core machine learning foundations. Layer 0 handles spectral diagnosis and infrared denoising. Layer 1 pairs NMS-free YOLO26 and transformer-based RF-DETR with Adaptive SAHI. Layer 2 stabilizes tracks via BoT-SORT. Layer 3 introduces LiFT-Track, a Looped Flow Transformer. Layers 4 and 5 compute probabilistic geofence risk and render the live C2 HUD.

### Scene 3 — Exp 1: Anti-Leakage Audit & Manifold Learning (`0:48 – 1:15`)
**[Visual: Animated DINOv2 leakage bars (11.7% -> 0.0%) + DUT zero-shot mAP doubling + pan over exp1_tsne_rgb_vs_ir.png]**

We unified four benchmarks into drone and bird classes. Auditing the 20,952-image Mendeley set with DINOv2 embeddings uncovered 11.7 percent cross-split leakage plus upstream label bugs. Re-splitting via GroupShuffleSplit dropped leakage to zero and more than doubled zero-shot DUT mAP from 12.2 to 24.7 percent.

### Scene 4 — Exp 2 & 3: SOTA Detectors & Adaptive SAHI (`1:15 – 1:45`)
**[Visual: Animated detector benchmark bars (RTX 5050 vs H100) + Adaptive SAHI Pareto frontier]**

Across 23,779 clean test images, YOLO26s reaches 94.5 percent mAP at 76.6 FPS on an RTX 5050 laptop GPU. RF-DETR Small leads small-object AP at 155.5 FPS on H100, while Weighted Boxes Fusion cuts false alarms by 42 percent. On 4K Det-Fly, Adaptive SAHI runs up to 2.1 times faster than full slicing with higher mAP and 45 percent fewer false alarms.

### Scene 5 — Exp 4: Drone vs. Bird Discrimination (`1:45 – 2:08`)
**[Visual: Animated confusion matrix highlight (0 bird->drone errors) and FAR drop (-44.4%)]**

Scale bias causes naive models to treat every tiny dot as a drone, driving false alarms to 208 per minute on DUT videos. Adding multi-scale bird copy-paste and hard negatives yields zero bird-to-drone errors across 23,779 test images and cuts false alarms by 44.4 percent.

### Scene 6 — Exp 5 & 7: RGB vs. IR & Thermal Denoising (`2:08 – 2:38`)
**[Visual: Animated RGB->IR domain gap (22.4% -> 92.2%) + split-screen IR denoising wipe (Noisy 40.1% -> Rectified Flow 84.7%)]**

Thermal infrared exposes a severe domain shift: RGB zero-shot drops to 22.4 percent mAP, while IR transfer learning recovers 92.2 percent at 173 FPS. Under heavy thermal noise, mAP collapses to 40.1 percent. Confirming our generative modeling lectures, 4-step Rectified Flow restores 84.7 percent mAP—beating MSE U-Net across all noise levels despite slightly lower PSNR.

### Scene 7 — Exp 6: Tracking & LiFT-Track (`2:38 – 3:14`)
**[Visual: Animated Looped Transformer K=1..8 schematic + Test-Time Scaling curve + Kalman vs CFM cone]**

BoT-SORT with camera motion compensation and 8-of-10 confirmation cuts ID switches from 20,403 to 39 and background false alarms by 45.7 percent. Our LiFT-Track loops a weight-shared Transformer from two to eight steps near geofences or ambiguous targets, then integrates a 4-step Conditional Flow Matching ODE—cutting Anti-UAV trajectory error from 140.9 pixels with Kalman to 40.6 pixels, with 99.4 percent kinematic F1.

### Scene 8 — Live C2 HUD Demo: DUT RGB & Anti-UAV IR (`3:14 – 3:50`)
**[Visual: Full-frame 1080p playback of demo_rgb_dut_1080p.mp4 followed by demo_ir_night_1080p.mp4]**

Here is the full six-layer pipeline live on H100. On 1080p DUT RGB at 17.4 FPS, BoT-SORT locks onto the drone while LiFT-Track's CFM cone anticipates critical geofence intrusion with continuous time-to-intrusion telemetry. Switching automatically to thermal infrared on Anti-UAV night footage at 18.7 FPS, the system maintains stable tracking in complete darkness.

### Scene 9 — Live C2 HUD Demo: 4K SAHI & In-The-Wild (`3:50 – 4:32`)
**[Visual: Full-frame 1080p playback of demo_4k_sahi_1080p.mp4 followed by demo_in_the_wild_1080p.mp4]**

On 4K Det-Fly footage, Adaptive SAHI scans every fifth frame and tracks ROIs in between, locking onto sub-one-percent microdrones with a 4x picture-in-picture zoom. Finally, tested zero-shot on an unseen public-domain outdoor quadcopter video from Wikimedia Commons, our pipeline detects, tracks, and projects the CFM cone into the geofence without fine-tuning.

### Scene 10 — Conclusion & Future Work (`4:32 – 4:58`)
**[Visual: Summary scorecard + GitHub/tests/reproducibility card + Future Work (GNN, RL, Diffusion)]**

Counter-UAS delivers a leakage-audited, dual-hardware-benchmarked passive optical surveillance stack—from 76.6 FPS edge inference on RTX 5050 to full six-layer C2 tracking on H100. Future work extends LiFT-Track to multi-drone swarm graphs via GNNs and active PTZ control via reinforcement learning. Thank you.
