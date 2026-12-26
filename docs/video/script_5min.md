# Counter-UAS: 5-Minute Conference Presentation Script (Accessible + Drone vs. Bird Edition)

- **Target Duration:** ~4:55 – 5:10 (incl. 0.45 s scene transitions + live Drone vs. Bird split-screen & night/4K demos)
- **TTS Model:** Kokoro-82M (`kokoro-onnx`, voice `am_michael`, speed `1.05`)
- **Format:** 1920x1080 @ 30 fps (H.264 + AAC)

---

### Scene 1 — Title & Problem Statement (`0:00 – 0:22`)
**[Visual: Dark tactical radar/optical reticle with drone and bird targets + 4 plain-English headline metrics]**

Small, low-flying drones are a growing risk for airports, power grids, and public events. Traditional radar often mistakes slow quadcopters for birds, while radio sensors are blind to autonomous drones. We built Counter-UAS: a passive camera system that detects, tracks, and predicts drone paths in real time, day or night.

### Scene 2 — How the System Works (`0:22 – 0:50`)
**[Visual: Animated 6-layer pipeline with plain-English stage descriptions, course links, datasets, and hardware]**

Our pipeline connects six modular layers inspired by our machine learning course. First, it detects daylight or thermal video and cleans heavy sensor noise. Next, modern detectors—YOLO26 and RF-DETR—locate small targets, paired with Adaptive SAHI for wide 4K skies. Then, BoT-SORT tracks objects across frames while LiFT-Track predicts their future paths. Finally, virtual geofences score intrusion risk on a live tactical display.

### Scene 3 — Clean Data & Avoiding Shortcuts (`0:50 – 1:17`)
**[Visual: Leakage cleanup bars (11.7% -> 0.0%), unseen drone accuracy doubling, and DINOv2 Drone vs. Bird manifold]**

Good models start with honest data. We merged four public drone and bird datasets, then audited them using DINOv2 visual embeddings to find near-duplicate images. Nearly twelve percent of a popular drone-and-bird benchmark leaked across train and test splits, alongside mislabeled birds. Fixing those splits removed all leakage and more than doubled accuracy on unseen drone footage.

### Scene 4 — Spotting Tiny Drones Quickly (`1:17 – 1:47`)
**[Visual: Detector speed vs. accuracy bars + Adaptive SAHI speed-accuracy Pareto frontier]**

Across nearly twenty-four thousand test images, we compared leading detectors. YOLO26 reaches 94.5 percent accuracy at over 76 frames per second on an RTX 5050 laptop GPU, while transformer-based RF-DETR excels on tiny distant drones. For wide 4K skies, slicing every single frame is too slow. Our Adaptive SAHI scans the full sky every fifth frame and follows targets in between—running twice as fast with fewer false alarms.

### Scene 5 — Practical Focus: Telling Drones Apart from Birds (`1:47 – 2:20`)
**[Visual: 3 real photographic HUD comparisons (Safe Bird Tracked, Flying Seagull Ignored, Drone Critical Alert) + false alarm drop]**

The biggest headache in real surveillance is birds. Because distant drones look like tiny specks in the sky, naive models treat every small dot as a threat—triggering over two hundred false alarms per minute. To break that shortcut, we blended realistic small birds onto diverse skies and added empty background frames. On our test set, zero birds were mistaken for drones, and real-video false alarms dropped by 44 percent.

### Scene 6 — Night Thermal Vision & Noise Cleanup (`2:20 – 2:49`)
**[Visual: Daylight-to-thermal adaptation jump (22% -> 92%) + heavy noise recovery (Rectified Flow vs. U-Net)]**

Cameras also have to work in the dark. A daylight detector drops to just 22 percent accuracy on thermal infrared video, but adapting it to thermal footage recovers 92 percent accuracy. When strong sensor noise hits the thermal feed, detection plunges to 40 percent. Confirming our generative modeling classes, a 4-step Rectified Flow denoiser keeps tiny drone edges sharper than a standard U-Net, lifting detection back to 85 percent.

### Scene 7 — Stable Tracking & LiFT-Track Prediction (`2:49 – 3:22`)
**[Visual: Adaptive thinking loop K=2..8 + trajectory error bars (Kalman vs. LiFT-Track) + probabilistic future path cone]**

Single frames still flicker, so BoT-SORT tracks objects across time and waits for several consistent detections before raising an alarm—cutting remaining false alarms almost in half. On top of that, we designed LiFT-Track: a looped neural predictor that automatically runs more reasoning steps whenever a target nears a restricted zone or looks ambiguous. Using Flow Matching, it forecasts a fan of likely future paths, cutting trajectory error by 71 percent over a standard Kalman filter.

### Scene 8 — Live Side-by-Side: Real Birds vs. Real Drones (`3:22 – 4:08`)
**[Visual: Split-screen live HUD playback — (A) Real Flying Seagull vs. Real DUT Drone; (B) Distant Geese Flock vs. Unseen Public-Domain Outdoor Drone]**

Now let's compare real birds and real drones running live through the exact same system. First, on the left, a real seagull glides straight through the restricted zone—the system stays completely calm with zero false alarms. On the right, a real drone crosses the perimeter, instantly triggering a critical alert, a red predicted path cone, and a 4x zoom. Next, even a flock of tiny distant geese triggers zero alarms, while an unseen public-domain drone is locked and tracked immediately.

### Scene 9 — Live Demo: Night Thermal & 4K Wide Skies (`4:08 – 4:44`)
**[Visual: Full 1080p live HUD playback of Anti-UAV Night Infrared followed by 4K Det-Fly Adaptive SAHI]**

Beyond daylight birds and drones, the same pipeline adapts automatically to tough conditions. Switching to thermal infrared at night, it keeps a steady lock on a fast drone in complete darkness while forecasting its path into the no-fly zone. And on wide 4K aerial footage, Adaptive SAHI spots a tiny speck occupying less than one percent of the screen and zooms in four times for human verification.

### Scene 10 — Conclusion & What's Next (`4:44 – 5:06`)
**[Visual: Plain-English scorecard + Open-source engineering card + Future Work (Swarms & Active Cameras)]**

Counter-UAS combines clean data, fast detection, bird-safe tracking, and probabilistic path forecasting into one tested, open-source system—running in real time from a laptop GPU up to a data-center cluster. Next steps include coordinating against drone swarms with graph neural networks and active camera steering with reinforcement learning. Thank you for watching.
