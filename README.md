# Counter-UAS — Passive Optical Anti-Drone Surveillance System

[![CI](https://github.com/theogounot/ml-visao-counter-uas/actions/workflows/ci.yml/badge.svg)](https://github.com/theogounot/ml-visao-counter-uas/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Release v1.0](https://img.shields.io/badge/Release-v1.0%20Video%20%2B%20Weights-10B981)](https://github.com/theogounot/ml-visao-counter-uas/releases/tag/v1.0)

Sistema de vigilância óptica passiva **Counter-UAS** projetado para detecção de microdrones em baixa altitude, discriminação explícita contra aves (`drone` vs. `bird`), operação diurna/noturna (**RGB + Infravermelho**), rastreamento com confirmação temporal, predição probabilística de trajetória e geofencing virtual com HUD tático C2.

> **Documentação arquitetural e contrato técnico completo:** consulte [AGENTS.md](AGENTS.md).

## Arquitetura (6 Camadas SOTA 2026)

1. **Diagnóstico Espectral & Robustez IR:** seleção automática RGB/IR + estudo de denoising térmico (`U-Net` vs. `Rectified Flow`, `PSNR` vs. `mAP`).
2. **Percepção & Pequenos Objetos:** benchmark comparativo `YOLO11` (CNN+NMS), **`YOLO26`** (NMS-Free + STAL), **`RF-DETR`** (Transformer + DINOv2) e **WBF Ensemble**, combinados com **SAHI** e **SAHI Adaptativo** (varredura periódica em keyframes + ROI tracking nos frames intermediários).
3. **Rastreamento Multi-Objeto & Filtro Temporal:** `ByteTrack` / `BoT-SORT` com máquina de estados `TENTATIVE → CONFIRMED` ($N$ de $M$ frames) e EMA de classe.
4. **LiFT-Track (*Looped Flow Transformer*):** arquitetura temporal autoral combinando **Looped Transformer** com *Adaptive Test-Time Compute* ($K \in \{1..8\}$ iterações) e **Conditional Flow Matching (CFM)** em 4 passos de ODE — comparado com `Kalman`, `LSTM` e `Mamba (SSM)`.
5. **Geofencing Probabilístico & Motor de Risco:** zonas de buffer e no-fly (Shapely) com cálculo contínuo de probabilidade de invasão $P(\text{intrusion}, \Delta t)$ e *Time-To-Intrusion* (TTI).
6. **Telemetria, Auditoria & HUD Tático:** registro automático de incidentes (JSONL + SQLite), crops ampliados 4× (*Human-in-the-Loop*) e painel visual C2 em tempo real.

## Estrutura do Projeto

> Esta cópia não inclui configurações de acesso ao cluster, slides de aula, datasets nem pesos. Para usar os exemplos Slurm, adapte a partição e execute `sbatch` a partir da raiz do repositório, ou configure `BASE_DIR` e `REPO_DIR`.

- `AGENTS.md`: contrato técnico, protocolo anti-leakage dos 4 datasets, matriz de 7 ablações e cronograma.
- `configs/`: arquivos YAML para datasets, modelos e perfis do pipeline.
- `src/counter_uas/`: pacote Python principal (`data`, `detection`, `tracking`, `temporal`, `denoising`, `geofencing`, `telemetry`, `visualization`, `cli`).
- `scripts/slurm/`: jobs Slurm reproduzíveis (`2× H100 80 GB`).
- `experiments/`: resultados tabulados (`results/`) e figuras (`figures/`).
- `tests/`: testes unitários e smoke tests (`pytest`).
- `docs/`: relatório técnico e material do vídeo de 5 minutos.

## Resultados — Semana 1 (Exp 1 & Baseline `YOLO26s`)

### Exp 1: Auditoria Anti-Leakage (DINOv2 + `GroupShuffleSplit`) & Manifold Learning (`MLiE_7`)

* **Bugs upstream corrigidos na ingestão:** no Mendeley Drone vs. Bird (20.952 imagens), identificamos que quase todos os rótulos de pássaros (`BTR`/`BV`/`BT`) vinham com `class_id=0` nos `.txt` e ~48% usavam polígonos de segmentação (`n_fields > 5`) — corrigidos via inferência pelo prefixo (`B* → bird`, `D* → drone`) e conversão polígono→bbox; no Det-Fly 4K (13.271 imagens), pareamento corrigido por caminho relativo/stem.
* **Leakage detectado via DINOv2 (`cos >= 0.92`):** 20.952 imagens do Mendeley formaram 18.544 clusters (74 clusters contaminando `test+val`: **2.451 imagens / 11.7%**). Após `GroupShuffleSplit`, o vazamento cross-split caiu para **0.0%**.
* **Prova quantitativa de vazamento (`exp1_leakage_delta_map.csv`, `YOLO26s`, `640px`, 20 ep):**
  * `mendeley_naive`: `mAP@0.5 = 0.9354` (`mAP@0.5:0.95 = 0.5052`) no teste original → cai para **`0.5653`** (`0.2043`) no `common_heldout` e **`0.1222`** (`0.0430`) no `dut_test_external`.
  * `mendeley_clean`: **`mAP@0.5 = 0.5867`** (**`0.3400`**, **+13.6 pp**) no `common_heldout` e **`0.2467`** (**`0.1069`**, **>2× o naive**) no `dut_test_external`.
* **Figuras:** [`exp1_leakage_audit.png`](experiments/figures/exp1_leakage_audit.png), [`exp1_tsne_drone_vs_bird.png`](experiments/figures/exp1_tsne_drone_vs_bird.png), [`exp1_tsne_rgb_vs_ir.png`](experiments/figures/exp1_tsne_rgb_vs_ir.png).

### Baseline `YOLO26s` (`rgb_unified`, `imgsz=1280`, 2× H100 DDP)

Treinado sobre 51.685 imagens (incluindo 10.337 composições *multi-scale copy-paste* de `bird` + *hard negatives*), avaliado em **23.779 imagens de teste limpas** ([`week1_baseline_yolo26s.csv`](experiments/results/week1_baseline_yolo26s.csv)):

| Split de Teste | Imagens | `mAP@0.5` | `mAP@0.5:0.95` | `AP_tiny` | `AP_small` | `AP_medium` | `F1` | `FPS (H100)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rgb_unified_test_all` | 23.779 | **0.9454** | **0.6950** | 0.4761 | 0.6700 | 0.7687 | 0.9326 | 48.54 |
| `dut_anti_uav_test` | 2.200 | **0.9659** | 0.6907 | 0.6778 | 0.7786 | 0.7017 | 0.9595 | 67.40 |
| `mendeley_test` (limpo) | 3.091 | **0.9354** | **0.7157** | 0.3123 | 0.6052 | 0.7693 | 0.8988 | 80.69 |
| `det_fly_test` (4K) | 2.065 | **0.9276** | 0.5706 | 0.5688 | 0.8787 | — | 0.9498 | 17.35 |
| `anti_uav_test` (RGB) | 16.423 | **0.9654** | 0.5642 | 0.5509 | 0.6988 | — | 0.9462 | 59.37 |

* **Confusão `drone` ↔ `bird` (`week1_baseline_confusion_matrix.png`):** **0 erros cruzados** em 23.779 imagens de teste (`23.278` drones corretos, `3.474` aves corretas; `FAR = 0.0496/img` antes do filtro temporal).
* **Curvas de treino:** [`week1_baseline_training_curves.png`](experiments/figures/week1_baseline_training_curves.png).

## Resultados — Semana 2 (Percepção SOTA, SAHI Adaptativo, Multimodal & Denoising IR)

### Exp 2: Benchmark de Detectores SOTA & WBF Ensemble (`MLiE_3/4`, `MLiE_6`)

Avaliado sobre `rgb_unified_test_all` (23.779 imagens limpas) + benchmark Edge na **RTX 5050 Laptop (FP16)** ([`exp2_detector_benchmark.csv`](experiments/results/exp2_detector_benchmark.csv), [`exp2_edge_rtx5050_benchmark.csv`](experiments/results/exp2_edge_rtx5050_benchmark.csv), [`exp2_detector_comparison.png`](experiments/figures/exp2_detector_comparison.png)):

| Modelo | `mAP@0.5` | `mAP@0.5:0.95` | `AP_tiny` | `AP_small` | `AP_medium` | `F1` | `FAR/img` | `H100 FPS` *(all / 640px)* | `RTX 5050 FPS` *(FP16)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `YOLO26s @ 640` | **0.9457** | 0.6998 | 0.4661 | 0.6698 | 0.7918 | 0.9306 | 0.0756 | 67.6 / 227.5 | 240.9 |
| `YOLO26s @ 1280` | 0.9454 | 0.6950 | 0.4761 | 0.6699 | 0.7687 | **0.9326** | 0.0496 | 53.2 / 95.2 | 76.6 |
| `YOLO11s @ 640` | 0.9440 | 0.7012 | 0.4519 | 0.6675 | 0.7951 | 0.9224 | 0.0918 | 70.2 / 235.4 | **250.5** |
| `YOLO11s @ 1280` | 0.9436 | 0.6996 | 0.4810 | 0.6689 | 0.7764 | 0.9311 | 0.0697 | 54.4 / 96.7 | 79.1 |
| `YOLO26m @ 1280` | 0.9407 | 0.6675 | 0.4533 | 0.6594 | 0.7610 | 0.9294 | 0.0754 | 50.4 / 79.1 | 35.3 |
| `YOLO11m @ 1280` | 0.9448 | **0.7037** | **0.4818** | 0.6740 | 0.7782 | 0.9297 | 0.0816 | 50.7 / 79.7 | 35.6 |
| `RF-DETR Small @ 640` *(DINOv2)* | 0.9443 | 0.7011 | 0.4637 | **0.6887** | **0.8093** | 0.9296 | 0.0952 | **155.5 / 267.9** | — |
| `WBF (YOLO26m + RF-DETR)` | 0.9436 | 0.6758 | 0.4597 | 0.6735 | 0.7619 | 0.8919 | 0.0414 | 38.0 / 61.1 | — |
| `WBF (YOLO26s + RF-DETR)` | 0.9447 | 0.6855 | 0.4613 | 0.6704 | 0.7651 | 0.8772 | **0.0289** | 39.7 / 70.2 | — |

* **Destaques:** `RF-DETR Small @ 640` lidera `AP_small` (`0.6887`), `AP_medium` (`0.8093`), `Recall` (`0.9353`) e throughput na H100 (`155.5 FPS`); `WBF (YOLO26m + RF-DETR)` atinge o maior `mAP@0.5` em **Det-Fly 4K** (`0.9321`); `WBF (YOLO26s + RF-DETR)` atinge o maior `mAP@0.5` em **DUT** (`0.9664`), maior precisão global (`0.9716`) e menor `FAR/img` (`0.0289`, **-42%** vs. `YOLO26s @ 1280`). *(Nota: H100 `all` inclui I/O + decode 4K/1080p; RTX 5050 mede inferência FP16 pura.)*

### Exp 3: Small Objects & SAHI Adaptativo (`MLiE_3/4`)

Avaliado sobre **Det-Fly 4K** (2.065 frames sequenciais) e **DUT test** (2.200 frames) ([`exp3_sahi_benchmark.csv`](experiments/results/exp3_sahi_benchmark.csv), [`exp3_sahi_pareto.png`](experiments/figures/exp3_sahi_pareto.png)):
* **Det-Fly 4K:** `SAHI Adaptativo K=5 (1024)` alcança **1.71× mais FPS** que `SAHI Full` (`12.04` vs. `7.05 FPS`), maior `mAP@0.5` (`0.9152` vs. `0.8940`), maior `AP_tiny` (`0.5367` vs. `0.5172`), **-45% FAR** (`0.107` vs. `0.194/img`) mantendo `94.62%` de Recall; em `640px`, `SAHI Adaptativo K=5` é **2.11× mais rápido** (`13.64` vs. `6.45 FPS`) com **-54% FAR** (`K=8`: **-61% FAR**).
* **DUT test:** `SAHI Adaptativo K=8 (640)` supera `SAHI Full` em todas as métricas (`mAP@0.5` `0.9110` vs. `0.8869`, `AP_tiny` `0.5573` vs. `0.5142`, `20.18` vs. `15.67 FPS`, `-46% FAR`).

### Exp 4: Discriminação `Drone vs. Bird` & Redução de FAR

Avaliado em `Mendeley clean test` (3.091 imgs), `DUT test` (2.200 imgs) e nos **20 vídeos isolados do DUT Tracking** (24.804 frames = 13.78 min @ 30 FPS) ([`exp4_drone_vs_bird.csv`](experiments/results/exp4_drone_vs_bird.csv), [`exp4_drone_vs_bird_cm.png`](experiments/figures/exp4_drone_vs_bird_cm.png)):
* `Drone-Only @ 640`: confunde `63` aves como drone (`1.66%`), `Mendeley mAP@0.5 = 0.0298`, `FAR = 140.28/min`.
* `Mendeley Raw @ 640` *(sem anti-shortcut)*: aprende Mendeley (`0.9454`), mas explode o FAR nos vídeos DUT para **`208.42/min`**.
* **`RGB Unified @ 640` (+ copy-paste + hard negatives):** **`Bird→Drone = 0 (0.0%)`**, corta FAR em **-25.3%** (`155.66/min`).
* **`RGB Unified @ 1280`:** **`Bird→Drone = 0 (0.0%)`**, `DUT test mAP@0.5 = 0.9612`, `DUT Tracking F1 = 0.9233`, corta FAR em **-44.4%** (`115.97/min` antes do filtro temporal).

### Exp 5: Operação Multimodal `RGB vs. IR` & Atributos Anti-UAV

Avaliado em `Anti-UAV test` (`RGB`: 16.423 frames; `IR`: 17.103 frames; 91 sequências) ([`exp5_rgb_vs_ir.csv`](experiments/results/exp5_rgb_vs_ir.csv), [`exp5_ir_by_attribute.csv`](experiments/results/exp5_ir_by_attribute.csv), [`exp5_rgb_vs_ir.png`](experiments/figures/exp5_rgb_vs_ir.png)):
* `RGB Zero-Shot` em IR despenca para `mAP@0.5 = 0.2243` (`@640`) / `0.2478` (`@1280`), quantificando o *spectral domain shift*.
* **`IR Transfer @ 640`** (inicializado do checkpoint RGB) alcança **`mAP@0.5 = 0.9219`** (`mAP@0.5:0.95 = 0.4771`, `F1 = 0.9225`, `173.5 FPS`), superando `IR Scratch` (`0.8987`) em todos os atributos difíceis (`TC-HARD`: `0.725` vs. `0.664`, `+6.1 pp`).
* **`Unified RGB+IR @ 640`** alcança **`0.9683`** em RGB e **`0.9175`** em IR com um único modelo.

### Exp 7: Robustez a Ruído Térmico IR — `U-Net` vs. `Rectified Flow` (`MLiE_11`)

Avaliado sobre 2.000 frames IR estratificados (91 sequências) degradados com ruído Gaussiano + Poisson + *Column Stripe FPN* ($\sigma \in \{0.05..0.20\}$) com o detector `YOLO26s-IR Transfer` (teto limpo: `mAP@0.5 = 0.9182`) ([`exp7_denoising_ir.csv`](experiments/results/exp7_denoising_ir.csv), [`exp7_psnr_vs_map.png`](experiments/figures/exp7_psnr_vs_map.png), [`exp7_visual_comparison.png`](experiments/figures/exp7_visual_comparison.png)):
* Em ruído severo ($\sigma = 0.20$), o detector sem denoising colapsa para **`mAP@0.5 = 0.4011`** (`AP_tiny = 0.1052`, `PSNR = 16.21 dB`).
* **`U-Net` (MSE)** recupera `mAP@0.5 = 0.8394` (`PSNR = 33.38 dB`, `41.5 ms`).
* **`Rectified Flow (4-step ODE)`** recupera **`mAP@0.5 = 0.8467`** (**+44.6 pp** sobre noisy, `AP_tiny = 0.4210`, `Recall = 0.8235`), vencendo a U-Net em `mAP@0.5`, `AP_tiny` e `Recall` em **todos os 4 níveis $\sigma$** — mesmo com PSNR ligeiramente menor em $\sigma \ge 0.15$, confirmando empiricamente o insight de `MLiE_11` sobre borramento pixelwise de MSE vs. nitidez para detecção de microalvos.

## Resultados — Semana 3 (Exp 6: Tracking MOT, `LiFT-Track` & Pipeline C2 HUD)

### Exp 6a: Rastreamento (`ByteTrack` vs. `BoT-SORT CMC`) & Confirmação Temporal

Avaliado nos **20 vídeos isolados do DUT Tracking** (24.804 frames RGB) + **20 vídeos estratificados do Anti-UAV** (19.495 frames RGB & IR) ([`exp6_tracking_mot.csv`](experiments/results/exp6_tracking_mot.csv), [`exp6_tracking_far.png`](experiments/figures/exp6_tracking_far.png)):
* **DUT Tracking (20 vídeos):** `BoT-SORT CMC` atinge **`MOTA = 0.845`**, **`HOTA = 0.585`** e reduz `IDSW` de `20.403` (detector puro) / `130` (ByteTrack) para **`39–40`**; a confirmação temporal (`N=8/10`) corta os falsos alarmes de fundo (`bg_FAR/min`) em **-45.7%** vs. Raw (**-64.1%** vs. ByteTrack `N=1`).
* **Anti-UAV RGB & IR:** `BoT-SORT CMC` lidera `IDF1` e `HOTA` nos dois espectros; em IR, a confirmação temporal corta o FAR total em **-43.8%** (`-50.5%` `bg_FAR/min`), com custo de `< 0.26 ms/frame` em CPU.

### Exp 6b: `LiFT-Track` (*Looped Flow Transformer*) vs. `Kalman`, `LSTM`, `Mamba` & `Looped Transformer` (`MLiE_5`, `MLiE_6`, `MLiE_11`)

Treinado em trajetórias reais do Anti-UAV e avaliado em **Anti-UAV test** (31.148 janelas) e **DUT Tracking zero-shot** (5.227 janelas) ([`exp6_temporal_models.csv`](experiments/results/exp6_temporal_models.csv), [`exp6_test_time_scaling.csv`](experiments/results/exp6_test_time_scaling.csv), [`exp6_test_time_scaling.png`](experiments/figures/exp6_test_time_scaling.png), [`exp6_cfm_trajectories.png`](experiments/figures/exp6_cfm_trajectories.png)):

| Modelo | Params | Latência | Anti-UAV `minADE` / `minFDE` (px) | DUT Zero-Shot `minADE` / `minFDE` (px) | `Coverage@90%` (DUT) | `F1` Cinemático (Ambíguo) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Kalman` (Linear) | 0 | 0.54 ms | 140.9 / 260.4 | 25.8 / 51.4 | — | 0.6221 |
| `LSTM` (`MLiE_5`) | 540k | 3.79 ms | 71.8 / 118.1 | 34.7 / 62.8 | — | 0.9991 |
| `Mamba (Selective SSM)` | 428k | 8.12 ms | 72.1 / 117.3 | 35.0 / 62.0 | — | **0.9996** |
| `Looped Transformer (K=8)` | **183k** | 5.17 ms | 72.6 / 118.1 | 35.4 / 62.8 | — | 0.9944 |
| **`LiFT-Track` (Adaptive `K=2..8`)** | 1.18M | 12.1 ms | **40.6 / 47.8** | **21.1 / 30.6** | **72.5%** | 0.9942 |

* **Adaptive Test-Time Scaling (`K = 1 → 2 → 4 → 6 → 8`):** em Anti-UAV test, `minADE@16` cai de `45.63 px` (`K=1`) para **`40.42 px` (`K=4`)**, enquanto o `F1` cinemático sob confiança ambígua sobe monotonicamente de **`97.83%` → `99.41%`**. O modo adaptativo (`K_avg ≈ 5.3–5.9`) entrega a mesma precisão do `K=8` fixo com menor latência.

### Pipeline End-to-End C2, Geofencing Probabilístico & Demos HUD

Benchmark completo das 6 camadas na H100 ([`week3_pipeline_benchmark.csv`](experiments/results/week3_pipeline_benchmark.csv), [`week3_hud_showcase.png`](experiments/figures/week3_hud_showcase.png)):
* **RGB 1080p C2 (`YOLO26s @ 1280` + BoT-SORT + LiFT-Track + HUD):** **`17.4 FPS`** (`57.6 ms/frame`, Camada 0 espectral `0.95 ms`) — [`demo_rgb_geofence_cfm.gif`](docs/assets/demo_rgb_geofence_cfm.gif)
* **IR Noturno (`640×512`, `YOLO26s-IR Transfer` + CFM):** **`18.7 FPS`** (`53.6 ms/frame`) — [`demo_ir_night.gif`](docs/assets/demo_ir_night.gif)
* **Det-Fly 4K (`3840×2160`, `SAHI Adaptativo K=5` + PiP 4×):** **`7.15 FPS`** (`139.9 ms/frame`, `6.15` passes/frame) — [`demo_4k_sahi_adaptive.gif`](docs/assets/demo_4k_sahi_adaptive.gif)

![Counter-UAS C2 Tactical HUD Showcase](experiments/figures/week3_hud_showcase.png)

## Quickstart

```bash
# 1. Ambiente (Python 3.12)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[vision,dev]"   # vision: torch/ultralytics/SAHI/RF-DETR/huggingface-hub

# 2. Pesos treinados (~81 MB; baixe os .pt da Release v1.0 para ./weights/)
# https://github.com/theogounot/ml-visao-counter-uas/releases/tag/v1.0

# 3. Pipeline C2 completo (6 camadas + HUD + Incident Logger) em vídeo ou diretório de frames
counter-uas run --source path/to/video.mp4 --config configs/pipeline/default.yaml \
  --rgb-weights weights/yolo26s_rgb_1280.pt \
  --ir-weights weights/yolo26s_ir_transfer_640.pt \
  --lift-track-weights weights/lift_track_best.pt \
  --output-dir outputs/c2_run
```

Testes e lint: `pytest` e `ruff check src tests`.

### Pesos treinados (GitHub Release `v1.0` / Hugging Face Hub)

Checkpoints pesados ficam fora do git (`weights/`, `*.pt` no `.gitignore`). Todos os 5 pesos treinados (~81 MB no total) estão disponíveis diretamente na [**Release `v1.0`**](https://github.com/theogounot/ml-visao-counter-uas/releases/tag/v1.0) (baixe para `./weights/`) e também podem ser publicados/resolvidos via Hugging Face Hub com [`scripts/publish_hf.py`](scripts/publish_hf.py) e [`counter_uas.weights`](src/counter_uas/weights.py):

| Arquivo | Modelo |
| :--- | :--- |
| `yolo26s_rgb_1280.pt` | `YOLO26s` RGB unificado, `imgsz=1280` |
| `yolo26s_ir_transfer_640.pt` | `YOLO26s` IR especialista (transfer learning), `imgsz=640` |
| `yolo26s_rgb_ir_unified_640.pt` | `YOLO26s` RGB+IR unificado, `imgsz=640` |
| `lift_track_best.pt` | `LiFT-Track` (Looped Flow Transformer + CFM) |
| `rectified_flow_ir_denoiser.pt` | Denoiser IR `Rectified Flow` |

```python
from counter_uas.weights import resolve_weight
path = resolve_weight("yolo26s_rgb_1280")   # ./weights/ ou Hugging Face Hub
```

Para republicar: `export HF_TOKEN=...` (escopo *write*) e `python scripts/publish_hf.py` (use `--dry-run` para listar). Para usar outro repositório: `COUNTER_UAS_HF_REPO=<user>/<repo>`.

## Documentação Final

- Relatório técnico: [`docs/report/counter_uas_report.pdf`](docs/report/counter_uas_report.pdf)
- Vídeo de apresentação (5 min, 1080p): [Download Release v1.0 (`counter_uas_presentation_5min.mp4`)](https://github.com/theogounot/ml-visao-counter-uas/releases/tag/v1.0)
- Roteiro do vídeo de 5 min: [`docs/video/script_5min.md`](docs/video/script_5min.md)

## Status Atual

- [x] Definição arquitetural, alinhamento com a disciplina e `AGENTS.md`
- [x] Estruturação do repositório e configurações base
- [x] Ingestão, auditoria DINOv2 anti-leakage, Exp 1 e baseline `YOLO26s` (Semana 1)
- [x] Benchmark de detectores, SAHI Adaptativo, Drone vs. Bird, RGB vs. IR e Denoising IR (Semana 2)
- [x] LiFT-Track, Exp 6 (MOT + Test-Time Scaling), Geofencing Probabilístico, Incident Logger e HUD C2 (Semana 3)
- [x] Relatório técnico (LaTeX/PDF em inglês), pacote de pesos, revisão final do GitHub e vídeo animado de 5 min com TTS neural (Semana 4)
