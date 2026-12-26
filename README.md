# Counter-UAS: detecção óptica passiva de drones

[![CI](https://github.com/theogounot/ml-visao-counter-uas/actions/workflows/ci.yml/badge.svg)](https://github.com/theogounot/ml-visao-counter-uas/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Release v1.0](https://img.shields.io/badge/Release-v1.0-10B981)](https://github.com/theogounot/ml-visao-counter-uas/releases/tag/v1.0)

Sistema que usa câmeras comuns (RGB) e térmicas (IR) para detectar drones, separá-los de pássaros, rastreá-los, estimar trajetórias futuras e alertar quando se aproximam de uma zona proibida. O alvo são locais como aeroportos, presídios e grandes eventos, onde o radar confunde drones pequenos com aves e sensores de rádio não veem drones que não transmitem.

**[Relatório (PDF)](docs/report/counter_uas_report.pdf)** · **[Vídeo de 5 min](https://github.com/theogounot/ml-visao-counter-uas/releases/tag/v1.0)** · **[Resultados em CSV](experiments/results)**

| RGB 1080p: geofence e trajetórias | Térmico (IR) | Imagens 4K: SAHI Adaptativo |
| :---: | :---: | :---: |
| ![Drone rastreado em vídeo RGB com geofence](docs/assets/demo_rgb_geofence_cfm.gif) | ![Drone rastreado em vídeo térmico](docs/assets/demo_ir_thermal.gif) | ![Drone detectado em imagens 4K](docs/assets/demo_4k_sahi_adaptive.gif) |

## Como funciona

1. **Espectro:** identifica se o vídeo é RGB ou IR. Um denoiser para IR é opcional e vem desligado.
2. **Detecção:** YOLO26 por padrão. Também comparamos YOLO11, RF-DETR, um ensemble (WBF) e fatiamento de imagens 4K (SAHI).
3. **Rastreamento:** ByteTrack ou BoT-SORT, com confirmação do alvo ao longo de vários frames.
4. **Trajetória (LiFT-Track):** Transformer recorrente com *flow matching*, que amostra 16 caminhos futuros.
5. **Geofence e risco:** calcula a chance de invasão e o tempo até ela, com severidade definida por regras.
6. **HUD e registro:** vídeo anotado, recorte ampliado do alvo e log de incidentes em JSONL e SQLite.

## Principais resultados

| Pergunta | Resultado |
| :--- | :--- |
| Quão bem detecta em RGB? | `mAP@0.5` de **0,945** em 23.779 imagens de teste (YOLO26s, 1280 px) |
| E em IR? | **0,922** com ajuste fino a partir do RGB; 0,224 sem ajuste |
| Confunde pássaro com drone? | **0 de 3.798** aves de teste, contra 63 sem treinar com aves |
| O treino com aves sintéticas reduz alarmes falsos? | **−25%** (208 → 156/min) contra usar só as aves originais, ambos a 640 px |
| Rastreamento | BoT-SORT troca menos de identidade que o ByteTrack (40 vs. 84, mesma regra de confirmação) |
| Velocidade do sistema completo (H100) | **17 FPS** em RGB 1080p, **19 FPS** em IR, **7 FPS** em 4K |
| Velocidade só do detector (RTX 5050 de notebook) | **76,6 FPS** a 1280 px, 241 FPS a 640 px |

### O que não funcionou tão bem

- **LiFT-Track não supera modelos mais simples no caminho médio.** Empata com um LSTM no Anti-UAV (erro médio de 71,9 vs. 71,8 px) e perde para o Kalman nos vídeos do DUT, que não entraram no treino (34,7 vs. 25,8 px). A melhor das 16 amostras chega a 40,6 e 21,1 px, mas essa métrica escolhe a amostra olhando a resposta.
- **O cone de trajetórias é confiante demais.** O intervalo nominal de 90% cobre de 68% a 73% das posições reais.
- **SAHI Adaptativo perde para a imagem inteira a 1280 px.** Em 4K, é 1,7× mais rápido que fatiar todos os frames, mas faz 0,915 de `mAP@0.5` a 12 FPS, contra 0,928 a 23 FPS sem fatiar. Só ganha um pouco em recall.
- **Rectified Flow ganha pouco do U-Net na remoção de ruído.** Com ruído sintético forte, 0,847 vs. 0,839 de `mAP@0.5`, com latência quatro vezes maior.
- **A confirmação temporal corta 44% dos alarmes falsos de fundo, mas só 9% do total** (BoT-SORT, DUT).
- **Aves em vídeos externos ainda são difíceis.** Corvos pousados foram reconhecidos com baixa confiança; uma gaivota de perto e gansos distantes não foram detectados.

Cada modelo foi treinado com uma única semente, então diferenças perto de 1 ponto percentual podem ser ruído.

### Cuidado com os dados

No dataset Mendeley, quase todas as aves tinham a classe errada, e 93% das imagens de validação e teste estavam em grupos de quase duplicatas comuns aos dois splits. Corrigimos os rótulos e refizemos a divisão por grupo com embeddings DINOv2. Num dataset externo (DUT), o `mAP@0.5` subiu de 0,12 para 0,25. Não havia duplicatas entre treino e teste, e a nova divisão também muda a composição do treino, então o ganho não pode ser atribuído só à remoção de duplicatas.

As sete ablações, com tabelas e figuras, estão no [relatório](docs/report/counter_uas_report.pdf).

## Como executar

Requer Python 3.11 ou mais recente.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[vision,dev]"
```

Baixe os pesos (`.pt`) da [Release v1.0](https://github.com/theogounot/ml-visao-counter-uas/releases/tag/v1.0) para `weights/` e rode em um vídeo ou em uma pasta de frames:

```bash
counter-uas run --source path/to/video.mp4 --config configs/pipeline/default.yaml \
  --rgb-weights weights/yolo26s_rgb_1280.pt \
  --ir-weights weights/yolo26s_ir_transfer_640.pt \
  --lift-track-weights weights/lift_track_best.pt \
  --output-dir outputs/c2_run
```

Zonas proibidas e limiares ficam em `configs/pipeline/`. Para testes e lint: `pytest` e `ruff check src tests`.

Para reproduzir os experimentos, baixe os dados com `scripts/download_datasets.py` e adapte os jobs de `scripts/slurm/` ao seu cluster. Os datasets não são distribuídos aqui.

## Estrutura

| Caminho | Conteúdo |
| :--- | :--- |
| `src/counter_uas/` | Pacote Python: dados, detecção, rastreamento, trajetória, geofence, HUD e CLI |
| `configs/` | Datasets, modelos e perfis do pipeline |
| `scripts/` | Download de dados, jobs Slurm e geração do vídeo |
| `experiments/` | Tabelas (`results/`) e figuras (`figures/`) |
| `docs/` | Relatório, roteiro do vídeo e GIFs |
| `tests/` | Testes automatizados |

## Contexto

Projeto final de Aplicações de Aprendizado de Máquina em Engenharia (UFRJ). Datasets: [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV), Mendeley Drone vs. Bird, [Det-Fly](https://github.com/Jake-WU/Det-Fly) e [Anti-UAV](https://github.com/ZhaoJ9014/Anti-UAV). Código sob licença [MIT](LICENSE).
