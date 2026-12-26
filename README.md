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

| Área | Resultado |
| :--- | :--- |
| Detecção em RGB | `mAP@0.5` de **0,945** em 23.779 imagens de teste (YOLO26s, 1280 px) |
| Detecção em IR | **0,922** com ajuste fino a partir do RGB, contra 0,224 sem ajuste |
| Drone vs. pássaro | **0 de 3.798** aves de teste classificadas como drone, contra 63 sem treinar com aves |
| Alarmes falsos em vídeo | **−25%** com aves sintéticas e fundos vazios (208 → 156/min, mesma resolução) |
| Imagens 4K | SAHI Adaptativo é **1,7× mais rápido** que fatiar todos os frames, com **45% menos** alarmes falsos |
| Ruído térmico forte (sintético) | Rectified Flow recupera o `mAP@0.5` de 0,401 para **0,847** |
| Rastreamento | BoT-SORT com **40** trocas de identidade, contra 84 do ByteTrack (mesma regra de confirmação) |
| Trajetória (Anti-UAV) | LiFT-Track reduz o erro médio **pela metade** em relação ao Kalman (71,9 vs. 140,9 px) |
| Sistema completo (H100) | **17 FPS** em RGB 1080p, **19 FPS** em IR, **7 FPS** em 4K |
| Só o detector (RTX 5050 de notebook) | **76,6 FPS** a 1280 px, 241 FPS a 640 px |

### Auditoria dos dados

Antes de treinar, auditamos o dataset Mendeley com embeddings DINOv2. Corrigimos os rótulos das aves, quase todos com a classe errada, e eliminamos as quase duplicatas entre validação e teste, que atingiam 93% dessas imagens. Com a nova divisão, o `mAP@0.5` em um dataset externo (DUT) passou de 0,12 para 0,25; parte do ganho pode vir da mudança na composição do treino.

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

## Limitações e próximos passos

- **Trajetória:** calibrar o cone de previsão e melhorar a generalização. Nos vídeos do DUT, fora do treino, o Kalman ainda tem erro médio menor (25,8 vs. 34,7 px).
- **Imagens 4K:** no Det-Fly, a imagem inteira a 1280 px teve o melhor equilíbrio entre precisão e velocidade; o fatiamento serve para priorizar recall.
- **Aves e hardware:** ampliar os testes com aves em vídeos reais e medir o sistema completo em hardware embarcado.

A discussão completa está no relatório.

## Contexto

Projeto final de Aplicações de Aprendizado de Máquina em Engenharia (UFRJ). Datasets: [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV), Mendeley Drone vs. Bird, [Det-Fly](https://github.com/Jake-WU/Det-Fly) e [Anti-UAV](https://github.com/ZhaoJ9014/Anti-UAV). Código sob licença [MIT](LICENSE).
