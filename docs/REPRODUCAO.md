# Como reproduzir os experimentos

Os resultados do relatório foram obtidos em GPUs H100 com Slurm. Os scripts `.sbatch` também rodam com `bash` fora do Slurm. Execute tudo a partir da raiz do repositório, com o ambiente do README em `.venv`. Para treinar o RF-DETR, instale também o extra `train`:

```bash
pip install -e ".[vision,dev,train]"
```

## 1. Dados

```bash
python scripts/download_datasets.py            # os quatro datasets em data/raw (reserve ~100 GB)
sbatch scripts/slurm/exp1_leakage_audit.sbatch # converte, audita e monta os conjuntos de treino
```

## 2. Experimentos

Rode na ordem da tabela, porque alguns experimentos usam pesos treinados nos anteriores.

| Etapa | Comando | Saída em `experiments/results/` |
| :--- | :--- | :--- |
| Exp 1: nova divisão dos dados | `sbatch scripts/slurm/exp1_leakage_delta.sbatch` | `exp1_leakage_delta_map.csv` |
| Detector base (YOLO26s, 1280 px) | `sbatch scripts/slurm/train_yolo26s_baseline.sbatch` | usado pelos demais |
| Exp 2: demais detectores | `exp2_train.sbatch` (um por configuração, abaixo) e `exp2_rfdetr.sbatch` | usado pela avaliação |
| Exp 2: avaliação | `sbatch scripts/slurm/exp2_eval.sbatch` | `exp2_detector_benchmark.csv` |
| Exp 3: SAHI | `sbatch scripts/slurm/exp3_sahi.sbatch` | `exp3_sahi_benchmark.csv` |
| Exp 4: drone vs. pássaro | `sbatch scripts/slurm/exp4_drone_vs_bird.sbatch` | `exp4_drone_vs_bird.csv` |
| Exp 5: RGB vs. IR | `sbatch scripts/slurm/exp5_rgb_vs_ir.sbatch` | `exp5_rgb_vs_ir.csv` |
| Exp 6: rastreamento | `sbatch scripts/slurm/exp6_tracking.sbatch` | `exp6_tracking_mot.csv` |
| Exp 6: trajetória | `sbatch scripts/slurm/exp6_lift_track.sbatch` | `exp6_temporal_models.csv` |
| Exp 7: treino dos denoisers | `sbatch scripts/slurm/exp7_denoising_ir.sbatch` | usado pela avaliação |
| Exp 7: avaliação | `MODE=eval DETECTOR_WEIGHTS=runs/exp5_ir_transfer/train/weights/best.pt sbatch scripts/slurm/exp7_denoising_ir.sbatch` | `exp7_denoising_ir.csv` |

Treino dos detectores YOLO do Exp 2:

```bash
for m in yolo26s_640 yolo11s_640 yolo11s_1280 yolo26m_1280 yolo11m_1280; do
  CONFIG_PATH=configs/models/exp2_$m.yaml OUTPUT_DIR=runs/exp2_$m sbatch scripts/slurm/exp2_train.sbatch
done
```

## 3. Velocidade no seu computador

```bash
python scripts/benchmark_pipeline.py --source video.mp4 --scenario rgb_c2_demo --output-csv outputs/bench.csv
```

Mede as seis camadas, com o HUD e sem a leitura do vídeo. Os números do notebook estão em `experiments/results/edge_pipeline_rtx5050.csv`. O teste RGB usou os 240 primeiros frames de [BLM drone training](https://commons.wikimedia.org/wiki/File:BLM_drone_training_(34216006294).webm) (domínio público); o teste IR usou um clipe do Anti-UAV convertido para 640×512 em tons de cinza.

## Ajustes

- **Cluster:** troque `--partition` e `--gres` no topo dos `.sbatch`.
- **Pastas:** use `BASE_DIR` para dados e treinos, e `VENV_DIR` para o ambiente.
- **GPU com pouca memória:** reduza `BATCH` e `EVAL_BATCH`.
- **Semente:** todos os treinos usam `SEED=42`. Pequenas diferenças são esperadas entre GPUs e versões de bibliotecas.
