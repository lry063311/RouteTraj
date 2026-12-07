# RouteTraj

**RouteTraj: One-Step Trajectory Generation via Along-Path Progress and Lateral Offset Prediction**

RouteTraj generates continuous GPS trajectories by combining two-stage decoding with one-step denoising. A reference path provides the road layout, while the model learns how trajectory points are distributed along that path and how far they deviate laterally.

## Overview

Road information used as an auxiliary condition does not directly determine generated coordinates. RouteTraj instead uses the reference path in coordinate reconstruction, while one-step inference reduces the cost of repeated denoising.

1. **First stage — predict a sparse sequence.** The model encodes the reference path to obtain road-segment features and fuses these features with explicit segment geometry. From Gaussian noise, it predicts a sparse sequence containing along-path progress and lateral offsets.
2. **Second stage — reconstruct a dense trajectory.** The sparse sequence is interpolated into a dense sequence. Each progress value identifies a position along the reference path using cumulative segment lengths and segment endpoint coordinates. The corresponding lateral offset is then applied in the local normal direction to obtain the final coordinate.

The default configuration predicts 64 progress–offset pairs and reconstructs a trajectory with 200 points. Interpolation operates on progress and offsets before coordinate reconstruction, allowing the complete reference path to supply the road bends between coarse predictions.

During training, diffusion timesteps are sampled from the full timestep range, and the model directly predicts the clean sequence instead of noise. At inference, one network evaluation predicts the sequence used for trajectory reconstruction.

## Datasets and evaluation

Experiments use three real-world datasets with different road layouts:

| Dataset | City |
| --- | --- |
| Porto | Porto, Portugal |
| T-Drive | Beijing, China |
| San Francisco | San Francisco, USA |

Each city uses its own training-fitted normalization and metric protocol. Formal comparisons use 1,024 frozen test requests per city, with the same requests shared by the compared methods. Test reference paths are planned from the supplied origin and destination on the road network.

Evaluation covers:

- **Distribution similarity:** density, trajectory-length, step-distance, and turning-angle JSD.
- **Road consistency:** mean distance to the reference path, OSM off-road rate, and directed-trip diagnostic pass rate.
- **Efficiency:** generation latency, number of network evaluations, and request-level timing.

Under identical reference-path conditions, the reported three-city experiments reduce off-road rates by **98.8–100%** and achieve **75.8–92.9×** faster generation than the compared multi-step diffusion baseline. Generation timing and request-level timing are reported separately.

## Code organization

The existing experiment code uses the following layout:

```text
revision_v1/server/
├── porto_v1/
│   ├── configs/                 # Training configurations
│   ├── pipeline/                # Models, training utilities, and decoding
│   ├── native_anchor/           # RouteTraj backbone
│   ├── native_control/          # ControlTraj components
│   ├── native_mae/              # Road encoder
│   ├── routing_engine/          # Reference-path preparation
│   ├── baselines200/            # Additional baseline implementations
│   ├── od_unified_test_v2/      # Frozen Porto test evaluation
│   ├── porto_followups_od_v3/   # Follow-up experiments
│   ├── ablations/               # Training ablations
│   ├── train.py
│   ├── precompute_features.py
│   └── requirements.txt
├── cities_native_v3/            # Beijing and San Francisco preparation
└── cities_completion_v1/        # Two-city training and formal test queue
```

Some implementation names retain `anchor` or `anchor_porto` for compatibility with existing configurations and checkpoints; they refer to RouteTraj.

## Installation

The development environment uses Python 3.11 and PyTorch 2.6.0 with torchvision 0.21.0. Install PyTorch and torchvision for your CUDA environment, then install the remaining dependencies:

```bash
git clone https://github.com/lry063311/RouteTraj.git
cd RouteTraj/revision_v1/server/porto_v1
python -m pip install -r requirements.txt
```

GPU training and inference use PyTorch with CUDA. Data preparation and routing run on the CPU.

## Data and pretrained road encoder

Before training, prepare the city-specific trajectory arrays, road network, reference paths, data splits, and normalization statistics. The Porto preparation scripts are `prepare_routes.py` and `pack_dataset.py`; the two-city preprocessing entry point is `cities_native_v3/run_cities.py`.

The model loads the pretrained road encoder from:

```text
revision_v1/server/porto_v1/weights/shared_road_mae.pt
```

Place the required data and encoder weights at the paths specified by the configuration before running the commands below. Large datasets, feature caches, and trained checkpoints are stored separately from the source code.

## Training

From `revision_v1/server/porto_v1/`, prepare road features and train RouteTraj:

```bash
python precompute_features.py --data data/porto_production --out cache/porto_production --device cuda --batch-size 256
python train.py --config configs/anchor_porto.json --data data/porto_production --cache cache/porto_production --device cuda
```

To resume an interrupted run:

```bash
python train.py --config runs/anchor_porto/resolved_config.json --resume --device cuda
```

Training settings are controlled by the configuration file. Each run saves its resolved configuration and checkpoint. To reproduce a reported run, use its saved configuration rather than changing the defaults to match a desired result.

## Formal test evaluation

The Porto paper results use `od_unified_test_v2`, which contains the frozen test requests, metric protocol, and inference snapshot. With the original evaluation data, required checkpoints, and road-encoder weights restored, run:

```bash
python -m od_unified_test_v2.run --data /path/to/porto_production --raw-root /path/to/porto_raw --device cuda
```

Replace the two data paths with their local locations. The checkpoint locations and identities are specified in `od_unified_test_v2/assets/freeze_spec.json`; this entry point reproduces the archived comparison using those checkpoints. Newly trained weights require a separately configured evaluation run.

Outputs include per-method `metrics.json`, predictions, `test_main_table.csv`, and `summary.json`. The two-city training and formal test workflow is documented in `revision_v1/server/cities_completion_v1/README.md`.

## Acknowledgments

This project builds on RoadMAE, ControlTraj, DiffTraj, and other baseline implementations. Implementation provenance is recorded in `revision_v1/server/porto_v1/native_sources.json`. Please retain the applicable notices and licenses when using third-party components.

Road-network data are provided by **© OpenStreetMap contributors**. See the [OpenStreetMap copyright and license information](https://www.openstreetmap.org/copyright).
