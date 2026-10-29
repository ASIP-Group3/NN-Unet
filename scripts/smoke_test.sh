#!/bin/bash

# Perform a smoke test for the pipeline.

CLUSTER="donphan"

module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
source /data/gent/courses/2026/ASIP_E092841/input/P2_venv/$CLUSTER/bin/activate
export DATA_ROOT=/data/gent/courses/2026/ASIP_E092841/input/P2_nnUnet_data/Task01_BrainTumour

echo "Running the smoke test..."
python main.py --smoke-test --model nnunet
