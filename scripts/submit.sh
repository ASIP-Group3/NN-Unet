#!/bin/bash

# Script to submit current pipeline.

export CLUSTER="joltik"

export RUN_NAME="02-architecture-01"
export MODEL="nnunet"
export LOSS="baseline"
export OPTIMIZER="adam"
export PATCH_SIZE="64,64,64"
export BATCH_SIZE="2"
export LEARNING_RATE="0.001"

echo "Swapping to $CLUSTER."
module swap cluster/$CLUSTER

echo "Submitting job."
sbatch jobs/submission.sh

# squeue -u "$USER"
