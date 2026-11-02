#!/bin/bash

# Script to submit current pipeline.

export CLUSTER="joltik"

export RUN_NAME="04-optimizer-01"
export MODEL="nnunet"
export LOSS="nnunet"
export OPTIMIZER="nnunet"
export LEARNING_RATE="0.01"
export BATCH_SIZE="2"
export PATCH_SIZE="64,64,64"

echo "Swapping to $CLUSTER."
module swap cluster/$CLUSTER

echo "Submitting job."
sbatch jobs/submission.sh

# squeue -u "$USER"
