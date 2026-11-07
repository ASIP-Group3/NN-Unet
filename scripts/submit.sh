#!/bin/bash

# Script to submit current pipeline.

export CLUSTER="accelgor"

export RUN_NAME="05-mirroring-batch-8"
export MODEL="nnunet"
export LOSS="nnunet"
export OPTIMIZER="nnunet"
export LEARNING_RATE="0.01"
export BATCH_SIZE="8"
export PATCH_SIZE="128,128,128"
export TTA_MIRRORING=1

export EPOCHS=100

MAIL_TYPE="END"
MAIL_USER="Clement.Sinon@Ugent.be"

echo "Swapping to $CLUSTER."
module swap cluster/$CLUSTER

echo "Submitting job."
sbatch --mail-type="$MAIL_TYPE" --mail-user="$MAIL_USER" jobs/submission.sh
