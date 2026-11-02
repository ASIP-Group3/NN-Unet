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

MAIL_TYPE="END"
MAIL_USER="Clement.Sinon@Ugent.be"

echo "Swapping to $CLUSTER."
module swap cluster/$CLUSTER

echo "Submitting job."
sbatch --mail-type="$MAIL_TYPE" --mail-user="$MAIL_USER" jobs/submission.sh
