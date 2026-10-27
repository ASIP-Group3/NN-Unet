#!/bin/bash

# Script to submit current pipeline.

CLUSTER="joltik"
NAME="01-augmentation"

module swap cluster/joltik
RUN_NAME=$NAME sbatch jobs/submission.sh
squeue -u "$USER"
