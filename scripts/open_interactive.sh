#!/bin/bash

# Queues a job for an interactive session and opens it when ready.

CLUSTER="donphan"

echo module swap cluster/$CLUSTER
exit

# swap cluster
module swap cluster/$CLUSTER

# create job
job_id=$(sbatch --parsable jobs/interactive-donphan.sh)
job_id="${job_id%%;*}"

# queue job
squeue -j "$job_id"

# wait until job is ready
while :; do
    state=$(qstat -f "$job_id" 2>/dev/null |
            awk -F ' = ' '/job_state/ {print $2; exit}')

    [[ "$state" == "R" ]] && break
    [[ -z "$state" ]] && {
        echo "Job disappeared or finished before starting" >&2
        exit 1
    }

    sleep 10
done

# open interactive mode
srun --jobid="$job_id" --overlap --pty bash -l
