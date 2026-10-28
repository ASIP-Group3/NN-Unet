#!/bin/bash

# Queues a job for an interactive session and opens it when ready.

CLUSTER="donphan"

# swap cluster
echo "Moving to $CLUSTER."
module swap cluster/$CLUSTER > /dev/null 2>&1

# create job
echo "Creating job."
job_id=$(sbatch --parsable jobs/interactive-donphan.sh)
job_id="${job_id%%;*}"

# exit trap
cleanup() {
  echo "Ending the job."
  scancel "$job_id"
}
trap cleanup EXIT

# queue job
echo "Queueing job."
squeue -j "$job_id" > /dev/null

# wait until job is ready
echo "Waiting for the job to be ready..."
while :; do
    state=$(qstat -f "$job_id" 2>/dev/null |
            awk -F ' = ' '/Job_State/ {print $2; exit}')

    [[ "$state" == "R" ]] && break
    [[ -z "$state" ]] && {
        echo "Job disappeared or finished before starting" >&2
        exit 1
    }

    sleep 10
done

# open interactive mode
echo "Opening interactive mode."
srun --jobid="$job_id" --overlap --pty bash -l

