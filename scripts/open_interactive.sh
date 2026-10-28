#!/bin/bash

# Queues a job for an interactive session and opens it when ready.

CLUSTER="donphan"

echo "Swapping to $CLUSTER."
module swap cluster/$CLUSTER > /dev/null 2>&1

echo "Creating job."
job_id=$(sbatch --parsable jobs/interactive-donphan.sh)
job_id="${job_id%%;*}"

cleanup() {
  echo "Ending the job."
  scancel "$job_id"
}
trap cleanup EXIT

echo "Queueing job."
squeue -j "$job_id" > /dev/null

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

echo "Opening interactive mode."
srun --jobid="$job_id" --overlap --pty bash -l
