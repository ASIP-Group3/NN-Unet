# Bash Python and Slurm for the BraTS lab

Use this reference to find your files, select Python, and run work on the cluster. The usual order is **open a terminal → enter your project → request compute resources → activate the matching environment → run Python**. For full training, the supplied batch script handles the last steps for you.

## Where your commands run

A **node** is one computer; a **cluster** is a collection of compute nodes. A terminal runs commands on the computer hosting its shell. Run `hostname` to see that computer, and `pwd` to see your current folder.

| Name | Role in this lab |
| --- | --- |
| `gligar…` | Login node. Browse and edit files, set up W&B, submit and monitor jobs. Run training in a compute allocation. |
| `donphan` | Compute cluster for interactive debugging; shared A2 GPU. Use its matching `donphan` environment. |
| `joltik` | GPU compute cluster for training; the lab requests one V100 GPU. Use its matching `joltik` environment. |
| `doduo` | CPU compute cluster hosting the lab Jupyter notebook. Select **ASIP P2 (doduo CPU)** as the notebook kernel. |

`module swap cluster/joltik` selects the cluster for job submission; your shell stays on its current node. `srun` can start a shell inside an allocated job. Files under the course `/data` path are shared, but each shell has its own current folder and environment.

## Find and edit your files

Open [HPC OnDemand](https://login.hpc.ugent.be), then **Clusters → RHEL9 Login node Shell Access**. Replace `group01` below with your group. Run one command per line; do not type a prompt such as `$`.

```bash
COURSE=/data/gent/courses/2026/ASIP_E092841
cd "$COURSE/groups/group01/nn-unet-lab"
```

| Command | What it does |
| --- | --- |
| `pwd` / `hostname` | Show the current folder / computer. |
| `ls` / `ls -lah` | List files / include hidden files, sizes and details. |
| `cd jobs` / `cd ..` | Enter a subfolder / move up one folder. |
| `cd ~` / `cd -` | Go to your home / previous folder. |
| `mkdir -p reports` | Create a folder if needed. |
| `cp main.py main.py.bak` | Make a backup copy. |
| `nano jobs/submission.sh` | Edit; Ctrl+O, Enter saves; Ctrl+X exits. |
| `less jobs/submission.sh` | Read without editing; press `q` to leave. |

Paths starting with `/` are absolute; `jobs/submission.sh` is relative to `pwd`. Names are case sensitive. Use **Tab** to complete names and **↑** to recall commands. `#` starts a comment. `COURSE=...` stores a variable with no spaces around `=`; `"$COURSE"` inserts its value. Quotes keep a path together if it contains spaces.

## Give your subgroup access to the shared clone

**The student who cloned the repository must run this once**, on the login node, to give their course subgroup read and write access. Set the `cd` path to the actual shared checkout: the example below uses `group01/group01`; the other examples in this reference use `group01/nn-unet-lab`. Replace the group and repository folder as needed.

Run the whole block in Bash. It checks that the folder is a normal Git clone owned by a course subgroup, then changes only files and directories owned by the current student. Directories inherit the subgroup and default access permissions for new contents; existing files keep their executable permissions. If the subgroup check fails, stop and ask a TA.

```bash
set -e
cd /data/gent/courses/2026/ASIP_E092841/groups/group01/group01

# Stop unless this is a normal clone in a course subgroup.
test -d .git
shared_group="$(stat -c %G .)"
case "$shared_group" in
    gcourse_e092841_2026_sg_[0-9][0-9]) ;;
    *) echo "Unexpected group; stop and ask a TA."; exit 1 ;;
esac

student_user="$(id -un)"

# Share only files and directories owned by the current student.
find . -xdev -user "$student_user" \( -type f -o -type d \) \
    -exec chgrp "$shared_group" {} +

# Make directories writable and keep the subgroup on new contents.
find . -xdev -user "$student_user" -type d \
    -exec chmod g+rwx,g+s {} + \
    -exec setfacl -m d:u::rwx,d:g::rwx,d:m::rwx,d:o::--- {} +

# Share existing files, preserving their executable permissions.
find . -xdev -user "$student_user" -type f \
    -exec chmod g+rw {} +

# Trust this specific shared checkout and share future Git metadata.
git config --global --add safe.directory "$(pwd -P)"
git config --local core.sharedRepository group
```

The `safe.directory` setting applies only to the account running it. If another subgroup member sees Git's “dubious ownership” error, they should enter this checkout and run `git config --global --add safe.directory "$(pwd -P)"` in their own account.

## Understand Python and its environment

A module makes cluster software available; a virtual environment selects Python and its packages. Inside your allocated compute shell, load the module and activate the environment matching the cluster, as shown below. Activation applies to that shell; repeat it in a new shell. `which python` shows the selected interpreter; `deactivate` leaves the virtual environment. Use the supplied shared environments without installing packages into them.

`python main.py --epochs 50 --batch-size 2` means: run the file `main.py` with Python and pass two named arguments. The script parses these values to configure training. `--patch-size 64,64,64` is one comma-separated value. Use `--smoke-test true` for a quick check and `--smoke-test false` for full training. The option name contains a hyphen. After activation, `python main.py --help` lists the available arguments and defaults. Launch training only inside an allocated compute job.

Cluster paths and commands follow the lab README and scripts. Further reading: [Slurm commands](https://slurm.schedmd.com/quickstart.html) and [srun options](https://slurm.schedmd.com/srun.html).

<!-- PAGE BREAK -->

# Choose experiments with command line arguments

Most lab changes belong in **`src/data_loader.py`, `src/model.py`, `src/loss.py`, and `src/optim.py`**. `main.py` supplies the training loop and argument parser; you normally do not need to edit it for steps 1–4. Keep the shared validation split unchanged. Step 5 may need additional integration for your chosen idea.

The argument parser turns options such as `--model nnunet` into settings used by the training loop. In `jobs/submission.sh`, edit the **`options=(...)` block**, then save and submit. Implementing a function and selecting it are separate tasks:

| Lab change | Implementation and selection |
| --- | --- |
| Step 1 augmentation | Edit `src/data_loader.py`; the training transforms are used automatically. |
| Step 2 architecture | Implement `NNUNet` in `src/model.py`; select `--model nnunet`. |
| Step 3 loss | Implement `nnunet_loss` and auxiliary model outputs; select `--model nnunet --loss nnunet`. |
| Step 4 optimizer | Implement `build_nnunet_optimizer` in `src/optim.py`; select `--optimizer nnunet --learning-rate 0.01`. |

For example, writing a new loss in `src/loss.py` does **not** activate it while the script still passes `--loss baseline`. If you omit an optional argument, the parser uses its default: `--model basic`, `--loss baseline`, and `--optimizer adam`. Unchanged entries in the supplied script also keep their baseline values. Missing implementations do not fall back automatically; selecting unfinished code can fail. Use `python main.py --help` inside your compute environment to see all choices and defaults. Pass the same settings to interactive smoke tests as to the full run.

## Develop the next step while full runs queue

Keep **one interactive allocation** open and reuse it to debug lab steps 2–4. Usually this is donphan; the reserved joltik session during the lab works the same way with its matching environment. Run one smoke test at a time. Donphan has less GPU memory, so check step 4's final patch and batch size on joltik.

Once step 2 passes its smoke test, prepare its full 50-epoch run and submit it **from a second login-node terminal**. Keep the donphan shell open; you do not need to cancel it. Continue implementing and debugging step 3 there while step 2 waits or trains on joltik. Then submit step 3 and develop step 4. Full jobs can remain queued together and may run concurrently when resources allow. Give each a distinct `--run-name` and retain the required ablation order and settings.

**Preserve each run's code before submitting.** Slurm saves the submitted shell script and its argument values, but Python files are read from disk when the job starts. A queued joltik run may wait longer than it takes you to develop the next step. Use a separate saved code folder for each full run, as shown below, and leave it unchanged while queued and running. Continue development in `nn-unet-lab`.

## Request enough time without inflating the queue

Queue waiting time depends on demand, priority, and the resources you request, including time, CPUs, memory, and GPUs. Larger or longer requests can wait longer; shorter requests can fit available gaps. For this lab's standard settings, **two hours is sufficient for the baseline and steps 1–3**. Use **at least three hours for steps 4 and 5**, and allow longer for an extended final run or a more expensive configuration. This is a runtime limit, separate from the time waiting in the queue.

Override the script's 12-hour default at submission with `sbatch --time=02:00:00 jobs/submission.sh` for the baseline and steps 1–3, or `sbatch --time=03:00:00 jobs/submission.sh` for steps 4–5. You can instead edit `#SBATCH --time=...` in the script. Keep every comparison at **50 epochs**; only the optional final step 5 run may use more. Check measured runtime when extending it: Slurm stops a job at its time limit.

See the [Slurm submission reference](https://slurm.schedmd.com/sbatch.html) for saved scripts and time limits, and [HPC UGent queue guidance](https://docs.hpc.ugent.be/Linux/running_batch_jobs/#when-will-my-job-start) for scheduling factors.

<!-- PAGE BREAK -->

# Develop on donphan then train on joltik

Test your code interactively on donphan, then submit it for full training on joltik. Both clusters see the same saved course files.

## 1 Submit and enter a donphan job

**On the login node**, open **RHEL9 Login node Shell Access** and replace `group01` below. Submit and inspect the queue:

```bash
COURSE=/data/gent/courses/2026/ASIP_E092841
cd "$COURSE/groups/group01/nn-unet-lab"
module swap cluster/donphan
sbatch jobs/interactive-donphan.sh
squeue -u "$USER"
```

`sbatch` prints `Submitted batch job` followed by a number. Find that number in the **JOBID** column of `squeue`. **PD** means pending: repeat `squeue -u "$USER"` until your job's **ST** column is **R** (running).

**Only after confirming R**, copy your job number into the command below, replacing the example `12345678`, then run it separately:

```bash
srun --jobid=12345678 --overlap --pty bash -l
```

Submitting leaves you on the login node; `srun` opens an interactive shell inside the allocation. You are then on donphan. Keep the job number for cleanup later.

## 2 Activate Python inside the job

**Inside the donphan shell**, check the host and activate its environment. Set the paths again for this shell.

```bash
hostname
COURSE=/data/gent/courses/2026/ASIP_E092841
cd "$COURSE/groups/group01/nn-unet-lab"
module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
source "$COURSE/input/P2_venv/donphan/bin/activate"
which python
DATA_ROOT="$COURSE/input/P2_nnUnet_data/Task01_BrainTumour"
```

## 3 Edit smoke test and debug

Edit your current step, for example with `nano src/data_loader.py`; save and close the editor. Run Python **directly in the allocated shell**:

```bash
python main.py --data-root "$DATA_ROOT" --smoke-test true \
  --num-workers 0
```

The final `\` continues the command on the next line. This checks the whole pipeline for **two epochs on at most three patients**, with W&B offline. `--num-workers 0` keeps data loading in the main process for debugging. Add the settings you are testing, such as `--model nnunet` once implemented; defaults select the basic model.

On failure, read the traceback, fix the referenced code, save and rerun. To inspect one part, temporarily add `breakpoint()` there. Inside the active model's `forward`, for example, use `p x.shape` to inspect the input, `n` to step, `c` to continue or `q` to stop Python. Remove breakpoints and temporary prints, then pass the smoke test again. Repeat within the same allocation.

<!-- PAGE BREAK -->

## 4 Prepare the full run in a second terminal

**Leave the donphan shell open.** Open a second **RHEL9 Login node Shell Access** terminal. In this login shell, replace `group01`, select joltik and prepare the script:

```bash
COURSE=/data/gent/courses/2026/ASIP_E092841
cd "$COURSE/groups/group01/nn-unet-lab"
module swap cluster/joltik
nano jobs/submission.sh
```

In `options=(...)`, keep the model, loss, optimizer and patch settings you tested. For the lab's step 2 architecture comparison, set these entries and save:

```bash
  --run-name 02-architecture
  --model nnunet
  --loss baseline
  --epochs 50
  --smoke-test false
```

Keep the script's shared paths and **joltik** environment. On the login node, run `bash setup-wandb.sh` once per account and repository before full training. This creates `.wandb-project`, which the next command copies with the code.

Save this run in a **new folder** before developing the next step. From `nn-unet-lab`, copy only the code, job scripts and project name; the shared dataset and environments stay in place:

```bash
RUN_DIR="$COURSE/groups/group01/run-snapshots/02-architecture"
mkdir -p "$COURSE/groups/group01/run-snapshots"
mkdir "$RUN_DIR"
cp -r main.py src jobs .wandb-project "$RUN_DIR/"
cd "$RUN_DIR"
```

Use a new folder for every run. If `mkdir "$RUN_DIR"` says it already exists, choose another name before copying; never overwrite a queued or running run's files.

## 5 Submit and monitor joltik training

**On the login node, inside the saved run folder**, submit:

```bash
sbatch --time=02:00:00 jobs/submission.sh
squeue -u "$USER"
```

Copy the printed job number into `tail -f slurm-12345678.out`, replacing the example number. The log is created in this saved run folder when the job starts. If it does not exist yet, wait and retry. Ctrl+C stops watching; training continues. The script activates joltik's environment automatically; you do not need to enter the job. When it disappears from `squeue`, check the log for success or failure. To cancel this training job, use `scancel 12345678` with its actual ID.

Return to your **existing donphan terminal** to develop step 3 in `nn-unet-lab`. Repeat steps 4–5 with a new run name and saved folder for each completed lab step. Use at least `--time=03:00:00` for lab steps 4 and 5, with more time for an extended final run.

## 6 Release donphan when development is finished

Type `exit` inside the donphan shell. In that terminal, now back on the login node, run `module swap cluster/donphan` and `squeue -u "$USER"`. Find the **brats-debug** job and cancel it with `scancel 12345678`, replacing the example with its actual ID. `exit` alone leaves the allocation running. Release it when you no longer need it.

