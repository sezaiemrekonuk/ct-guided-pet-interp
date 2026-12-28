# Launching runs

One command starts a run on MareNostrum 5 or on Colab, for a person or an agent:

| | MareNostrum 5 | Colab |
| --- | --- | --- |
| before the first run | `mn5 setup` | install the CLI |
| before each session | nothing | `colab open` (a person) |
| start | `mn5 submit EXP_ID ..` | `colab submit EXP_ID ..` |
| watch | `mn5 status`, `mn5 log EXP_ID` | `colab status` |
| results to Drive | `mn5 pull` | automatic |
| stop | `mn5 cancel EXP_ID` | `colab stop` |

All of them are `python scripts/launch.py ...`. With `--dry-run` right after `launch.py`, commands
that change something are printed instead of run. Both sites need a clean checkout; MareNostrum
accepts any commit that is on GitHub, Colab only the head of `main`.

## How the two sites differ

Colab mounts Drive and trains on it. MareNostrum has no way out to the internet, so the laptop is the
bridge:

    Drive (permanent copy)  <-- rclone on the laptop -->  /gpfs (working copy)  <-->  Slurm job

`submit` copies the frozen data and any earlier checkpoints there, and `pull` copies `runs/` back.
Nothing is written to the laptop's disk, but the bytes pass through its connection. If the laptop is
off, jobs go on and the results wait on the cluster. `/gpfs` may not be backed up, so pull often.

## MareNostrum, once

1. **ssh.** Two aliases in `~/.ssh/config`, then `ssh mn5` and `ssh mn5-transfer` once each, to accept
   the host keys. If the key has a passphrase, load it with `ssh-add` first: the launcher never prompts.

       Host mn5
         HostName alogin1.bsc.es
       Host mn5-transfer
         HostName transfer1.bsc.es
       Host mn5 mn5-transfer
         User YOUR_BSC_USERNAME
         IdentityFile ~/.ssh/id_ed25519

2. **Tools.** `brew install uv rclone` and `pip install pyyaml`.
3. **rclone.** Make [your own Google client id](https://rclone.org/drive/#making-your-own-client-id);
   the shared one is being retired. The folder id is the last part of the `PETInterp` folder's URL.

       rclone config create gdrive drive client_id=ID client_secret=SECRET scope=drive root_folder_id=FOLDER_ID
       rclone config create mn5 sftp host=transfer1.bsc.es user=YOUR_BSC_USERNAME \
         key_file=~/.ssh/id_ed25519 known_hosts_file=~/.ssh/known_hosts

   For a key with a passphrase, write `key_use_agent=true` instead of `key_file=...`.
4. **Settings.** `cp launch.local.example.yaml launch.local.yaml` and fill it in. `bsc_project list`,
   `bsc_queues` and `module avail python` on the cluster give the values.
5. `python scripts/launch.py mn5 check`, then `mn5 setup`. Setup builds the Linux environment for the
   cluster's Python and ships it with the CT-FM and CoralBay weights, about 8 GB in total. It is safe
   to repeat, and has to be repeated after a dependency or a pinned model changes.

Start with `mn5 submit EXP_ID --debug`. It uses the two-hour debug queue, and submitting the same run
again without `--debug` resumes it.

## Colab, once

`uv tool install google-colab-cli`, then `colab sessions` to sign in. `colab open` asks for the Drive
consent in the browser, so an agent cannot do it; everything after it an agent can. `submit` runs the
unchanged `03_train` notebook in the background, archives it to `runs/<exp_id>/notebook.html` and
releases the VM. If the notebook fails or the laptop loses the connection, the VM stays up, because the
run may still be going. Check it, then `colab stop`: an open session costs compute units.

Working in the browser with the `QUEUE` field still works as before.

## One run, one place

`runs/<exp_id>/site.txt` names the site that trains a run, because two sites would overwrite each
other's `last.pt`. `submit` and `train()` both check it. To move an unfinished run, stop it on the first
site (and `mn5 pull` if that was MareNostrum), then submit it on the other with `--takeover`. Runs
from before this file existed count as Colab's. A finished run can be evaluated anywhere.
