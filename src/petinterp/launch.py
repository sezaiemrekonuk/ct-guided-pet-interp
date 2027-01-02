"""Launching runs on MareNostrum 5 (Slurm over ssh) and Colab (Google's colab CLI).

Runs on the laptop. MareNostrum has no way out to the internet, so everything reaches it from
here: code by git push, data and results by rclone between Drive and the transfer node, wheels and
model weights once by rsync. Drive stays the permanent copy. Colab works on Drive directly and
runs the unchanged 03_train notebook. docs/launching.md is the manual.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

import yaml

from petinterp import runtime as rt

REPO = rt.REPO
WORK = REPO / ".launch"  # gitignored: wheels, weights, Colab logs
DRY = False


class LaunchError(RuntimeError):
    """A problem the person has to fix; printed without a traceback."""


# ---------------------------------------------------------------- helpers

def sh(cmd: list[str], check: bool = True, capture: bool = False, always: bool = False, **kw):
    """Run a command. --dry-run prints it instead, unless `always` (a read that changes nothing)."""
    if DRY and not always:
        print("+", shlex.join(map(str, cmd)))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    try:
        r = subprocess.run([str(c) for c in cmd], text=True, capture_output=capture, **kw)
    except FileNotFoundError:
        raise LaunchError(f"{cmd[0]} is not installed; see docs/launching.md") from None
    if check and r.returncode:
        raise LaunchError(f"failed ({r.returncode}): {shlex.join(map(str, cmd))}\n{(r.stderr or '').strip()}")
    return r


def git(*args: str) -> str:
    return sh(["git", "-C", REPO, *args], capture=True, always=True).stdout.strip()


def settings() -> dict:
    f = REPO / "launch.local.yaml"
    if not f.exists():
        raise LaunchError("no launch.local.yaml: cp launch.local.example.yaml launch.local.yaml and edit it")
    s = yaml.safe_load(f.read_text(encoding="utf-8"))
    if "CHANGE_ME" in str(s.get("mn5")):
        s["mn5_todo"] = True
    return s


def exp_ids(entries: list[str]) -> dict[str, dict]:
    """exp_id -> config of every queue entry."""
    out = {}
    for rel in rt.queue(" ".join(entries)):
        cfg = yaml.safe_load((REPO / rel).read_text(encoding="utf-8"))
        if "model" not in cfg:
            raise LaunchError(f"{rel} is a data job; run it from its notebook in Colab")
        if cfg["exp_id"] != Path(rel).stem:
            raise LaunchError(f"{rel}: exp_id {cfg['exp_id']} differs from the file name")
        out[cfg["exp_id"]] = cfg
    return out


def commit() -> str:
    """HEAD, refused unless a run made from it can be traced (rule 1): clean and on GitHub."""
    if git("status", "--porcelain"):
        raise LaunchError("the working tree is dirty; commit first, or the run cannot go into the paper (rule 1)")
    sha = git("rev-parse", "HEAD")
    git("fetch", "-q", "origin")
    if not git("branch", "-r", "--contains", sha):
        raise LaunchError(f"{sha[:8]} is not on GitHub; push it first")
    return sha


# ---------------------------------------------------------------- MareNostrum 5

class MN5:
    def __init__(self, s: dict):
        if s.get("mn5_todo") or "mn5" not in s:
            raise LaunchError("fill in the CHANGE_ME fields of launch.local.yaml (mn5)")
        self.c = s["mn5"]
        self.base = self.c["base"].rstrip("/")
        self.root = f"{self.base}/PETInterp"

    def ssh(self, script: str, **kw):
        """A bash script on the login node, through a login shell so that `module` and Slurm exist."""
        return sh(["ssh", "-o", "BatchMode=yes", self.c["login"], f"bash -lc {shlex.quote(script)}"], **kw)

    def drive(self, rel: str) -> str:
        return self.c["drive_remote"] + rel

    def cluster(self, rel: str) -> str:
        return f"{self.c['cluster_remote']}{self.root}/{rel}"

    def files(self, remote: str) -> list[str]:
        """File names under an rclone path; a missing directory is empty, any other error is an error."""
        r = sh(["rclone", "lsf", "-R", "--files-only", remote], check=False, capture=True, always=True)
        if r.returncode not in (0, 3):  # 3: directory not found
            raise LaunchError(f"rclone cannot read {remote}\n{r.stderr.strip()}")
        return r.stdout.split("\n")

    def owner(self, exp_id: str) -> str | None:
        """Which site trains this run, according to Drive."""
        names = self.files(self.drive(f"runs/{exp_id}"))
        if "site.txt" in names:
            return sh(["rclone", "cat", self.drive(f"runs/{exp_id}/site.txt")], capture=True,
                      always=True).stdout.strip()
        return "colab (no site.txt)" if "checkpoints/last.pt" in names else None

    def jobs(self) -> dict[str, str]:
        """exp_id -> 'jobid state time reason' of my queued and running jobs."""
        out = self.ssh('squeue -u "$USER" -h -o "%j %i %T %M %R"', capture=True, always=True).stdout
        return dict(line.split(" ", 1) for line in out.splitlines() if " " in line)

    # -- commands

    def check(self, a) -> None:
        for host in (self.c["login"], self.c["transfer"]):
            sh(["ssh", "-o", "BatchMode=yes", host, "true"], capture=True, always=True)
            print(f"ok  ssh {host}")
        for name in ("drive_remote", "cluster_remote"):
            sh(["rclone", "lsf", "--max-depth", "1", self.c[name]], capture=True, always=True)
            print(f"ok  rclone {self.c[name]}")
        self.ssh(f"bsc_queues; bsc_quota; {self._module()}{self.c['python']} --version; "
                 f"ls -d {shlex.quote(self.base)}/* 2>/dev/null", check=False, always=True)

    def _module(self) -> str:
        # the python modules export PYTHONPATH and PYTHONHOME, which would mix the cluster's packages into
        # our venv and make pip skip what it finds there
        return f"module load {self.c['modules']} && unset PYTHONPATH PYTHONHOME && " if self.c["modules"] else ""

    def setup(self, a) -> None:
        """Directories, code repository, Python environment and model weights. Safe to repeat."""
        b = shlex.quote(self.base)
        self.ssh(f"mkdir -p {b}/PETInterp/runs {b}/logs {b}/code {shlex.quote(self.c['scratch'])} && "
                 f"{{ [ -d {b}/repo.git ] || git init -q --bare {b}/repo.git; }}")
        r = self.ssh(f"{self._module()}{self.c['python']} -c "
                     "'import sys; print(\"%d.%d\" % sys.version_info[:2])'", capture=True, always=True)
        version = r.stdout.split()[-1]
        if tuple(map(int, version.split("."))) < (3, 10):
            raise LaunchError(f"python {version} on the cluster is too old (3.10+): set mn5.modules")
        wheels, hf = WORK / "wheels", WORK / "hf"
        wheels.mkdir(parents=True, exist_ok=True)
        # uv resolves for Linux from a Mac; `pip download --platform` would evaluate the dependency
        # markers for macOS and silently leave out torch's CUDA libraries
        sh(["uv", "pip", "compile", "-q", REPO / "pyproject.toml", "--extra", "train", "--only-binary", ":all:",
            "--constraint", REPO / "scripts/mn5_constraints.txt", "--python-version", version,
            "--python-platform", "x86_64-manylinux_2_28", "--no-header", "-o", wheels / "requirements.txt"])
        tags = [x for t in ("2_28", "2_27", "2_24", "2_17") for x in ("--platform", f"manylinux_{t}_x86_64")]
        sh(["uv", "run", "-q", "--no-project", "--with", "pip", "python", "-m", "pip", "download", "-q", "--no-deps",
            "--only-binary=:all:", "--implementation", "cp", "--python-version", version, *tags,
            "--platform", "manylinux2014_x86_64", "-d", wheels, "-r", wheels / "requirements.txt"])
        for repo, rev in weights():
            sh(["uv", "run", "-q", "--no-project", "--with", "huggingface_hub", "python", "-c",
                "import sys; from huggingface_hub import snapshot_download as d; "
                "d(sys.argv[1], revision=sys.argv[2], allow_patterns=['config.json', 'model.safetensors'])",
                repo, rev], env={**os.environ, "HF_HOME": str(hf)})
        sh(["rsync", "-a", "--partial", wheels, hf, f"{self.c['transfer']}:{self.base}/"])
        self.ssh(f"set -e; cd {b}; {self._module()}{self.c['python']} -m venv venv; "
                 "venv/bin/pip install -q --no-index --find-links wheels -r wheels/requirements.txt; "
                 "venv/bin/python -c 'import torch, monai, SimpleITK; print(\"torch\", torch.__version__)'")
        print("setup done")

    def submit(self, a) -> None:
        exps = exp_ids(a.exp_ids)
        sha, queued = commit(), self.jobs()
        for e in exps:
            if e in queued:
                raise LaunchError(f"{e} is already in the queue: {queued[e]}")
            who = self.owner(e)
            if who not in (None, "mn5") and not a.takeover:
                raise LaunchError(f"{e} has been trained on {who}. If nothing is training it there any more, "
                                  "continue it here with --takeover")
        code = f"{self.base}/code/{sha}"
        sh(["git", "-C", REPO, "push", "-q", "-f", f"{self.c['login']}:{self.base}/repo.git",
            f"{sha}:refs/heads/launch"])
        # one checkout per commit, so a job that waits in the queue still runs the code it was sent with
        self.ssh(f"[ -d {shlex.quote(code)} ] || "
                 f"git -C {shlex.quote(self.base)}/repo.git worktree add -q --detach {shlex.quote(code)} {sha}")
        for rel in sorted({c[key] for c in exps.values() for key in ("processed", "degraded", "ct_native")
                           if key in c}):
            sh(["rclone", "copy", "--immutable", self.drive(rel), self.cluster(rel)])  # frozen data (rule 7)
        for e in exps:
            sh(["rclone", "rcat", self.drive(f"runs/{e}/site.txt")], input="mn5\n")
            sh(["rclone", "copy", "--update", "--exclude", "*.tmp", self.drive(f"runs/{e}"), self.cluster(f"runs/{e}")])
            qos, time = (self.c["debug_qos"], "02:00:00") if a.debug else (self.c["qos"], self.c["time"])
            r = self.ssh(shlex.join(
                ["sbatch", "--parsable", f"--account={self.c['account']}", f"--qos={qos}", f"--time={a.time or time}",
                 f"--job-name={e}", f"--output={self.base}/logs/{e}_%j.log", f"{code}/scripts/mn5_job.sh",
                 self.base, self.c["scratch"], sha, e, self.c["modules"]]), capture=True)
            if not DRY:
                print(f"submitted {e}: job {r.stdout.strip()} on {qos}, commit {sha[:8]}")

    def status(self, a) -> None:
        jobs = self.jobs()
        print("\n".join(f"{e}  {j}" for e, j in jobs.items()) or "no jobs in the queue")
        self.ssh(f"cd {shlex.quote(self.root)}/runs 2>/dev/null && for d in */; do "
                 '[ -f "$d/log.txt" ] && echo "$d $(tail -n 1 "$d/log.txt")"; done; true', always=True)

    def log(self, a) -> None:
        for e in exp_ids(a.exp_ids):
            self.ssh(f'f=$(ls -t {shlex.quote(self.base)}/logs/{e}_*.log 2>/dev/null | head -n 1); '
                     f'[ -n "$f" ] && echo "== $f" && tail -n {a.lines} "$f" || echo "{e}: no Slurm log yet"', always=True)

    def pull(self, a) -> None:
        """runs/ on the cluster -> Drive, plus results/<exp_id>/metrics*.json into the checkout."""
        ids = list(exp_ids(a.exp_ids)) if a.exp_ids else sorted(
            {n.split("/")[0] for n in self.files(self.cluster("runs")) if "/" in n})
        for e in ids:
            who = self.owner(e)
            if who not in (None, "mn5"):
                print(f"skipped {e}: it now belongs to {who}")
                continue
            src, dst = self.cluster(f"runs/{e}"), self.drive(f"runs/{e}")
            sh(["rclone", "copy", "--update", "--exclude", "*.tmp", "--exclude", "log.txt", src, dst])
            # a running job appends to log.txt while it is read, which rclone reports as an error
            sh(["rclone", "copyto", f"{src}/log.txt", f"{dst}/log.txt"], check=False, capture=True)
            names = self.files(src)
            done = "metrics.json" in names
            for n in names:  # test and val scores; not the copies kept before a re-scoring
                if fnmatch(n, "metrics*.json") and not n.endswith("_before_rescore.json"):
                    sh(["rclone", "copy", f"{src}/{n}", REPO / "results" / e])
            print(f"pulled {e}" + (": finished, results/ updated" if done else ": unfinished"))

    def cancel(self, a) -> None:
        queued = self.jobs()
        for e in exp_ids(a.exp_ids):
            if e not in queued:
                raise LaunchError(f"{e} is not in the queue")
            self.ssh(f"scancel {queued[e].split()[0]}")
            print(f"cancelled {e}")


def weights() -> list[tuple[str, str]]:
    """Every pinned Hugging Face (repo, revision) that a config names."""
    out = set()
    for f in (REPO / "configs").glob("*.yaml"):
        for v in yaml.safe_load(f.read_text(encoding="utf-8")).get("model", {}).values():
            if isinstance(v, dict) and "repo" in v:
                out.add((v["repo"], v["revision"]))
    return sorted(out)


# ---------------------------------------------------------------- Colab

DRIVE_CHECK = "import os; assert os.path.isdir('/content/drive/MyDrive'), 'Drive is not mounted'"
PENDING = "/content/pending_archive.txt"
ARCHIVE = f"import petinterp.runtime as rt; print(rt.archive_pending('{PENDING}', '/content/executed.ipynb'))"


class Colab:
    def __init__(self, s: dict):
        self.gpu = s.get("colab", {}).get("gpu", "A100")

    def exec(self, session: str, code: str, **kw):
        return sh(["colab", "exec", "-s", session, "--timeout", "300"], input=code, **kw)

    def check(self, a) -> None:
        sh(["colab", "version"], always=True)
        sh(["colab", "sessions"], always=True)

    def open(self, a) -> None:
        """New GPU session with Drive mounted. Google asks a person for the Drive consent."""
        if not sys.stdin.isatty() and not DRY:
            raise LaunchError("a person has to run this once per session, in a terminal: mounting Drive needs "
                              f"their consent\n  python scripts/launch.py colab open -s {a.session}")
        sh(["colab", "new", "-s", a.session, "--gpu", a.gpu or self.gpu, *(["--high-mem"] if a.high_mem else [])])
        sh(["colab", "drivemount", "-s", a.session])
        print(f"session {a.session} is open and costs compute units until it stops")

    def submit(self, a) -> None:
        exps = exp_ids(a.exp_ids)
        sha = commit()
        if sha != git("rev-parse", "origin/main"):
            raise LaunchError("Colab clones main from GitHub, and this checkout is not origin/main; merge first")
        env = {"PETINTERP_CONFIGS": ",".join(exps), "PETINTERP_DEFER_ARCHIVE": PENDING,
               "PETINTERP_TAKEOVER": "1" if a.takeover else "0"}
        self.exec(a.session, f"{DRIVE_CHECK}\nif os.path.exists('{PENDING}'): os.remove('{PENDING}')\n"
                             f"os.environ.update({env!r})\n", capture=True)
        d = WORK / "colab" / a.session
        cmd = [*(["caffeinate", "-i"] if shutil.which("caffeinate") else []), sys.executable,
               str(REPO / "scripts/launch.py"), "colab", "_watch", "-s", a.session, *(["--keep"] if a.keep else [])]
        if DRY:
            print("+", shlex.join(cmd), "&")
            return
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / "notebooks/pipeline/03_train.ipynb", d / "03_train.ipynb")
        with open(d / "log.txt", "w", encoding="utf-8") as f:
            subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"started {', '.join(exps)} in session {a.session}, commit {sha[:8]}; log: {d / 'log.txt'}")

    def _watch(self, a) -> None:
        """Background half of submit: run the notebook, archive it to Drive, release the VM.

        The VM is released only after a clean finish. If the laptop loses the connection, the
        kernel goes on training, and stopping the session would kill it.
        """
        d = WORK / "colab" / a.session
        r = sh(["colab", "exec", "-s", a.session, "--timeout", "0", "-f", d / "03_train.ipynb"], check=False)
        if r.returncode:
            raise LaunchError(f"the notebook failed or the connection dropped; the session is still open. Look at "
                              f"`colab status -s {a.session}` and runs/<exp_id>/log.txt on Drive, then stop it")
        sh(["colab", "upload", "-s", a.session, d / "03_train_output.ipynb", "/content/executed.ipynb"])
        self.exec(a.session, ARCHIVE)
        if not a.keep:
            sh(["colab", "stop", "-s", a.session])
        print("finished")

    def status(self, a) -> None:
        sh(["colab", "status", "-s", a.session], check=False, always=True)
        f = WORK / "colab" / a.session / "log.txt"
        print("\n".join(f.read_text(encoding="utf-8").splitlines()[-a.lines:]) if f.exists() else "nothing launched")

    def stop(self, a) -> None:
        sh(["colab", "stop", "-s", a.session])


# ---------------------------------------------------------------- command line

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="launch.py", description=__doc__.split("\n")[0])
    p.add_argument("--dry-run", action="store_true", help="print the commands that change something")
    sites = p.add_subparsers(dest="site", required=True)

    m = sites.add_parser("mn5").add_subparsers(dest="cmd", required=True)
    for name in ("check", "setup", "status"):
        m.add_parser(name)
    for name in ("submit", "log", "cancel", "pull"):
        m.add_parser(name).add_argument("exp_ids", nargs="*" if name == "pull" else "+")
    s = m.choices["submit"]
    s.add_argument("--debug", action="store_true", help="debug queue, 2 h: test the path, then submit again to resume")
    s.add_argument("--time", help="wall time, HH:MM:SS")
    s.add_argument("--takeover", action="store_true", help="continue a run that Colab started")
    m.choices["log"].add_argument("-n", "--lines", type=int, default=40)

    c = sites.add_parser("colab").add_subparsers(dest="cmd", required=True)
    c.add_parser("check")
    for name in ("open", "submit", "status", "stop", "_watch"):
        c.add_parser(name).add_argument("-s", "--session", default="petinterp")
    c.choices["open"].add_argument("--gpu")
    c.choices["open"].add_argument("--high-mem", action="store_true")
    c.choices["submit"].add_argument("exp_ids", nargs="+")
    c.choices["submit"].add_argument("--takeover", action="store_true", help="continue a run that MareNostrum started")
    for name in ("submit", "_watch"):
        c.choices[name].add_argument("--keep", action="store_true", help="leave the session open afterwards")
    c.choices["status"].add_argument("-n", "--lines", type=int, default=20)
    return p


def main(argv: list[str]) -> int:
    global DRY
    a = parser().parse_args(argv)
    DRY = a.dry_run
    try:
        getattr({"mn5": MN5, "colab": Colab}[a.site](settings()), a.cmd)(a)
    except (LaunchError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0
