# Anchor — rules for agents

Research code: multi-step targets for latent world models (see `README.md`). Target venue: NeurIPS 2027.
Plans, decisions and progress live in Obsidian (`2 - Projects/Anchor.md`, `3 - Research/Anchor Your World Model in Reality.md`),
never in the repo: no `PLAN.md`, `TODO.md`, `docs/plans/` or other note files.

## Commands
- Setup: `uv sync` (Python 3.12, torch 2.8.0 pinned in `uv.lock`). Always `uv run`, never a bare `python`.
- `make test`, `make lint`, `make format`, `make theory` (numerical checks of the theory), `make paper`.
- Long runs: `uv run python -u … | tee logs/<name>.log` (without `-u` the log stays empty until the end).
- Checking processes over ssh: `pgrep -f "[r]un\.py …"` (a plain `run.py` matches the ssh command itself).

## Layout
- `src/anchor/`: what more than one experiment uses or what belongs to the method or theory (envs, models, losses, metrics, stats, tracking).
- `experiments/eNN_*/`: one experiment each — README, scripts, `results/` (checkpoints `*.pt` not in git). The protocol of an experiment stays in its scripts.
- `experiments/explore/`: exploratory pilots (not pre-registered); they import experiment code without changing it.
- `theory/`: one numerical check per statement; `theory/README.md` is the map. `paper/`: LaTeX draft (Tectonic).

## Experiment protocol
- Every experiment and pilot has a README written before it runs: hypotheses, predictions with tolerances, decision criteria, then results and the conclusion.
- Predictions, metrics, baselines and thresholds are fixed before any run and never changed after seeing results; a wrong one is rerun as a new step.
- Frozen designs (e.g. e03) are not changed; deviations are documented as new README sections.
- All jobs compared with each other run on one device; devices are never mixed within a stage.
- Results JSON carry metadata (commit, device, machine, times); local files are the source of truth.
- Correctness checks run before any result is reported.

## Writing
- English. Repo documents and notes are impersonal: no "the user", "(user)" or other subject ("Decided: …", "Reading: …"). ISO dates.

## Collaboration
- Hypotheses, predictions, derivations, the core code of each experiment, the first reading of results and the narrative are not delegated.
- Every action is announced with what and why before it is taken; writes, runs and starting or stopping jobs wait for approval.
- Commits are made only after explicit approval at each checkpoint.
- No pushes, history rewrites or destructive commands without explicit approval.

## Known pitfalls
- `.pt` files saved on the GPU hold CUDA tensors (M* weights in e03); load them on the Mac with `map_location="cpu"`.
- Run names contain `*` (M* variants), which Windows file systems reject: on the Windows server run under WSL2 (`SERVER.md`).
- e03 `evaluate.py` prints only at the end; an empty log during evaluation is expected.
