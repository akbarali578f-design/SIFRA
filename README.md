# SIFRA

Posterior fingerprinting for user attribution of extracted image classifiers.

This is a naming-and-portability revision of the supplied server snapshot, not
an independently GPU-validated release. The SIFRA namespace, environment name,
entry points and configurable paths are standardized here. Model definitions,
fingerprint construction and attribution thresholds are retained.

## Layout

- `sifra/`: runtime package, formerly named `defenses` in the server framework.
- `sifra/victim/sifra_wrapper_v2.py`: SIFRA's upstream-assisted v2 wrapper.
- `sifra_revision_experiments_20261124/`: standalone 36-endpoint protocol.
- `scripts/`: replay, ablation and plotting entry points.
- `pretrainedmodels/`: third-party library, retaining its actual import name.
- `results/sifra_revision_20261124/v1/`: redacted historical reports.
- `environment/`: renamed server dependency records.

## Environment

The root `environment.yml` is the captured server environment with its name
changed to `sifra` and its machine-specific prefix removed. It targets Linux
and includes the recorded GPU stack; it is not a portable Windows lockfile.

```bash
conda env create -f environment.yml
conda activate sifra
cd /path/to/SIFRA
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export SIFRA_DATA_ROOT=/path/to/datasets
```

`environment/pip_freeze.txt` records Python dependencies. Local build URLs
were replaced by versions from the captured Conda export. PyTorch, NumPy,
torchvision, Pillow and other third-party packages keep their real names.
No dependency installation or GPU training is triggered by opening this folder.

## Standalone Protocol

The supplied `revision_config.json` is a relocated template. It points to a new
`results/reproduction/v1` directory so it cannot overwrite archived reports.
The model checkpoint and raw transfer set are not included. Supply your own
matching victim `params.json` and checkpoint, and an auditable raw transfer set.

```bash
cd /path/to/SIFRA
umask 077
python -c "from pathlib import Path; import secrets; p=Path('private/sifra.key'); p.parent.mkdir(exist_ok=True); p.open('x').write(secrets.token_hex(32))"
chmod 600 private/sifra.key
python sifra_revision_experiments_20261124/run_sifra_revision.py preflight --config sifra_revision_experiments_20261124/revision_config.json
```

Review configuration paths before execution. Preparation, smoke testing and
training require a GPU allocation. The scheduler resource declaration is an
example and must match the target cluster. Do not run training on a login node.

The template resolves paths relative to this project, not the current working
directory. Fresh keys produce new runs, not exact recreation of the archived
fingerprints. Historical keys were removed from distribution copies.

## Replay And Baselines

Submit jobs from the project root, for example `sbatch scripts/run_sifra_A3_sifra.sbt`.
Scripts locate this project or accept `SIFRA_ROOT` and `SIFRA_PYTHON` overrides.
Legacy replay scripts additionally require `SIFRA_SECRET` to match the user's
own models. They no longer contain the server's historical key constants.
Old result-directory names remain identifiers for the published experiment
conditions, not claims of a new run.

HoneyTunnel/Neural Honeytrace, DAWN, EWE, MEA-Defender, ModelGuard and model
architecture names identify upstream implementations or comparison methods.
They are not renamed to SIFRA. See `THIRD_PARTY_NOTICES.md`.

## Historical Results

The 36 reports, completion markers and summary are retained as data, without
recomputing experimental values. Host paths and key literals were redacted in
the distribution copies. Original configuration and source hashes are historical
identifiers and are not claimed to validate the relocated files. Do not use
these historical completion markers to resume or skip new training runs.
`RESULT_PROVENANCE.json` records the original file digests and redactions.
The original server archive remains separate and unmodified.

## Before Public Distribution

Upstream licensing scope still needs confirmation: the supplied snapshot did
not include its upstream license files. Attribution notices do not substitute
for redistribution permission. Do not treat a naming cleanup as a completed
license audit or as evidence of exclusive authorship of third-party code.
No new blanket license is applied to the combined tree.
