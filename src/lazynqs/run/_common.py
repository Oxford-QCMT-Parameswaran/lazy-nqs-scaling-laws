"""Where the drivers write their raw output.

Default layout:  runs/<model group>/<kind>/<problem>/<file>,  relative to the current directory (run the drivers from the
repository root) or to the folder in the environment variable LAZYNQS_RUNS.  Every driver also takes an explicit output folder.
"""
import os
from pathlib import Path

# model of lazynqs.models -> folder of runs/ (and of compute/, data/): the paper's pinned TFIM chain and the ANNNI chain
GROUPS = {'tfimpin': 'tfim_chain', 'tfim': 'tfim_chain', 'annni': 'annni'}


def runs_root():
    return Path(os.environ.get('LAZYNQS_RUNS', 'runs'))


def default_folder(model, kind):
    """runs/<group>/<kind> for a model of lazynqs.models (models without a group of their own use their name)."""
    return runs_root() / GROUPS.get(model, model) / kind


def log(s):
    print(s, flush=True)
