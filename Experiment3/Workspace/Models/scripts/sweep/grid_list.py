"""Grid restricted/ordered by the tags in $GRID_TAGS_FILE (one tag per line).
Used by dispatch_v3.sh to give each machine its share of grid_selective."""

import os

from grid_selective import build_grid as _full


def build_grid():
    tags = [t.strip() for t in open(os.environ["GRID_TAGS_FILE"]) if t.strip()]
    by_tag = {g["tag"]: g for g in _full()}
    return [by_tag[t] for t in tags]  # KeyError on an unknown tag
