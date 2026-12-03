"""
plotcache.py
============

Records the inputs of every figure so that all figures can be drawn by the single
script make_figures.py. The compute scripts call ``qp.fig_name(..., path_stem)``
exactly as before; the Recorder pickles the call to caches/B1608+656/plotargs/<stem>.pkl
instead of drawing.
"""
import os
import pickle

import _unified_path  # noqa: F401
from paths import CACHE_B1608


class Recorder:
    def __init__(self, directory=os.path.join(CACHE_B1608, "plotargs")):
        self.directory = directory
        os.makedirs(directory, exist_ok=True)

    def set_style(self):
        pass

    def __getattr__(self, name):
        if not name.startswith("fig_"):
            raise AttributeError(name)

        def record(*args, **kwargs):
            args = list(args)
            stem = None
            for k, a in enumerate(args):
                if isinstance(a, str) and ("figures" in a or a.startswith("fig")):
                    stem = os.path.basename(a); args[k] = stem
            if "path_stem" in kwargs:
                stem = os.path.basename(kwargs["path_stem"]); kwargs["path_stem"] = stem
            with open(os.path.join(self.directory, f"{stem}.pkl"), "wb") as fh:
                pickle.dump({"func": name, "args": args, "kwargs": kwargs}, fh)
            return [stem]
        return record
