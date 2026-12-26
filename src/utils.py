"""Small shared helpers: plotting style, I/O, timing."""
import json
import time
from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config as C  # noqa: E402


def set_style() -> None:
    """Thin marks, recessive grid, text in neutral inks (see dataviz rules)."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": C.TEXT_2, "axes.labelcolor": C.TEXT,
        "xtick.color": C.TEXT_2, "ytick.color": C.TEXT_2, "text.color": C.TEXT,
        "axes.grid": True, "grid.color": C.GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=C.PALETTE),
    })


def savefig(fig, name: str) -> None:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / f"{name}.png")
    plt.close(fig)


def save_table(df, name: str, index: bool = False) -> None:
    C.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES / f"{name}.csv", index=index)


def save_json(obj, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@contextmanager
def timer(label: str):
    t0 = time.time()
    print(f"[{label}] start", flush=True)
    yield
    print(f"[{label}] done in {time.time() - t0:.1f}s", flush=True)
