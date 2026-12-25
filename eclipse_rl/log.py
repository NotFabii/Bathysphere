"""Training log: one line per iteration in a CSV file, optionally also for TensorBoard."""
from __future__ import annotations

import csv
import os


class TrainLog:
    """log.csv in `folder`. Continuing a run at iteration `resume_at` keeps the lines up to there and drops later ones.

    Columns can change between runs of the same folder, e.g. with another reward: missing values stay empty.
    """

    def __init__(self, folder: str, resume_at: int = 0, tensorboard: bool = False):
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, "log.csv")
        self.columns: list[str] = []
        self.file = self.tb = None
        rows = []
        if os.path.exists(self.path):
            with open(self.path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if resume_at == 0 and rows:                     # a new run: never overwrite the old log
                k = 1
                while os.path.exists(old := os.path.join(folder, f"log_old{k}.csv")):
                    k += 1
                os.replace(self.path, old)
                rows = []
        self.rows = [r for r in rows if (r.get("iteration") or "").isdigit() and int(r["iteration"]) <= resume_at]
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter       # pip install tensorboard
            self.tb = SummaryWriter(folder, purge_step=resume_at + 1 if resume_at else None)

    def _rewrite(self, columns: list[str]):
        """Writes the file again with these columns, needed when new ones appear."""
        if self.file:
            self.file.close()
            with open(self.path, newline="", encoding="utf-8") as f:
                self.rows = list(csv.DictReader(f))
        tmp = self.path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, columns, restval="")
            w.writeheader()
            w.writerows(self.rows)
        os.replace(tmp, self.path)
        self.columns, self.rows = columns, []
        self.file = open(self.path, "a", newline="", encoding="utf-8")

    def write(self, iteration: int, info: dict):
        """info: result of train_iteration()."""
        row = {"iteration": iteration, **info}
        row = {k: float(f"{v:.6g}") if isinstance(v, float) else v for k, v in row.items()}
        if self.file is None or any(k not in self.columns for k in row):
            old = self.columns or [c for r in self.rows[:1] for c in r if c]
            self._rewrite(old + [k for k in row if k not in old])
        csv.DictWriter(self.file, self.columns, restval="").writerow(row)
        self.file.flush()
        if self.tb:
            for k, v in row.items():
                if k != "iteration":
                    self.tb.add_scalar(k, v, iteration)

    def close(self):
        if self.file:
            self.file.close()
            self.file = None
        if self.tb:
            self.tb.close()
