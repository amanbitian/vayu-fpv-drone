"""CLI entry: python -m spatial3d.fpv.train --out DIR [--config cfg.json] [--flights DIR id1,id2].
Runs as a subprocess of the job worker so it can be cancelled and never blocks the web server."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import build
from .ppo import TrainConfig, train


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None, help="JSON file with TrainConfig fields")
    ap.add_argument("--flights-root", default=None)
    ap.add_argument("--flights", default="", help="comma separated flight ids used for imitation warm start")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg_d = json.loads(Path(a.config).read_text()) if a.config else {}
    cfg = TrainConfig(**{k: v for k, v in cfg_d.items() if k in TrainConfig.__dataclass_fields__})

    bc = None
    ids = [x for x in a.flights.split(",") if x]
    if ids and a.flights_root:
        X, Y, used = build(Path(a.flights_root), ids)
        print(f"Imitation data: {len(X)} samples from {len(used)} flights: {used}", flush=True)
        if len(X):
            bc = (X, Y)
        elif cfg.bc_epochs:
            print("No usable flights (too short or missing) - training from scratch.", flush=True)

    def progress(frac: float, msg: str) -> None:
        print(f"@@PROGRESS {frac:.4f} {msg}", flush=True)

    res = train(cfg, out, log=lambda m: print(m, flush=True), progress=progress, bc_data=bc)
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    ev, base = res["eval"], res["baseline_hover"]
    print(f"FINAL success {ev['success_rate'] * 100:.0f}% gates {ev['mean_gates']:.2f}/{ev['gates_total']} "
          f"crash {ev['crash_rate'] * 100:.0f}% (hover baseline: {base['mean_gates']:.2f} gates)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
