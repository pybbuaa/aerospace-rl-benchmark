"""Post-hoc 2x2 swap on rendezvous. Reuse the original two diagonal cells."""
import csv
import tempfile
from pathlib import Path
import torch
from scripts.e45_eval import evaluate, ROOT, SEEDS, N


def swap(seed):
    torch.set_num_threads(1)
    folder = ROOT / "rendezvous" / str(seed) / "bc_ppo"
    before, after = [torch.load(folder / name, map_location="cpu", weights_only=True)
                     for name in ("stage_0.pt", "checkpoint.pt")]
    key = "actor_state_dict"
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for weights, norm, label in ((before, after, "bc_weights_final_norm"),
                                     (after, before, "final_weights_bc_norm")):
            state = dict(weights)
            state[key] = {k: norm[key][k] if k.startswith("obs_normalizer.") else v
                          for k, v in weights[key].items()}
            path = Path(tmp) / (label + ".pt")
            torch.save(state, path)
            for tier in ("T0", "T1"):
                block = evaluate("rendezvous", "bc_ppo", seed, tier, checkpoint=path)
                for row in block:
                    row["arm"] = label
                rows.extend(block)
                print(label, tier, seed, sum(x["success"] for x in block), flush=True)
    assert len(rows) == 4*N
    with (folder / "norm_swap.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    for s in SEEDS:
        swap(s)
