"""Write deterministic synthetic inputs for both analysis designs."""
import argparse
import csv
from pathlib import Path
import numpy as np
from tools.sensitivity.sensitivity import E2, E3
from tools.tcc.tcc_choice import choice_probabilities


def generate(root, exp2):
    rng = np.random.default_rng(42)
    root.mkdir(exist_ok=True, parents=True)
    with (root/"trials.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["participant","condition","object","target","chosen"])
        for pair in (E2 if exp2 else E3):
            for c in pair:
                folder = root/"features"/c
                folder.mkdir(exist_ok=True, parents=True)
                for j in range(14 if exp2 else 5):
                    name = f"synthetic_{j:02d}"
                    theta = np.arange(10)*np.pi/5 + rng.normal(0,.15,10)
                    x = np.column_stack([np.cos(theta), np.sin(theta), np.full(10,1+j*.05)])
                    np.save(folder/(name+".npy"), x)
                    unit = x/np.linalg.norm(x, axis=1, keepdims=True)
                    probs = choice_probabilities(unit@unit.T, 2.4)
                    for pid in range(8):
                        for _ in range(1 if exp2 else 6):
                            t = rng.integers(10)
                            writer.writerow([pid,c,name,t,rng.choice(10,p=probs[t])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for label in ["e2","e3"]:
        generate(args.output/label, label=="e2")
