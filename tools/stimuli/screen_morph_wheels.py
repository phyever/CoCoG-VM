"""Report wheel diagnostics without deleting images or using behavioral data."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from tools.stimuli.wheel_quality import assess, I, J


def demos():
    t = I * 2 * np.pi / 10
    x = np.stack([np.cos(t), np.sin(t), np.ones(10)], axis=1)
    yield "regular", x
    for name in ("near_duplicate", "abrupt", "outlier"):
        v = x.copy()
        if name == "near_duplicate":
            v[2] = .99*x[1] + .01*x[2]
        elif name == "abrupt":
            v[[3, 7]] = v[[7, 3]]
        else:
            v[5] = [0, 0, -1]
        yield name, v


def image_paths(root, skipped=None):
    formats = {".png", ".jpg", ".jpeg", ".webp"}
    files = [p for p in root.rglob("*") if p.suffix.lower() in formats and p.is_file()]
    for folder in sorted({p.parent for p in files}):
        paths = [p for p in files if p.parent == folder and p.stem.isdigit()]
        empty = sorted(p.name for p in paths if not p.stat().st_size)
        if empty:
            if skipped is None:
                raise ValueError(f"Empty image files in {folder}: {empty}")
            skipped[folder.relative_to(root).as_posix()] = empty
            continue
        if sorted(int(p.stem) for p in paths) != list(range(10)):
            raise ValueError(f"Expected one image per index 0 through 9: {folder}")
        yield folder, sorted(paths, key=lambda p: int(p.stem))


def images(root, encoder, skipped=None):
    from PIL import Image
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    model = CLIPVisionModelWithProjection.from_pretrained(
        encoder, local_files_only=True, use_safetensors=True).eval()
    processor = CLIPImageProcessor()
    for folder, paths in image_paths(root, skipped):
        batch = []
        for path in paths:
            with Image.open(path) as im:
                batch.append(im.convert("RGB"))
        with torch.inference_mode():
            pixels = processor(images=batch, return_tensors="pt").pixel_values
            yield folder.relative_to(root).as_posix(), model(pixel_values=pixels).image_embeds.numpy()


def plot(folder, name, d):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    im = axes[0].imshow(d, cmap="viridis", vmin=0)
    axes[0].set(title="Cosine distance", xticks=I, yticks=I)
    fig.colorbar(im, ax=axes[0], shrink=.7)
    axes[1].plot(I, 1-d[I,J], "o-", color="#176d80")
    axes[1].set(xticks=I, xlabel="Starting image (9 wraps to 0)", ylabel="Adjacent cosine similarity")
    fig.suptitle(name)
    dest = folder/"plots"/(name+".png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=160)
    plt.close(fig)


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--input", type=Path)
    parser.add_argument("--kind", choices=["embedding","distance","similarity","images"], default="embedding")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--skip-empty", action="store_true", help="Log and skip wheels containing zero-byte files")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text()) if args.config else {}
    skipped = {}
    if args.demo:
        if args.kind != "embedding":
            parser.error("Demo uses embeddings.")
        wheels = demos()
    elif args.kind == "images":
        if not args.encoder:
            parser.error("Supply --encoder with a local CLIP checkpoint.")
        wheels = images(args.input, args.encoder, skipped if args.skip_empty else None)
    else:
        def arrays():
            for p in sorted(args.input.rglob("*.npy")):
                yield p.relative_to(args.input).with_suffix("").as_posix(), np.load(p, allow_pickle=False)
        wheels = arrays()
    metrics, flags, steps = [], [], []
    for name, x in wheels:
        m, issues, d = assess(x, "embedding" if args.kind == "images" else args.kind, **settings)
        metrics.append(dict(wheel=name, **m))
        flags.extend(dict(wheel=name, **row) for row in issues)
        steps.extend(dict(wheel=name, start=i, end=j, similarity=1-d[i,j]) for i,j in zip(I,J))
        if args.plot:
            plot(args.output, name, d)
    if not metrics:
        parser.error("No wheels found. Check the directory and input kind.")
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/"wheel_metrics.csv", metrics, list(metrics[0]))
    write_csv(out/"flags.csv", flags, ["wheel","reason","indices","value"])
    write_csv(out/"steps.csv", steps, list(steps[0]))
    summary = dict(wheels=len(metrics), flagged=sum(m["flags"] > 0 for m in metrics),
                   demo=args.demo, kind=args.kind, thresholds=settings, skipped_empty=skipped)
    (out/"summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
