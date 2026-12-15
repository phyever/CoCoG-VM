"""Build named wheel cosine matrices from images or ordered feature arrays."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.io import savemat
from tools.stimuli.screen_morph_wheels import images
from tools.stimuli.wheel_quality import distances


def project(features, checkpoint, normalize):
    import torch
    import torch.nn.functional as F
    params = torch.load(checkpoint, weights_only=True, map_location="cpu")["parameters"]
    x = torch.as_tensor(features, dtype=torch.float32)
    if normalize:
        x = F.normalize(x, dim=-1)
    return F.leaky_relu(F.linear(x, params["proj.0.weight"].float(),
                                 params["proj.0.bias"].float())).detach().numpy()


def bundle(wheels):
    records = sorted(wheels, key=lambda pair: pair[0])
    if not records:
        raise ValueError("No complete wheels found")
    names = [name for name, _ in records]
    if len(set(names)) != len(names) or any(len(k.split("/")) != 2 for k in names):
        raise ValueError("Use unique condition/object identifiers")
    d = np.stack([distances(x) for _, x in records])
    groups = np.array([name.split("/")[0] for name in names])
    conditions = np.unique(groups)
    return dict(wheels=np.array(names), similarity=1-d, rdm=d, conditions=conditions,
                averages=np.stack([(1-d[groups == c]).mean(0) for c in conditions]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, help="Local CLIP image_encoder (enables image input)")
    parser.add_argument("--skip-empty", action="store_true")
    parser.add_argument("--projection", type=Path, help="Optional CoCoG-2 linear projection checkpoint")
    parser.add_argument("--normalize-input", action="store_true")
    parser.add_argument("--mat", action="store_true")
    args = parser.parse_args()
    if args.normalize_input and not args.projection:
        parser.error("--normalize-input requires --projection")
    if args.skip_empty and not args.encoder:
        parser.error("--skip-empty is for image mode")
    skipped = {}
    if args.encoder:
        source = images(args.input, args.encoder, skipped if args.skip_empty else None)
    else:
        source = ((p.relative_to(args.input).with_suffix("").as_posix(), np.load(p, allow_pickle=False))
                  for p in sorted(args.input.rglob("*.npy")))
    records = list(source)
    result = bundle(records)
    if args.projection:
        x = np.stack([x for _, x in records])
        y = project(x, args.projection, args.normalize_input)
        projected = bundle(zip([name for name, _ in records], y))
        for key in ("similarity", "rdm", "averages"):
            result["concept_" + key] = projected[key]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.suffix != ".npz":
        parser.error("Use an .npz output filename")
    np.savez_compressed(args.output, **result)
    if args.mat:
        savemat(str(args.output.with_suffix(".mat")), {
            k: v.astype(object) if v.dtype.kind == "U" else v for k,v in result.items()})
    info = dict(count=len(records), skipped_empty=skipped,
                encoder=args.encoder.name if args.encoder else "input arrays",
                projection=args.projection.name if args.projection else None,
                normalized_projection_input=args.normalize_input)
    args.output.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(f"{len(records)} wheels, {len(skipped)} incomplete folders skipped")


if __name__ == "__main__":
    main()
