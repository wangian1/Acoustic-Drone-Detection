"""Download YAMNet's Keras weights and convert them to a torch state dict.

Run with: uv run --with h5py python scripts/convert_yamnet.py
"""
import urllib.request

import h5py
import numpy as np
import torch

from ml_project.models import YamnetDetector

URLS = {"yamnet.h5": "https://storage.googleapis.com/audioset/yamnet.h5",
        "yamnet_class_map.csv": "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"}


def convert(path):
    w, sd = {}, {}
    with h5py.File(path) as f:
        f.visititems(lambda k, v: w.__setitem__(k, np.array(v)) if hasattr(v, "shape") else None)

    def get(prefix, leaf):
        found = [k for k in w if k.startswith(prefix + "/") and k.endswith(leaf + ":0")]
        assert len(found) == 1, (prefix, leaf, found)
        return torch.tensor(w[found[0]])

    def layer(i, part, leaf, j, depthwise=False):
        k, bn = get(f"layer{i}/{part}", leaf), f"layer{i}/{part}/bn"
        sd[f"{j}.conv.weight"] = k.permute(2, 3, 0, 1) if depthwise else k.permute(3, 2, 0, 1)
        sd[f"{j}.bn.bias"] = get(bn, "beta")
        sd[f"{j}.bn.running_mean"], sd[f"{j}.bn.running_var"] = get(bn, "moving_mean"), get(bn, "moving_variance")
        sd[f"{j}.bn.weight"] = torch.ones_like(sd[f"{j}.bn.bias"])
        sd[f"{j}.bn.num_batches_tracked"] = torch.tensor(0)

    layer(1, "conv", "kernel", 0)
    for n, i in enumerate(range(2, 15)):
        layer(i, "depthwise_conv", "depthwise_kernel", 2 * n + 1, True)
        layer(i, "pointwise_conv", "kernel", 2 * n + 2)
    return {"net": sd, "head_w": torch.tensor(w["logits/logits/kernel:0"]).T,
            "head_b": torch.tensor(w["logits/logits/bias:0"])}


if __name__ == "__main__":
    folder = YamnetDetector.WEIGHTS.parent
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        if not (folder / name).exists():
            urllib.request.urlretrieve(url, folder / name)
    torch.save(convert(folder / "yamnet.h5"), YamnetDetector.WEIGHTS)
    print("wrote", YamnetDetector.WEIGHTS)
