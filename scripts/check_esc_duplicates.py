"""Find ESC-50 clips that share audio although their Freesound ids differ."""
import numpy as np
import pandas as pd
import torch

from check_mixed import DEV, N, fixed, whiten
from ml_project.data import RAW, ROOT, load_audio


def aligned_correlation(a, b):
    """Plain waveform correlation over the overlap at the best alignment."""
    A, B = np.fft.rfft(a, N), np.fft.rfft(b, N)
    W = np.fft.irfft(A * B.conj() / (np.abs(A) * np.abs(B) + 1e-9), N)
    lag = int(np.abs(W).argmax())
    lag = lag - N if lag > N // 2 else lag
    a, b = (a[lag:], b[:len(b) - lag]) if lag >= 0 else (a[:lag], b[-lag:])
    n = min(len(a), len(b))
    if n < 4000:
        return 0.0
    return float(abs(a[:n] @ b[:n]) / (np.linalg.norm(a[:n]) * np.linalg.norm(b[:n]) + 1e-9))


@torch.no_grad()
def main():
    m = pd.read_csv(RAW / "ESC-50" / "meta" / "esc50.csv")
    x = [fixed(load_audio(RAW / "ESC-50" / "audio" / f)) for f in m.filename]
    keep = [i for i, a in enumerate(x) if a.std() > 1e-4]
    m, x = m.iloc[keep].reset_index(drop=True), [x[i] for i in keep]
    F = torch.cat([whiten(x[i:i + 100]) for i in range(0, len(x), 100)])
    src, rows, null = m.src_file.to_numpy(), [], []
    for i in range(len(x)):
        for j in range(i + 1, len(x), 128):
            c = torch.fft.irfft(F[i] * F[j:j + 128].conj(), n=N)
            pk = (c.abs().amax(-1) / c.std(-1)).cpu().numpy()
            for k in np.flatnonzero((pk > 60) & (src[j:j + 128] != src[i])):
                rows.append((m.filename[i], m.filename[j + k], m.category[i], m.category[j + k],
                             src[i], src[j + k], round(float(pk[k]), 1)))
        if i % 10 == 0:            # control: reversed clip against a random batch
            r = whiten([x[i][::-1].copy()])
            sel = torch.randint(len(x), (128,), device=DEV)
            c = torch.fft.irfft(r * F[sel].conj(), n=N)
            null.append((c.abs().amax(-1) / c.std(-1)).max().item())
    t = pd.DataFrame(rows, columns=["a", "b", "cat_a", "cat_b", "src_a", "src_b", "peak"]).sort_values("peak")
    limit = max(null)
    print(f"highest chance peak {limit:.1f}; {len(t)} cross-id pairs above 60")
    # Whitening makes any two sharp clicks line up, so a peak is only a
    # candidate. A real duplicate must also agree as a plain waveform.
    pos = {f: i for i, f in enumerate(m.filename)}
    t["corr"] = [round(aligned_correlation(x[pos[a]], x[pos[b]]), 3) for a, b in zip(t.a, t.b)]
    print("correlation of candidates:", np.histogram(t["corr"], [0, .1, .2, .3, .5, .7, .9, 1.01]))
    t = t[t["corr"] > 0.5].sort_values("corr")
    t.to_csv(ROOT / "results" / "esc_duplicates.csv", index=False)
    print(len(t), "duplicate pairs, same category:", round(float((t.cat_a == t.cat_b).mean()), 3))
    print(t.to_string())


if __name__ == "__main__":
    main()
