"""Copy 20 random clips per class to data/listening/ with a notes sheet."""
import numpy as np
import soundfile as sf

from ml_project import data

out = data.ROOT / "data" / "listening"
out.mkdir(parents=True, exist_ok=True)
notes = out / "notes.csv"
if notes.exists():
    raise SystemExit(f"{notes} already exists; delete it first to start over")
t, a = data.load("dad")
rng = np.random.default_rng(0)
rows = []
for label, name in ((1, "drone"), (0, "background")):
    for n, i in enumerate(sorted(rng.choice(np.flatnonzero(t.label == label), 20, replace=False))):
        x = data.to_float(a[i])
        f = f"{name}_{n:02d}.wav"
        sf.write(out / f, x, data.SR)
        flags = [w for w, bad in (("very quiet", x.std() < 0.003), ("clipping", (abs(x) > .999).mean() > .001)) if bad]
        rows.append([f, name, t.clip_id[i], " + ".join(flags)])
notes.write_text("file,label,clip_id,auto_flag,sounds_right(y/n),comment\n" + "".join(",".join(r) + ",,\n" for r in rows))
print("wrote", len(rows), "clips to", out)
print("flagged:", [(r[0], r[3]) for r in rows if r[3]])
