"""20 more mixed_* drone clips to audit, with the answer key kept separate."""
import csv

import numpy as np
import pandas as pd
import soundfile as sf

from ml_project import data

out = data.ROOT / "data" / "listening_mixed"
if (out / "notes.csv").exists():
    raise SystemExit(f"{out} already exists; delete it first to start over")
out.mkdir(parents=True, exist_ok=True)
t, a = data.load("dad")
heard = {r["clip_id"] for r in csv.DictReader(open(data.ROOT / "data" / "listening" / "notes.csv"))}
esc = pd.read_csv(data.RAW / "ESC-50" / "meta" / "esc50.csv", dtype=str)
cat = {data.esc_group(s): c for s, c in zip(esc.src_file, esc.category)}
m = t[t.source_recording_id.str.startswith("mixed") & ~t.clip_id.isin(heard)]
# One clip per background sound, half bebop and half membo.
rng, used, pick = np.random.default_rng(1), set(), []
quota = {"dad:bebop": 10, "dad:membo": 10}
for i in rng.permutation(m.index):
    if quota[t.session[i]] and t.noise_parents[i] not in used:
        quota[t.session[i]] -= 1
        used.add(t.noise_parents[i])
        pick.append(i)
notes = "file,hear_a_drone(y/n/unsure),other_sound,comment\n"
key = "file,clip_id,background_mixed_in\n"
for n, i in enumerate(pick):
    f = f"mixed_{n:02d}.wav"
    x = data.to_float(a[i])
    sf.write(out / f, x * min(1, 0.9 / abs(x).max()), data.SR)
    notes += f"{f},,,\n"
    key += f"{f},{t.clip_id[i]},{' / '.join(cat[p] for p in t.noise_parents[i].split('|'))}\n"
(out / "notes.csv").write_text(notes)
(out / "answer_key.csv").write_text(key)
print(f"wrote {len(pick)} clips to {out}")
