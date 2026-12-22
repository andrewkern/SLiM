"""Plot the continuous profile and separate stage measurements."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent / "results/gpu_profile"


def read(name):
    with (folder/name).open() as f:
        return list(csv.DictReader(f))


fig, (ax, bar) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
fig.subplots_adjust(left=.07, right=.98, bottom=.25, top=.77, wspace=.22)
fig.suptitle("SLiM GPU branch    /    WF selection and recombination    /    N = 10,000",
             x=.07, ha="left", color="#142f43", weight="bold", fontsize=15)
rows = read("continuous.csv")
x = [(int(r["tick"])-1000)/1000 for r in rows]
ax.set_title("Continuous run   ·   2,000-generation blocks", loc="left")
ax.plot(x, [float(r["wall_ms"]) for r in rows], label="Whole generation", color="#1c5285", lw=2)
ax.plot(x, [sum(float(r[k]) for k in ("fit_pack_ms", "fit_trip_ms", "fit_scatter_ms",
                                       "tally_pack_ms", "tally_trip_ms")) for r in rows],
        label="Both GPU paths including host packing", color="#b15517", lw=2)
ax.set(xlim=(0, 102), ylim=(0,None), xlabel="Generation (thousands)", ylabel="Wall time (ms per generation)")
ax.legend(frameon=False, fontsize=9)
ax.grid(axis="y", color="#dce4ed")
bar.set_title("GPU replay   ·   share of elapsed time", loc="left")
rows = read("summary.csv")
ys = [3, 2, 1, 0]
for i, row in enumerate(rows):
    wall = float(row["profile_wall_ms"])
    vals = [float(row["profile_"+key+"_ms"])*100/wall for key in ("offspring","fitness","registry")]
    vals.append(100-sum(vals))
    bars = bar.barh([y+.18-i*.36 for y in ys], vals, height=.33, color=["#148374","#194c7d"][i],
                    label=["After 20k","After 80k"][i])
    bar.bar_label(bars, fmt="%.1f%%", fontsize=9, padding=3)
bar.set_yticks(ys, ["Offspring", "Fitness", "Registry", "Other"])
bar.set_xlim(0, 58)
bar.set_xticks([])
bar.legend(frameon=False, ncol=2, fontsize=9, loc="lower right")
for a in (ax, bar):
    a.spines[["top","right","left"]].set_visible(False)
    a.tick_params(axis="y", length=0)
bar.spines["bottom"].set_visible(False)
fig.text(.07, .055, "Left panel uses one CPU-sampled simulation. Right panel averages three separately instrumented snapshots per age.",
         color="#46576b", fontsize=9)
fig.savefig(folder/"profile.png", dpi=160)
