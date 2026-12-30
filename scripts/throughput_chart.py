#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Draws the README throughput charts from the tables in docs/BENCHMARKS.md.

    python3 scripts/throughput_chart.py            # after updating the table in BENCHMARKS.md
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "BENCHMARKS.md"
OUT = ROOT / "docs" / "images" / "throughput"


def table_cells(heading):
    text = DOC.read_text(encoding="utf-8")
    start = text.index(heading)
    rows = []
    for line in text[start:].splitlines():
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
        elif rows:
            break  # the first table after the heading only
    return rows[0], rows[2:]


def read_table():
    """Returns {(profile, backend): [gpu1, gpu2, both]}, the GPU column names, and the CPU rows."""
    header, rows = table_cells("## Throughput")
    gpus = header[2:]
    data, cpu = {}, {}
    for cells in rows:
        profile = cells[0].split()[0]  # "4K" / "2K"
        if cells[1].startswith("CPU"):
            cpu[profile] = (cells[1], float(cells[-1]))
            continue
        vals = [float(v) for v in cells[2:]]
        data[(profile, cells[1])] = vals
    return data, gpus, cpu


# Keep in step with the "Machine:" line in BENCHMARKS.md.
MACHINE = "AMD Ryzen 9 5900X (12 cores / 24 threads)  ·  NVIDIA RTX 3090 24 GB + RTX 5060 Ti 16 GB  ·  driver 615.78, CUDA 13.4"


def draw_nvidia():
    data, gpus, cpu = read_table()
    profiles = ["4K", "2K"]
    backends = ["CUDA", "Vulkan"]
    groups = [(p, b) for p in profiles for b in backends]
    colors = {"RTX 3090": "#4c72b0", "RTX 5060 Ti": "#55a868", "both": "#dd8452"}

    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    width = 0.26
    for gi, (p, b) in enumerate(groups):
        vals = data[(p, b)]
        for k, (gpu, v) in enumerate(zip(gpus, vals)):
            x = gi + (k - 1) * width
            label = gpu if gi == 0 else None
            ax.bar(x, v, width, color=colors.get(gpu, "#888"), label=label, zorder=3)
            ax.text(x, v + 4, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    for (p, (name, v)), style in zip(cpu.items(), (":", "--")):
        ax.axhline(v, color="#666", linestyle=style, linewidth=1, zorder=2,
                   label=f"CPU {p}: {v:.1f} fps ({name.split(',')[-1].strip()})")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{p} {b}" for p, b in groups])
    ax.set_ylabel("frames per second")
    fig.suptitle("GAIL throughput: DCI JPEG 2000 at 230 Mbit/s, 24 fps (gail-bench, frames preloaded)", fontsize=11,
                 y=0.98)
    ax.set_title(MACHINE, fontsize=9, color="#444", pad=6)
    ax.grid(axis="y", color="#ddd", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylim(0, max(max(v) for v in data.values()) * 1.15)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".svg"))
    fig.savefig(OUT.with_suffix(".png"))
    plt.close(fig)
    print(f"wrote {OUT}.svg and .png")


def draw_macos():
    header, rows = table_cells("## Mac mini M6")
    columns = [header.index("2K encode"), header.index("4K encode")]
    rates = {row[0]: [float(row[column]) for column in columns] for row in rows}
    backends = [
        ("CPU", "CPU", "#465977"),
        ("Vulkan via MoltenVK", "Vulkan / MoltenVK", "#007e77"),
        ("Vulkan via KosmicKrisp", "Vulkan / KosmicKrisp", "#6b4bb1"),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path", "svg.hashsalt": "gail-macos"})
    fig, ax = plt.subplots(figsize=(8.7, 4.25), dpi=175)
    fig.subplots_adjust(left=.12, right=.96, top=.77, bottom=.20)
    fig.text(.12, .925, "Mac mini M6 encoding throughput", color="#14243b", fontsize=18, weight="bold")
    fig.text(.12, .865, "DCI JPEG 2000 · Median of three runs with preloaded HDR frames", color="#4b5563", fontsize=9.5)
    fig.text(.12, .042, "230 Mbit/s at 24 fps. Dashed line marks 24 fps.", color="#4b5563", fontsize=9)

    width = .22
    for offset, (backend, label, color) in enumerate(backends, start=-1):
        bars = ax.bar([offset * width, 1 + offset * width], rates[backend], width * .86, label=label, color=color, zorder=3)
        ax.bar_label(bars, fmt="%.1f", padding=5, color="#1f2937", fontsize=9, zorder=6,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": .4})

    ax.set_xticks([0, 1], ["2K · 1998×1080", "4K · 3996×2160"])
    ax.set_ylabel("Frames per second", color="#4b5563")
    ax.set_xlim(-.58, 1.58)
    ax.set_ylim(0, max(max(values) for values in rates.values()) * 1.21)
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=5))
    ax.tick_params(axis="both", length=0, pad=7, labelcolor="#4b5563")
    ax.grid(axis="y", color="#e1e7ef", zorder=0)
    ax.axhline(24, color="#556274", ls="--", lw=1, zorder=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=3, borderaxespad=0, frameon=False, fontsize=9)
    path = OUT.with_name("macos-throughput.svg")
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)
    path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--macos-only", action="store_true", help="regenerate only the Mac mini chart")
    if not parser.parse_args().macos_only:
        draw_nvidia()
    draw_macos()
