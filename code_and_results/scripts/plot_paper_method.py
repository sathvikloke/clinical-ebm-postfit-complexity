import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


SOURCE_PATHS = (
    "configs/public_selection_v8.json",
    "src/ecg_smart_attenuation_v5/profiles.py",
    "src/ecg_smart_attenuation_v5/components.py",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root, output):
    output.mkdir(parents=True, exist_ok=True)
    sources = []
    for name in SOURCE_PATHS:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        sources.append({"path": name, "sha256": digest(path)})
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "svg.fonttype": "none",
        "svg.hashsalt": "interaction-attenuation-method-v1",
        "axes.unicode_minus": False,
    })
    fig = plt.figure(figsize=(7.2, 4.0), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 7.2), ylim=(0, 4.0))
    ax.axis("off")
    navy = "#203746"
    teal = "#167A80"
    gray = "#52626B"
    xs = [0.15, 1.91, 3.67, 5.43]
    width = 1.62
    height = 1.15
    top_y = 2.52
    bottom_y = 0.53
    bounds = []

    def label(x, y, value, **kwargs):
        return ax.text(x, y, value, color=navy, **kwargs)

    def box(index, y, title, body, fill="#F0F7F7", line=teal):
        x = xs[index]
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                     boxstyle="round,pad=0.01,rounding_size=0.035",
                     linewidth=0.85, edgecolor=line, facecolor=fill))
        title_lines = title.count("\n") + 1
        title_y = y + height - 0.17
        label(x + width / 2, title_y, title, ha="center", va="top",
              fontsize=9.1, weight="bold", linespacing=1.22)
        body_y = y + height - (0.43 if title_lines == 1 else 0.59)
        label(x + width / 2, body_y, body, ha="center", va="top",
              fontsize=8.65, linespacing=1.38)
        bounds.append({"title": title.replace("\n", " "),
                       "x": x, "y": y, "width": width, "height": height})

    def arrow(start, end, color=navy, **kwargs):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                     mutation_scale=10, linewidth=1.0, color=color,
                     shrinkA=1.8, shrinkB=2, **kwargs))

    label(0.15, 3.91, "A   TRAINING AND SELECTION", ha="left", va="top",
          fontsize=9.8, weight="bold")
    box(0, top_y, "Training set T", "Group-aware folds\nFull or half training")
    box(1, top_y, "Out-of-fold profiles", "$z_\\alpha=m+\\alpha i$\n$\\alpha\\in\\{0,.25,.5,.75,1\\}$\nFive edits; shared models")
    box(2, top_y, "Nested loss estimates", "Inner OOF inside T \\ Vj\nSigmoid per α; score Vj\nVj excluded upstream")
    box(3, top_y, "Choose one α", "SMART: minimum loss\nOther tasks: paired\nallowance toward α = 1")
    for i in range(3):
        arrow((xs[i] + width, top_y + height / 2),
              (xs[i + 1], top_y + height / 2))

    label(0.15, 1.96, "B   FIXED FINAL PROFILES AND EVALUATION", ha="left",
          va="top", fontsize=9.8, weight="bold")
    box(0, bottom_y, "Final parent\nand five sigmoids", "Parent fitted once on T\nSigmoids use original\nT-wide OOF profiles")
    box(1, bottom_y, "Freeze five profiles", "Same parent, calibrators\nand cutoffs across all\nselection rules")
    box(2, bottom_y, "Reuse chosen profile", "No refit for a selector\nAliases share predictions\nand fixed cutoffs")
    box(3, bottom_y, "Evaluate", "Outer-fold records or\nSMART geographic data\nNo fitting or retuning", fill="#F3F5F7", line=gray)
    for i in range(3):
        arrow((xs[i] + width, bottom_y + height / 2),
              (xs[i + 1], bottom_y + height / 2))

    ax.plot([0.96, 0.96], [2.52, 2.18], color=gray, linewidth=0.85)
    ax.plot([0.96, 0.08, 0.08, 0.96], [2.18, 2.18, 1.78, 1.78],
            color=gray, linewidth=0.85)
    arrow((0.96, 1.78), (0.96, 1.68), color=gray)
    ax.plot([6.24, 6.24, 4.48], [2.52, 2.22, 2.22], color=teal, linewidth=1.0)
    arrow((4.48, 2.22), (4.48, 1.68), color=teal)
    label(5.49, 2.26, "selected α only", ha="center", va="bottom",
          fontsize=8.3)
    label(0.15, 0.29, "m: stored intercept + main effects    i: stored pair-term sum    OOF: out-of-fold",
          fontsize=8.2, va="center")
    label(0.15, 0.10, "Evaluation rows do not fit the model, calibrators, selector or cutoffs in the specified run.",
          fontsize=8.2, va="center")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    text_extents = []
    for item in ax.texts:
        bounds_px = item.get_window_extent(renderer=renderer)
        if bounds_px.x0 < -0.5 or bounds_px.y0 < -0.5 or bounds_px.x1 > fig.bbox.width + 0.5 or bounds_px.y1 > fig.bbox.height + 0.5:
            raise ValueError(f"Text extends outside figure: {item.get_text()}")
        text_extents.append({"text": item.get_text(), "bounds_px": list(bounds_px.bounds)})
    paths = []
    for suffix in ("svg", "png", "pdf"):
        path = output / f"method_diagram.{suffix}"
        metadata = {"Date": None} if suffix == "svg" else {"CreationDate": None, "ModDate": None} if suffix == "pdf" else {}
        fig.savefig(path, dpi=300, facecolor="white", metadata=metadata)
        if suffix == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
        paths.append(path)
    plt.close(fig)
    caption = """# Methods diagram

**Figure 1. Attenuation, nested selection and final evaluation.** For each context training set T, group-aware out-of-fold (OOF) scores provide five profiles, z_alpha = m + alpha i, where m is the stored intercept plus main-effect contribution, i is the stored pair-term sum, and alpha belongs to {0, 0.25, 0.5, 0.75, 1}. For every held selection fold Vj, nested score generation and alpha-specific sigmoid fitting use only T without Vj; the sigmoid is then applied to the original clone's held scores on Vj. Held-fold losses select an alpha. The frozen SMART primary uses minimum mean calibrated loss; the other task primaries use the specified paired-allowance rule, which favors the largest eligible alpha. Other evaluated selectors are controls and are retained in the result tables.

The final parent is fitted once per context. Each of its five profiles has a final sigmoid fitted on the original T-wide OOF scores and a training-derived cutoff. All selection rules reuse these same final profiles, calibrators and cutoffs; selecting an alpha does not retrain a parent or create a new calibrator. Identical choices give exact prediction aliases. Separate outer-fold records or SMART geographic records are used for evaluation, without fitting or retuning on their outcomes during that run. SMART's geographic outcomes had been examined in prior development, so this separation is not a claim of previously untouched confirmation.

The legacy calibrated selector excludes Vj from its sigmoid targets directly, but some upstream score producers were trained using Vj. Nesting removes that indirect ancestry and also changes inner-model training size from approximately two thirds to four ninths of T. The comparison therefore does not isolate label-ancestry removal as a causal mechanism. Correct separation remains necessary to the specified nested estimate even when additional predictive improvement is not established.

Alpha 1 denotes GLOBAL; alpha 0 removes this parent's stored pair contributions and is not equivalent to fitting a separate additive model. RAW pair tables can contain lower-order effects and are not biologically pure interactions. Sigmoid calibration is profile-specific and can rescale the final main-effect contribution; it uses the implemented clipped-logit convention. The diagram describes the recorded design, not new experimental execution or clinical utility.

**Export:** 7.2 × 4.0 inches; editable-text SVG, vector PDF and 300-dpi PNG (2160 × 1200 pixels). The long caption can be shortened for the four-page manuscript provided the exposure, shared-profile and ancestry qualifications remain in its methods or limitations.

**Rebuild:** `python scripts/plot_paper_method.py`
"""
    notes = output / "method_diagram_notes.md"
    notes.write_text(caption)
    paths.append(notes)
    manifest = {
        "figure": "method_diagram",
        "dimensions_inches": [7.2, 4.0],
        "png_dpi": 300,
        "source_files": sources,
        "script": {"path": "scripts/plot_paper_method.py", "sha256": digest(Path(__file__))},
        "matplotlib_version": matplotlib.__version__,
        "outputs": [{"path": str(p.relative_to(root)), "sha256": digest(p), "bytes": p.stat().st_size} for p in paths],
        "new_model_fits": 0,
        "new_outcome_analysis": False,
        "text_within_canvas": True,
        "boxes": bounds,
        "text_bounds": text_extents,
    }
    (output / "method_diagram_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"figure": "method_diagram", "outputs": [str(p.relative_to(root)) for p in paths], "text_within_canvas": True}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / "results/paper/figures"
    build(root, output)


if __name__ == "__main__":
    main()
