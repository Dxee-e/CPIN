import pickle
import numpy as np
import matplotlib.pyplot as plt

# --- new imports ---
import argparse
from pathlib import Path
from matplotlib import rcParams
from matplotlib.lines import Line2D


def _set_acl_plot_style() -> None:
	# ggplot-like aesthetics + paper defaults
	plt.style.use("ggplot")
	rcParams.update(
		{
			"font.family": "Arial",
			"font.size": 12,
			"axes.titlesize": 13,
			"axes.labelsize": 12,
			"legend.fontsize": 11,
			"xtick.labelsize": 11,
			"ytick.labelsize": 11,
			"figure.dpi": 200,
			"savefig.dpi": 600,
			"axes.linewidth": 0.8,
			"grid.linewidth": 0.6,
			# Ensure axes/ticks are visible under ggplot style
			"axes.edgecolor": "#222222",
			"axes.labelcolor": "#222222",
			"xtick.color": "#222222",
			"ytick.color": "#222222",
			"text.color": "#222222",
		}
	)


def save_legend_only_png(
	out_png: Path,
	labels: tuple[str, str, str],
	colors: tuple[str, str, str],
	linewidth: float = 2.2,
) -> None:
	_set_acl_plot_style()

	c_blue, c_orange, c_green = colors
	l_base, l_cpin, l_gain = labels

	handles = [
		Line2D([0], [0], color=c_blue, lw=linewidth, linestyle="-", label=l_base),
		Line2D([0], [0], color=c_orange, lw=linewidth, linestyle="-", label=l_cpin),
		Line2D([0], [0], color=c_green, lw=linewidth, linestyle="--", label=l_gain),
	]

	fig = plt.figure(figsize=(3.5, 2.4))  # adjust for vertical layout
	ax = fig.add_subplot(111)
	ax.axis("off")

	leg = fig.legend(
		handles=handles,
		labels=[h.get_label() for h in handles],
		loc="center",
		ncol=1,  # <- vertical: 1 column, 3 rows
		frameon=True,
		fancybox=False,
		framealpha=1.0,
		borderpad=0.35,
		handlelength=2.2,
		columnspacing=1.2,
	)
	leg.get_frame().set_facecolor("white")
	leg.get_frame().set_edgecolor("#222222")
	leg.get_frame().set_linewidth(0.8)

	out_png.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(out_png, bbox_inches="tight", pad_inches=0.08, dpi=600)  # opaque by default
	plt.close(fig)


def plot_cumulative_entropy(
	entropy_baseline: np.ndarray,
	entropy_cpin: np.ndarray,
	out_pdf: Path,
	out_png: Path | None = None,
	title: str | None = None,
	legend_png: Path | None = None,
) -> None:
	_set_acl_plot_style()

	entropy_baseline = np.asarray(entropy_baseline, dtype=float).reshape(-1)
	entropy_cpin = np.asarray(entropy_cpin, dtype=float).reshape(-1)
	T = min(len(entropy_baseline), len(entropy_cpin))
	if T == 0:
		raise ValueError("Empty entropy sequences.")
	entropy_baseline = entropy_baseline[:T]
	entropy_cpin = entropy_cpin[:T]

	delta = entropy_baseline - entropy_cpin

	cum_base = np.cumsum(entropy_baseline)
	cum_cpin = np.cumsum(entropy_cpin)
	cum_gain = np.cumsum(delta)

	t = np.arange(1, T + 1)

	# Paper palette (given)
	c_green = "#AABA82"
	c_blue = "#79A9D0"
	c_orange = "#ECC19B"
	c_green_axis = "#5E6A3E"  # darker green for right y-axis visibility

	fig, ax = plt.subplots(figsize=(6.2, 3.6))  # ACL-ish single-column friendly

	# Left y-axis: cumulative entropy
	l1, = ax.plot(t, cum_base, label="Baseline (cumulative entropy)", color=c_blue, linewidth=2.2)
	l2, = ax.plot(t, cum_cpin, label="CPIN (cumulative entropy)", color=c_orange, linewidth=2.2)

	ax.set_xlabel("Time step")
	ax.set_ylabel("Cumulative entropy")
	if title:
		ax.set_title(title)

	# Make left/bottom axes visible and readable
	for spine in ["left", "bottom"]:
		ax.spines[spine].set_visible(True)
		ax.spines[spine].set_color("#222222")
		ax.spines[spine].set_linewidth(0.9)
	for spine in ["top", "right"]:
		ax.spines[spine].set_visible(False)
	ax.tick_params(axis="both", colors="#222222", width=0.8, length=3.5)

	# Right y-axis: cumulative gain (ΔH)
	ax2 = ax.twinx()
	l3, = ax2.plot(
		t,
		cum_gain,
		label="CPIN gain (cumulative ΔH)",
		color=c_green,
		linewidth=2.2,
		linestyle="--",
	)
	ax2.set_ylabel("Cumulative ΔH", color=c_green_axis)
	ax2.tick_params(axis="y", colors=c_green_axis, width=0.9, length=3.5)

	# Keep right spine visible (for the second axis)
	ax2.spines["right"].set_visible(True)
	ax2.spines["right"].set_color(c_green_axis)
	ax2.spines["right"].set_linewidth(1.1)
	ax2.spines["top"].set_visible(False)

	# Make it look more like paper figures
	ax.margins(x=0.01)
	fig.tight_layout()

	# Save PDF first (without legend)
	out_pdf.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(out_pdf, bbox_inches="tight")

	# Now add legend for PNG and legend PNG
	if out_png is not None or legend_png is not None:
		# Legend (combine both axes)
		handles = [l1, l2, l3]
		labels = [h.get_label() for h in handles]
		leg = ax.legend(
			handles,
			labels,
			frameon=True,
			fancybox=False,
			framealpha=1.0,
			borderpad=0.4,
			loc="best",
		)
		leg.set_zorder(10)
		leg.get_frame().set_facecolor("white")
		leg.get_frame().set_edgecolor("#222222")
		leg.get_frame().set_linewidth(0.8)

		# Re-tighten layout after adding legend
		fig.tight_layout()

		if out_png is not None:
			out_png.parent.mkdir(parents=True, exist_ok=True)
			fig.savefig(out_png, bbox_inches="tight", dpi=600)

		if legend_png is not None:
			save_legend_only_png(
				out_png=legend_png,
				labels=(
					"Baseline (cumulative entropy)",
					"CPIN (cumulative entropy)",
					"CPIN gain (cumulative ΔH)",
				),
				colors=(c_blue, c_orange, c_green),
				linewidth=2.2,
			)

	plt.close(fig)


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--pkl", type=str, default="causality_records.pkl")
	parser.add_argument("--out", type=str, default="fig_cumulative_entropy.pdf")
	parser.add_argument("--out_png", type=str, default=None)
	parser.add_argument("--legend_png", type=str, default="fig_cumulative_entropy_legend.png")
	parser.add_argument("--title", type=str, default=None)
	args = parser.parse_args()

	with open(args.pkl, "rb") as f:
		data = pickle.load(f)

	entropy_original = np.array(data["entropy_original"])
	entropy_pn = np.array(data["entropy_pn"])

	out_pdf = Path(args.out)
	out_png = Path(args.out_png) if args.out_png else None
	legend_png = Path(args.legend_png) if args.legend_png else None

	plot_cumulative_entropy(
		entropy_baseline=entropy_original,
		entropy_cpin=entropy_pn,
		out_pdf=out_pdf,
		out_png=out_png,
		title=args.title,
		legend_png=legend_png,
	)


if __name__ == "__main__":
	main()

