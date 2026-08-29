import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


with open('causality_records.pkl', 'rb') as f:
	data = pickle.load(f)

# -------------------------
# Config (adjust as needed)
# -------------------------
token_id = 3
top_k_words = 8
proj_K = 512
arrow_n = 512             # (deprecated) kept for compatibility
arrow_min_dist = 0.15     # 位移太小不画
arrow_max_dist = 1.25     # 位移太大不画（避免“偏移过大”的箭头影响观感）
random_seed = 0
figsize = (13, 7.2)      # 单栏图更“长”一些（高度增大）

# Paper palette
COL_GREEN = "#AABA82"
COL_BLUE = "#79A9D0"
COL_ORANGE = "#ECC19B"
COL_RED = "#D28887"

logits_baseline = np.array(data['logits_original'][token_id]).squeeze(1).squeeze(0)  # (V,)
logits_cpin = np.array(data['logits_pn'][token_id]).squeeze(1).squeeze(0)           # (V,)

feat = np.array(data['feat'][token_id]).squeeze(0).squeeze(0)   # (D,)
noise = np.array(data['noise'][token_id]).squeeze(0).squeeze(0) # (D,)
x0 = feat.astype(np.float64, copy=False)
x1 = (feat + noise).astype(np.float64, copy=False)

from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

# -------------------------
# Plot helpers
# -------------------------
plt.style.use("ggplot")
plt.rcParams.update({
	"font.family": "Arial",
	"font.size": 12,
	"axes.titlesize": 13,
	"axes.labelsize": 12,
	"legend.fontsize": 11,
	"xtick.labelsize": 11,
	"ytick.labelsize": 11,
	"axes.unicode_minus": False,
})

def _softmax(logits: np.ndarray) -> np.ndarray:
	z = logits - np.max(logits)
	e = np.exp(z)
	return e / (np.sum(e) + 1e-12)

def _tok_str(tok_id: int) -> str:
	# decode([id])通常更接近“人看到的词”，但可能带空格；做一点清理
	s = tokenizer.decode([int(tok_id)], skip_special_tokens=False)
	s = s.replace("\n", "\\n")
	return s.strip() if s.strip() else f"<id:{tok_id}>"

def draw_word_star(ax, logits: np.ndarray, title: str, top_k: int = 8, center_color: str = COL_BLUE, leaf_color: str = COL_GREEN):
	p = _softmax(np.asarray(logits, dtype=np.float64))
	ids = np.argsort(p)[::-1][:top_k]
	center_id = int(ids[0])
	leaf_ids = [int(i) for i in ids[1:]]

	center_label = _tok_str(center_id)
	leaf_labels = [_tok_str(i) for i in leaf_ids]

	ax.set_title(title)  # use rcParams axes.titlesize
	ax.set_axis_off()

	n_leaf = max(1, len(leaf_ids))
	angles = np.linspace(0, 2 * np.pi, n_leaf, endpoint=False)
	r = 1.0
	leaf_xy = np.c_[r * np.cos(angles), r * np.sin(angles)]
	center_xy = np.array([0.0, 0.0])

	ps = p[ids]
	ps = (ps - ps.min()) / (ps.max() - ps.min() + 1e-12)
	sizes = 260 + 1400 * (ps ** 0.75)

	# edges
	for (x, y) in leaf_xy:
		ax.plot([center_xy[0], x], [center_xy[1], y], linewidth=1.0, alpha=0.55, color="0.35")

	# nodes
	ax.scatter([center_xy[0]], [center_xy[1]], s=[sizes[0]], color=center_color, zorder=3, edgecolors="white", linewidths=0.8)
	ax.scatter(leaf_xy[:, 0], leaf_xy[:, 1], s=sizes[1:], color=leaf_color, zorder=3, edgecolors="white", linewidths=0.8)

	# labels: increase candidate word font sizes
	ax.text(center_xy[0], center_xy[1], center_label, ha="center", va="center", fontsize=12, color="black")
	for (x, y), lab in zip(leaf_xy, leaf_labels):
		ax.text(x, y, lab, ha="center", va="center", fontsize=11, color="black")

	ax.set_xlim(-1.25, 1.25)
	ax.set_ylim(-1.25, 1.25)

def draw_feat_noise(ax, x0: np.ndarray, x1: np.ndarray, K: int, seed: int, n_arrows: int):
	"""
	UMAP版本（保持一一对应）：
	- 将4096维向量按维度均匀切成K个块；每个块是一个样本（dim=block_size）
	- before/after 共2K个样本做UMAP->2D
	- 前K个点=before，后K个点=after，按块索引一一对应画箭头（全部；小于阈值跳过）
	"""
	try:
		import umap  # pip install umap-learn
	except Exception as e:
		raise RuntimeError("UMAP not available. Install with: pip install umap-learn") from e

	rng = np.random.default_rng(seed)
	D = int(x0.shape[0])

	if D % K != 0:
		# 允许不整除：截断到能整除的长度（避免额外依赖/填充策略）
		D2 = (D // K) * K
		x0 = x0[:D2]
		x1 = x1[:D2]
		D = D2

	block = D // K
	X0 = x0.reshape(K, block)
	X1 = x1.reshape(K, block)
	X = np.vstack([X0, X1]).astype(np.float64, copy=False)

	# 简单标准化（避免某些维度尺度主导UMAP）
	mu = X.mean(axis=0, keepdims=True)
	sd = X.std(axis=0, keepdims=True) + 1e-12
	Xz = (X - mu) / sd

	n_neighbors = int(min(30, max(5, (2 * K) // 20)))
	reducer = umap.UMAP(
		n_components=2,
		n_neighbors=n_neighbors,
		min_dist=0.1,
		metric="euclidean",
		random_state=int(seed),
	)
	emb = reducer.fit_transform(Xz)  # (2K,2)
	P0 = emb[:K]
	P1 = emb[K:]

	ax.set_title("Noisy feature displacement trajectories")
	ax.set_xlabel("UMAP-1")
	ax.set_ylabel("UMAP-2")

	# darker/more visible scatters
	ax.scatter(
		P0[:, 0], P0[:, 1],
		s=16, alpha=0.80, label="Feature",
		color=COL_GREEN, edgecolors="white", linewidths=0.35
	)
	ax.scatter(
		P1[:, 0], P1[:, 1],
		s=16, alpha=0.75, label="Feature with CPIN",
		color=COL_RED, edgecolors="white", linewidths=0.35
	)

	delta = P1 - P0
	move = np.linalg.norm(delta, axis=1)

	# draw ALL arrows, but skip too small / too large moves
	min_dist = float(globals().get("arrow_min_dist", 0.0))
	max_dist = float(globals().get("arrow_max_dist", float("inf")))
	for i in range(K):
		if move[i] < min_dist or move[i] > max_dist:
			continue
		ax.annotate(
			"",
			xy=(P1[i, 0], P1[i, 1]),
			xytext=(P0[i, 0], P0[i, 1]),
			arrowprops=dict(arrowstyle="->", lw=0.9, alpha=0.55, color="0.25"),
		)

	leg = ax.legend(frameon=True, loc="best")
	leg.get_frame().set_alpha(1.0)
	leg.get_frame().set_facecolor("white")
	leg.get_frame().set_edgecolor("0.75")

# -------------------------
# Compose figure: left feature | right (top baseline / bottom cpin)
# -------------------------
fig = plt.figure(figsize=figsize)
gs = fig.add_gridspec(1, 2, width_ratios=[2.55, 0.55], wspace=0.06)  # 右侧更瘦长 + 更小空白

ax_feat = fig.add_subplot(gs[0, 0])
right = gs[0, 1].subgridspec(2, 1, hspace=0.12)  # 上下更紧凑
ax_top = fig.add_subplot(right[0, 0])
ax_bot = fig.add_subplot(right[1, 0])

draw_feat_noise(ax_feat, x0, x1, K=proj_K, seed=random_seed, n_arrows=arrow_n)
draw_word_star(ax_top, logits_baseline, title="Baseline candidate words", top_k=top_k_words, center_color=COL_BLUE, leaf_color=COL_GREEN)
draw_word_star(ax_bot, logits_cpin, title="CPIN candidate words", top_k=top_k_words, center_color=COL_RED, leaf_color=COL_ORANGE)

# dashed separator between the two right subplots (in figure coordinates)
fig.canvas.draw()  # ensure positions are finalized
b_top = ax_top.get_position()
b_bot = ax_bot.get_position()
y_sep = 0.5 * (b_bot.y1 + b_top.y0) + 0.02
sep = Line2D([b_top.x0, b_top.x1], [y_sep, y_sep], transform=fig.transFigure,
			 linestyle=(0, (4, 3)), linewidth=1.0, color="0.35", alpha=0.8)
fig.add_artist(sep)

plt.savefig("causal_draw_noise.pdf", dpi=600, bbox_inches="tight")


