import pickle
import numpy as np
import matplotlib.pyplot as plt


with open('causality_records.pkl', 'rb') as f:
	data = pickle.load(f)

attention0 = data['attention'][0]
# 注意：attention 是 tuple/list，元素的最后一维长度不一致，不能直接 np.array(...)
attention = list(data['attention'][1:])

entropy_original0 = data['entropy_original'][0]
entropy_original = np.array(data['entropy_original'][1:])
entropy_pn0 = data['entropy_pn'][0]
entropy_pn = np.array(data['entropy_pn'][1:])

def _build_attention_rows(att_list, head: int = 0) -> np.ndarray:
	"""
	att_list: 从 t1 开始的一串 attention 张量
	每个元素形状类似 (1, 32, 1, K_t)，取 head 后得到 (K_t,)
	返回: (T, max_K) 的二维矩阵，右侧用 NaN padding
	"""
	rows = []
	max_len = 0
	for i, a in enumerate(att_list, start=1):
		a = np.asarray(a)
		if a.ndim != 4 or a.shape[0] != 1 or a.shape[1] <= head or a.shape[2] != 1:
			raise ValueError(f"Unexpected attention shape at idx={i}: {a.shape}")
		row = a[0, head, 0, :].astype(np.float32)  # (K_t,)
		rows.append(row)
		max_len = max(max_len, row.shape[0])

	mat = np.full((len(rows), max_len), np.nan, dtype=np.float32)
	for r, row in enumerate(rows):
		mat[r, : row.shape[0]] = row
	return mat

def draw_attention_heatmap(att_list, head: int = 0, out_path: str = "attention_head0_heatmap.png"):
	mat = _build_attention_rows(att_list, head=head)

	cmap = plt.get_cmap("viridis").copy()
	cmap.set_bad(color="black")  # padding 区域显示为黑色（也可改成 white/transparent）

	plt.figure(figsize=(14, max(4, 0.12 * mat.shape[0])))
	plt.imshow(mat, aspect="auto", interpolation="nearest", cmap=cmap)
	plt.colorbar(label="attention")
	plt.xlabel("key index (padded to max length)")
	plt.ylabel("time step row (t1..tN)")
	plt.title(f"Attention heatmap (head={head}), rows are t_i attending to (t0..t_i)")
	plt.tight_layout()
	plt.savefig(out_path, dpi=200)
	plt.close()

if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser()
	parser.add_argument("--head", type=int, default=0, help="which head to visualize (default: 0)")
	parser.add_argument("--out", type=str, default="attention_head0_heatmap.png", help="output image path")
	args = parser.parse_args()

	# 画从第二个元素开始：t1对(t0, t1), t2对(t0..t2) ... 一行一行
	draw_attention_heatmap(attention, head=args.head, out_path=args.out)
	print(f"Saved: {args.out}")
	print(f"Rows={len(attention)}, max_key_len={max(np.asarray(a).shape[-1] for a in attention)}")


