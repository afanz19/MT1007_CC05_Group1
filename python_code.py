import numpy as np
import pandas as pd

# Load data
df = pd.read_csv("cinderellastories.csv", index_col=0)
D = df.iloc[:-2].astype(float).values        # 33 x 31 (traits x tales)
tales = list(df.columns)
M = D.T                                       # 31 x 33 (tales x traits)

# ---------- Part (a) ----------
S = M @ M.T
print("S shape:", S.shape)
print(S.astype(int))

# ---------- Part (c) ----------
W = S.copy()
np.fill_diagonal(W, 0)
d = W.sum(axis=1)
L = np.diag(d) - W

# Normalized Laplacian: L f = lambda D f  (via L_sym = I - D^-1/2 W D^-1/2)
Dm = np.diag(1 / np.sqrt(d))
Lsym = np.eye(len(d)) - Dm @ W @ Dm
vals_n, vecs_n = np.linalg.eigh(Lsym)
g = Dm @ vecs_n[:, 1]
g = g / np.linalg.norm(g)
g = g if g[0] >= 0 else -g
print("\nNormalized: lambda_2 =", vals_n[1])
print("Fiedler vector:", np.round(g, 3))
print("Cluster A:", [t for t, v in zip(tales, g) if v >= 0])
print("Cluster B:", [t for t, v in zip(tales, g) if v < 0])
