import numpy as np
import pandas as pd

np.set_printoptions(linewidth=250, precision=3, suppress=True)

df = pd.read_csv("cinderellastories.csv", index_col=0)
tales = list(df.columns)
D_data = df.iloc[:-2].astype(float).values
# Matrix M (tales x traits)
M = D_data.T
print("M shape:", M.shape)

# Gramian matrix S = M M^T
S = M @ M.T
print("S shape:", S.shape)
print(S.astype(int))

# Weight matrix W
W = S.copy()
np.fill_diagonal(W, 0)
print("\nW shape:", W.shape, "| diagonal all zero:", np.all(np.diag(W) == 0))

# Degrees and degree matrix D
d = W.sum(axis=1)
D = np.diag(d)
print("Degrees:", d.astype(int))

# Normalized Laplacian
D_inv_sqrt = np.diag(1.0 / np.sqrt(d))
L_sym = np.eye(len(d)) - D_inv_sqrt @ W @ D_inv_sqrt
print("\nL_sym shape:", L_sym.shape)
print(L_sym)

# Eigen-decomposition and Fiedler vector u2
vals, vecs = np.linalg.eigh(L_sym)
print("lambda_2 =", round(vals[1], 4))

u2 = vecs[:, 1]                                # Fiedler vector u2 (eigenvector of the 2nd smallest eigenvalue of L_sym)
u2 = u2 if u2[0] >= 0 else -u2                 # fix the arbitrary sign
print("\nFiedler vector u2:")
print(np.round(u2, 3))
print("Check sum(sqrt(d_i) * u2_i) = 0:", np.isclose(np.sqrt(d) @ u2, 0))

# Two clusters by sign of the Fiedler vector u2
cluster_A = [(i + 1, tales[i]) for i in range(len(tales)) if u2[i] >= 0]
cluster_B = [(i + 1, tales[i]) for i in range(len(tales)) if u2[i] < 0]

print("\nCluster A (u2 >= 0): %d tales" % len(cluster_A))
for i, t in cluster_A:
    print("  %2d  %s" % (i, t))
print("\nCluster B (u2 < 0): %d tales" % len(cluster_B))
for i, t in cluster_B:
    print("  %2d  %s" % (i, t))
