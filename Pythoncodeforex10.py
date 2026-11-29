import csv
import numpy as np

np.set_printoptions(linewidth=250, precision=3, suppress=True)

# ---------- Load data (csv module + numpy, no pandas) ----------
with open("cinderellastories.csv", newline="", encoding="utf-8-sig") as fh:
    rows = list(csv.reader(fh))
tales = rows[0][1:]                                                  # 31 tale names (header)
D_data = np.array([[float(x) for x in r[1:]] for r in rows[1:-2]])   # 33 x 31 (traits x tales); drop "Story #" and "Total # of ones"

# ---------- Matrix M (tales x traits) ----------
M = D_data.T                                   # 31 x 33
print("M shape:", M.shape)

# ---------- Gramian matrix S = M M^T ----------
S = M @ M.T                                    # 31 x 31
print("S shape:", S.shape)
print(S.astype(int))

# ---------- Weight matrix W (S with zero diagonal) ----------
W = S.copy()
np.fill_diagonal(W, 0)
print("\nW shape:", W.shape, "| diagonal all zero:", np.all(np.diag(W) == 0))

# ---------- Degrees and degree matrix D ----------
d = W.sum(axis=1)                              # d_i = sum_j W_ij
D = np.diag(d)
print("Degrees:", d.astype(int))

# ---------- Normalized Laplacian L_sym = I - D^{-1/2} W D^{-1/2} ----------
D_inv_sqrt = np.diag(1.0 / np.sqrt(d))
L_sym = np.eye(len(d)) - D_inv_sqrt @ W @ D_inv_sqrt
print("\nL_sym shape:", L_sym.shape)
print(L_sym)

# ---------- Checks ----------
print("\nL_sym symmetric:", np.allclose(L_sym, L_sym.T))

# ---------- Eigen-decomposition and Fiedler vector ----------
vals, vecs = np.linalg.eigh(L_sym)             # eigenvalues in ascending order
print("Smallest eigenvalues:", np.round(vals[:4], 4))   # first is 0
print("lambda_2 =", round(vals[1], 4))

# Solve L f = lambda D f  <=>  f = D^{-1/2} u, where u is the eigenvector of L_sym
f = D_inv_sqrt @ vecs[:, 1]                    # Fiedler vector (2nd smallest eigenvalue)
f = f / np.linalg.norm(f)
f = f if f[0] >= 0 else -f                     # fix the arbitrary sign
print("\nFiedler vector:")
print(np.round(f, 3))
print("Check sum(d_i * f_i) = 0:", np.isclose(d @ f, 0))

# ---------- Two clusters by sign of the Fiedler vector ----------
cluster_A = [(i + 1, tales[i]) for i in range(len(tales)) if f[i] >= 0]
cluster_B = [(i + 1, tales[i]) for i in range(len(tales)) if f[i] < 0]

print("\nCluster A (f >= 0): %d tales" % len(cluster_A))
for i, t in cluster_A:
    print("  %2d  %s" % (i, t))
print("\nCluster B (f < 0): %d tales" % len(cluster_B))
for i, t in cluster_B:
    print("  %2d  %s" % (i, t))
