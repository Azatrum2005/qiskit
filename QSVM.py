import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from qiskit_aer import Aer

from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report

mpl.rcParams['figure.dpi'] = 150
DATASET = 'breast_cancer'   #breast_cancer or materials

MATERIALS_CSV = 'materials.csv'   # columns: lattice_const, bandgap, label (0=Metal,1=Non-Metal)
N_SAMPLES = 100                # keep small — quantum kernel is O(N²)
N_QUBITS = 5                 # feature space dimension after PCA
REP=5
RANDOM_STATE= 42
TEST_SIZE = 0.2

#LOAD & PREPROCESS DATA
def load_dataset(name: str):
    if name == 'breast_cancer':
        data   = load_breast_cancer()
        X, y   = data.data, data.target
        labels = data.target_names          # ['malignant', 'benign']
        print(f"[Dataset] Breast Cancer  |  {X.shape[0]} samples, {X.shape[1]} features")
        print(f"          Classes: {labels[0]}=0  {labels[1]}=1")

    elif name == 'materials':
        df     = pd.read_csv(MATERIALS_CSV)
        X      = df[['lattice_const', 'bandgap']].values
        y      = df['label'].values          # 0=Metal, 1=Non-Metal
        labels = np.array(['Metal', 'Non-Metal'])
        print(f"[Dataset] Materials Science  |  {X.shape[0]} samples, {X.shape[1]} features")
        print(f"          Classes: Metal=0  Non-Metal=1")

    else:
        raise ValueError(f"Unknown dataset: {name}")

    return X, y, labels


X_full, y_full, class_labels = load_dataset(DATASET)

# Subsample to keep quantum kernel tractable
idx = np.random.default_rng(RANDOM_STATE).choice(len(X_full), size=min(N_SAMPLES, len(X_full)), replace=False)
X_sub, y_sub = X_full[idx], y_full[idx]

# Standardise then PCA to N_QUBITS dimensions
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_sub)

pca = PCA(n_components=N_QUBITS, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_scaled)
print(f"[PCA]     Explained variance: {pca.explained_variance_ratio_.sum()*100:.1f}%")

# Rescale PCA output to [0, π] for angle encoding
X_min, X_max = X_pca.min(axis=0), X_pca.max(axis=0)
X_enc = np.pi * (X_pca - X_min) / (X_max - X_min + 1e-8)

X_train, X_test, y_train, y_test = train_test_split(
    X_enc, y_sub, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_sub
)
print(f"[Split]   Train={len(X_train)}  Test={len(X_test)}\n")

#QUANTUM FEATURE MAP
def build_feature_map(x: np.ndarray, n_qubits: int) -> QuantumCircuit:
    """
    Layer 1: H on all qubits, then Rz(2*x_i) on qubit i
    Layer 2: CX + Rz(2*(π-x_i)(π-x_j)) for each pair, then another H+Rz layer
    """
    qc = QuantumCircuit(n_qubits)
    for rep in range(REP):
        qc.h(range(n_qubits))
        for i in range(n_qubits):
            qc.rz(2.0 * x[i], i)
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                qc.cx(i, j)
                qc.rz(2.0 * (np.pi - x[i]) * (np.pi - x[j]), j)
                qc.cx(i, j)
        if rep < 1:
            qc.barrier()
    # qc.draw('mpl')
    # plt.show()
    return qc


def quantum_kernel_entry(xa: np.ndarray, xb: np.ndarray, n_qubits: int) -> float:
    backend = Aer.get_backend('statevector_simulator')

    sv_a = Statevector(backend.run(build_feature_map(xa, n_qubits)).result().get_statevector())
    sv_b = Statevector(backend.run(build_feature_map(xb, n_qubits)).result().get_statevector())

    overlap = np.abs(sv_a.data.conj() @ sv_b.data) ** 2
    return float(overlap)


def build_kernel_matrix(A: np.ndarray, B: np.ndarray, n_qubits: int) -> np.ndarray:
    """Build the full kernel matrix K[i,j] = kernel(A[i], B[j])."""
    K = np.zeros((len(A), len(B)))
    total = len(A) * len(B)
    done  = 0
    for i, xa in enumerate(A):
        for j, xb in enumerate(B):
            K[i, j] = quantum_kernel_entry(xa, xb, n_qubits)
            done += 1
            if done % 20 == 0 or done == total:
                print(f"  Kernel entries computed: {done}/{total}", end='\r')
    print()
    return K

#COMPUTE KERNEL MATRICES
print("─" * 50)
print("Computing train kernel matrix …")
t0 = __import__('time').time()
K_train = build_kernel_matrix(X_train, X_train, N_QUBITS)
t_train = __import__('time').time() - t0
print(f"  Done in {t_train:.1f}s")

print("Computing test kernel matrix …")
t0 = __import__('time').time()
K_test = build_kernel_matrix(X_test, X_train, N_QUBITS)
t_test = __import__('time').time() - t0
print(f"  Done in {t_test:.1f}s\n")

#QUANTUM SVM (precomputed kernel)
print("─" * 50)
print("Training Quantum SVM …")
qsvm = SVC(kernel='precomputed', C=1.0)
qsvm.fit(K_train, y_train)

y_pred_q = qsvm.predict(K_test)
acc_q    = accuracy_score(y_test, y_pred_q)
print(f"Quantum SVM accuracy : {acc_q * 100:.2f}%")

#CLASSICAL SVM BASELINE  (same PCA features, RBF kernel)
print("─" * 50)
print("Training Classical SVM (RBF kernel) …")
csvm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=RANDOM_STATE)
csvm.fit(X_train, y_train)

y_pred_c = csvm.predict(X_test)
acc_c    = accuracy_score(y_test, y_pred_c)
print(f"Classical SVM accuracy: {acc_c * 100:.2f}%")

#RESULTS SUMMARY
print("\n" + "═" * 50)
print("           CLASSIFICATION RESULTS")
print("═" * 50)
print(f"  Dataset          : {DATASET}")
print(f"  Samples used     : {len(X_enc)}  (train={len(X_train)}, test={len(X_test)})")
print(f"  Qubits: {N_QUBITS}")
print(f"  Kernel compute   : {t_train + t_test:.1f}s")
print("─" * 50)
print(f"  Quantum SVM      : {acc_q * 100:.2f}%")
print(f"  Classical SVM    : {acc_c * 100:.2f}%")
delta = (acc_q - acc_c) * 100
sign  = "+" if delta >= 0 else ""
print(f" Q - C = {sign}{delta:.2f}%")
print("═" * 50)

print("\n[Quantum SVM per-class report]")
print(classification_report(y_test, y_pred_q, target_names=class_labels))

print("[Classical SVM per-class report]")
print(classification_report(y_test, y_pred_c, target_names=class_labels))


# VISUALISATION
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

#Panel A: Kernel matrix heatmap
im = axes[0].imshow(K_train, cmap='plasma', aspect='auto')
axes[0].set_title('Quantum Kernel Matrix\n(training set)', fontsize=10)
axes[0].set_xlabel('Sample index')
axes[0].set_ylabel('Sample index')
plt.colorbar(im, ax=axes[0], fraction=0.046)

#Panel B: PCA feature space coloured by true label
colors = ['#e74c3c', '#2ecc71']
cmap   = ListedColormap(colors)
sc = axes[1].scatter(X_enc[:, 0], X_enc[:, 1], c=y_sub,
                     cmap=cmap, edgecolors='k', linewidths=0.4, s=40, alpha=0.85)
axes[1].set_title('PCA Feature Space\n(angle-encoded)', fontsize=10)
axes[1].set_xlabel('PC 1 (→ qubit 0 angle)')
axes[1].set_ylabel('PC 2 (→ qubit 1 angle)')
legend_elements = [plt.Line2D([0], [0], marker='o', color='w',
                               markerfacecolor=colors[i], markersize=8,
                               label=class_labels[i]) for i in range(2)]
axes[1].legend(handles=legend_elements, fontsize=8)

#Panel C: Accuracy bar chart
methods = ['Quantum\nSVM', 'Classical\nSVM (RBF)']
accs    = [acc_q * 100, acc_c * 100]
bar_colors = ['#8e44ad', '#2980b9']
bars = axes[2].bar(methods, accs, color=bar_colors, width=0.45,
                   edgecolor='black', linewidth=0.6)
axes[2].set_ylim(0, 110)
axes[2].set_ylabel('Accuracy (%)')
axes[2].set_title('Quantum vs Classical SVM\nAccuracy Comparison', fontsize=10)
for bar, acc in zip(bars, accs):
    axes[2].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 2, f'{acc:.1f}%',
                 ha='center', va='bottom', fontweight='bold', fontsize=11)
axes[2].axhline(y=max(accs), color='red', linestyle='--', linewidth=0.8, alpha=0.5)

plt.suptitle(f'QSVM Pipeline — {DATASET.replace("_", " ").title()} Dataset',
             fontsize=12, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('qsvm_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n[Saved] qsvm_results.png")

