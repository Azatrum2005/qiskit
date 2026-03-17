import numpy as np
import matplotlib.pyplot as plt

# Scikit-learn imports for data and classical SVM
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Qiskit imports
from qiskit.circuit.library import ZFeatureMap
from qiskit.primitives import StatevectorSampler
from qiskit_algorithms.state_fidelities import ComputeUncompute
from qiskit_machine_learning.kernels import FidelityQuantumKernel

# Generate 20 data points with 2 features (2-dimensional)
# We keep it small (20 samples) so it runs instantly on your local machine
X, y = make_blobs(n_samples=100, centers=2, n_features=2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

print(f"Training Data shape: {X_train.shape}")
print(f"Test Data shape:     {X_test.shape}")
# The Feature Map: Encodes classical data into quantum states
# Dimension 2 means we use 2 qubits
feature_map = ZFeatureMap(feature_dimension=2, reps=6)
# f_map.decompose().draw('mpl')
# plt.show()
# The Primitive: StatevectorSampler is the standard local simulator 
sampler = StatevectorSampler()
# The Fidelity: Calculates the overlap between quantum states
fidelity = ComputeUncompute(sampler=sampler)
# The Kernel: Orchestrates the circuit execution to create the matrix
# This is the "bridge" between Quantum and Classical
q_kernel = FidelityQuantumKernel(feature_map=feature_map, fidelity=fidelity)

model = SVC(kernel=q_kernel.evaluate)
model.fit(X_train, y_train)
print("Training complete.")
predictions = model.predict(X_test)

print("\n--- Results ---")
print(f"True Labels:      {y_test}")
print(f"Predicted Labels: {predictions}")

accuracy = accuracy_score(y_test, predictions)
print(f"Accuracy:         {accuracy}")

print("\nDetailed Report:")
print(classification_report(y_test, predictions))
