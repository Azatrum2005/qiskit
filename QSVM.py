# # General Imports
# import numpy as np

# # Visualisation Imports
# import matplotlib.pyplot as plt

# # Scikit Imports
# from sklearn import datasets
# from sklearn.model_selection import train_test_split
# from sklearn.svm import SVC
# from sklearn.decomposition import PCA
# from sklearn.preprocessing import StandardScaler, MinMaxScaler

# # Qiskit Imports
# from qiskit_aer import Aer
# from qiskit.circuit import QuantumCircuit, Parameter, ParameterVector
# from qiskit.circuit.library import PauliFeatureMap, ZFeatureMap, ZZFeatureMap
# from qiskit.circuit.library import TwoLocal, NLocal, RealAmplitudes, EfficientSU2
# from qiskit.circuit.library import HGate, RXGate, RYGate, RZGate, CXGate, CRXGate, CRZGate
# # from qiskit_machine_learning.kernels import QuantumKernel

# # Load digits dataset
# digits = datasets.load_digits(n_class=2)

# # Plot example '0' and '1'
# fig, axs = plt.subplots(1, 2, figsize=(6,3))
# axs[0].set_axis_off()
# axs[0].imshow(digits.images[0], cmap=plt.cm.gray_r, interpolation='nearest')
# axs[1].set_axis_off()
# axs[1].imshow(digits.images[1], cmap=plt.cm.gray_r, interpolation='nearest')
# plt.show()


# # Split dataset
# sample_train, sample_test, label_train, label_test = train_test_split(
#      digits.data, digits.target, test_size=0.2, random_state=22)

# # Reduce dimensions
# n_dim = 4
# pca = PCA(n_components=n_dim).fit(sample_train)
# sample_train = pca.transform(sample_train)
# sample_test = pca.transform(sample_test)

# # Normalise
# std_scale = StandardScaler().fit(sample_train)
# sample_train = std_scale.transform(sample_train)
# sample_test = std_scale.transform(sample_test)

# # Scale
# samples = np.append(sample_train, sample_test, axis=0)
# minmax_scale = MinMaxScaler((-1, 1)).fit(samples)
# sample_train = minmax_scale.transform(sample_train)
# sample_test = minmax_scale.transform(sample_test)

# # Select
# train_size = 100
# sample_train = sample_train[:train_size]
# label_train = label_train[:train_size]

# test_size = 20
# sample_test = sample_test[:test_size]
# label_test = label_test[:test_size]

# print(sample_train[0], label_train[0])
# print(sample_test[0], label_test[0])

# # 3 features, depth 2
# map_z = ZFeatureMap(feature_dimension=3, reps=2)
# map_z.decompose().draw('mpl')
# plt.show()

# # 3 features, depth 1
# map_zz = ZZFeatureMap(feature_dimension=3, reps=1)
# map_zz.decompose().draw('mpl')
# plt.show()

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
