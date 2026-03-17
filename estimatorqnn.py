from qiskit_machine_learning.utils import algorithm_globals
algorithm_globals.random_seed = 42
from qiskit.circuit import Parameter
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import DensityMatrix, partial_trace
import matplotlib.pyplot as plt
import numpy as np
pi=np.pi
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit.primitives import StatevectorEstimator as Estimator

params1 = [Parameter("input1"), Parameter("weight1"),  Parameter("weight2")]
qc1 = QuantumCircuit(1)
qc1.h(0)
qc1.ry(params1[0], 0)
qc1.rx(params1[1], 0)
qc1.rz(params1[2], 0)
# qc1.ry(0.5, 0)
# qc1.rx(1.2, 0)
qc1.draw("mpl", style="clifford")
plt.show()

# bound_circuit = qc1.assign_parameters({params1[0]: pi/2, params1[1]: pi}) # rads
# state = Statevector.from_int(0, 2)
# state = state.evolve(bound_circuit)
# state.draw('qsphere')
# state.draw('bloch')
# plt.show()

from qiskit.quantum_info import SparsePauliOp
observableX = SparsePauliOp.from_list([("X" * qc1.num_qubits, 1)])
observableY = SparsePauliOp.from_list([("Y" * qc1.num_qubits, 1)])
observableZ = SparsePauliOp.from_list([("Z" * qc1.num_qubits, 1)])

estimator = Estimator()
estimator_qnn = EstimatorQNN(
    circuit=qc1,
    observables=[observableX,observableY,observableZ],
    input_params=[params1[0]],
    weight_params=[params1[1],params1[2]],
    estimator=estimator,
)
print(estimator_qnn)

estimator_qnn_input = algorithm_globals.random.random(estimator_qnn.num_inputs)
estimator_qnn_weights = algorithm_globals.random.random(estimator_qnn.num_weights)
print(f"Number of input features for EstimatorQNN: {estimator_qnn.num_inputs} \nInput: {estimator_qnn_input}")
print(f"Number of trainable weights for EstimatorQNN: {estimator_qnn.num_weights} \nWeights: {estimator_qnn_weights}")

estimator_qnn_forward = estimator_qnn.forward(estimator_qnn_input, estimator_qnn_weights)
print(f"Forward pass result for EstimatorQNN: {estimator_qnn_forward}. \nShape: {estimator_qnn_forward.shape}")

estimator_qnn.input_gradients = True
estimator_qnn_input_grad, estimator_qnn_weight_grad = estimator_qnn.backward(estimator_qnn_input, estimator_qnn_weights)
print(f"Input gradients for EstimatorQNN: {estimator_qnn_input_grad}.  \nShape: {estimator_qnn_input_grad.shape}")
print(f"Weight gradients for EstimatorQNN: {estimator_qnn_weight_grad}.  \nShape: {estimator_qnn_weight_grad.shape}")