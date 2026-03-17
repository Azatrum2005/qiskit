import networkx as nx
import numpy as np
import plotly.graph_objects as go
import matplotlib as mpl
import pandas as pd
from IPython.display import clear_output
from plotly.subplots import make_subplots
from matplotlib import pyplot as plt
from qiskit_aer import Aer
from qiskit import QuantumCircuit
from qiskit.visualization import plot_state_city
from qiskit_algorithms.optimizers import COBYLA, SLSQP, ADAM
# from qiskit_machine_learning.optimizers import COBYLA, SLSQP, ADAM
from time import time
from copy import copy
from typing import List
# from qc_grader.graph_util import display_maxcut_widget, QAOA_widget, graphs
mpl.rcParams['figure.dpi'] = 300
from qiskit.circuit import Parameter, ParameterVector
from qiskit.quantum_info import DensityMatrix, partial_trace


# #Parameters are initialized with a simple string identifier
# parameter_0 = Parameter('θ[0]')
# parameter_1 = Parameter('θ[1]')
# circuit = QuantumCircuit(1)
# #We can then pass the initialized parameters as the rotation angle argument to the Rx and Ry gates
# circuit.ry(theta = parameter_0, qubit = 0)
# circuit.rx(theta = parameter_1, qubit = 0)
# circuit.draw('mpl')

#Set the number of layers and qubits
n=3
num_layers = 2
#ParameterVectors are initialized with a string identifier and an integer specifying the vector length
parameters = ParameterVector('θ', n*(num_layers+1))

circuit = QuantumCircuit(n, n)
for layer in range(num_layers):
    #Appending the parameterized Ry gates using parameters from the vector constructed above
    for i in range(n):
        circuit.ry(parameters[n*layer+i], i)
    circuit.barrier()
    #Appending the entangling CNOT gates
    for i in range(n):
        for j in range(i):
                circuit.cx(j,i)
    circuit.barrier()
#Appending one additional layer of parameterized Ry gates
for i in range(n):
    circuit.ry(parameters[n*num_layers+i], i)
circuit.barrier()

# circuit.draw('mpl')
# plt.show()

param_dict = {parameter: np.random.random() for parameter in parameters}
print(param_dict)
#Assign parameters using the assign_parameters method
bound_circuit = circuit.assign_parameters(parameters = param_dict)
bound_circuit.draw('mpl')
# plt.show()

m=9
new_parameters = ParameterVector('Ψ',m)
new_circuit = circuit.assign_parameters(parameters = [(k+1)*new_parameters[k] for k in range(m)])
new_circuit.draw('mpl')
# plt.show()

#Run the circuit with assigned parameters on Aer's statevector simulator
simulator = Aer.get_backend('statevector_simulator')
result = simulator.run(bound_circuit).result()
statevector = result.get_statevector(bound_circuit)
# plot_state_city(statevector)
# plt.show()