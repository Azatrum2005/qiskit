import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit import QuantumRegister, ClassicalRegister
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import DensityMatrix, partial_trace
from qiskit.quantum_info import Operator
from qiskit import transpile 
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram

n = 4
qc = QuantumCircuit(n+1,n)
qc.x(n)
for i in range(n+1):
    qc.h(i)
qc.barrier()

for i in range(n):
    #balanced
    qc.cx(i,n)
    # qc.rz(0,i)
#constant
# qc.x(n) 
qc.barrier()

for i in range(n):
    qc.h(i)
qc.barrier()

# qc.draw('mpl')
# plt.show()

state = Statevector.from_int(0, 2**(n+1))
state = state.evolve(qc)
state.draw("bloch")
plt.show()

meas = QuantumCircuit(n+1, n)
meas.measure(range(n),range(n))
mqc = meas.compose(qc, qubits=range(n+1), clbits=range(n), front=True)
mqc.draw('mpl')
plt.show()

backend = AerSimulator()
qc_compiled = transpile(mqc, backend)
job_sim = backend.run(qc_compiled, shots=1)
result_sim = job_sim.result()
counts = result_sim.get_counts(qc_compiled)

print(counts)
plot_histogram(counts)
plt.show()

#################################################################################

# def dj_oracle(case, n):
#     oracle_qc = QuantumCircuit(n+1)
#     if case == "balanced":
#         # b = np.random.randint(1,2**n)
#         b=0
#         print(b)
#         #format 'b' as a binary string of length 'n', padded with zeros:
#         b_str = format(b, '0'+str(n)+'b')
#         print(b_str)

#         for qubit in range(len(b_str)):
#             if b_str[qubit] == '1':
#                 oracle_qc.x(qubit)

#         for qubit in range(n):
#             oracle_qc.cx(qubit, n)
#         for qubit in range(len(b_str)):
#             if b_str[qubit] == '1':
#                 oracle_qc.x(qubit)

#     if case == "constant":
#         output = np.random.randint(2)
#         print(output)
#         if output == 1:
#             oracle_qc.x(n)
    
#     oracle_gate = oracle_qc.to_gate()
#     oracle_gate.name = "Oracle" 
#     return oracle_gate

# def dj_algorithm(oracle, case, n):
#     dj_circuit = QuantumCircuit(n+1, n)

#     dj_circuit.x(n)
#     dj_circuit.h(n)

#     for qubit in range(n):
#         dj_circuit.h(qubit)

#     dj_circuit.barrier()

#     if case == "balanced":
#         # b = np.random.randint(1,2**n)
#         b=0
#         print(b)
#         #format 'b' as a binary string of length 'n', padded with zeros:
#         b_str = format(b, '0'+str(n)+'b')
#         print(b_str)

#         for qubit in range(len(b_str)):
#             if b_str[qubit] == '1':
#                 dj_circuit.x(qubit)

#         for qubit in range(n):
#             dj_circuit.cx(qubit, n)
#         for qubit in range(len(b_str)):
#             if b_str[qubit] == '1':
#                 dj_circuit.x(qubit)

#     if case == "constant":
#         output = 1 #np.random.randint(2)
#         print(output)
#         if output == 1:
#             dj_circuit.x(n)

#     dj_circuit.barrier()

#     # dj_circuit.append(oracle, range(n+1))

#     for qubit in range(n):
#         dj_circuit.h(qubit)
    
#     # for i in range(n):
#     #     dj_circuit.measure(i, i)
    
#     return dj_circuit

# n = 4
# oracle_gate = dj_oracle('balanced', n)
# dj_circuit = dj_algorithm(oracle_gate, 'constant', n)
# dj_circuit.draw('mpl')
# plt.show()

# qc = dj_circuit
# state = Statevector.from_int(0, 2**(n+1))
# state = state.evolve(qc)
# state.draw("bloch")
# plt.show()

# meas = QuantumCircuit(n+1, n)
# meas.measure(range(n),range(n))
# mqc = meas.compose(qc, qubits=range(n+1), clbits=range(n), front=True)
# mqc.draw('mpl')
# plt.show()

# backend = AerSimulator()
# qc_compiled = transpile(mqc, backend)
# job_sim = backend.run(qc_compiled, shots=1)
# result_sim = job_sim.result()
# counts = result_sim.get_counts(qc_compiled)

# print(counts)
# plot_histogram(counts)
# plt.show()