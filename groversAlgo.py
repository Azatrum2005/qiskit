import matplotlib.pyplot as plt
import numpy as np
from numpy.linalg import matrix_power
from qiskit import QuantumCircuit
from qiskit import QuantumRegister, ClassicalRegister
from qiskit.circuit.library import StatePreparation,QFT
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import DensityMatrix, partial_trace
from qiskit.quantum_info import Operator
from qiskit import transpile 
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram,plot_state_city,plot_bloch_multivector
from math import*
pi=np.pi

n=5
N=2**n
c=3
# b0=np.array([[1]+[0 for i in range(N-1)]])
# k0=b0.T
# Zor=2*k0@b0-np.identity(N)
# Zor_op = Operator(Zor)
# Zor = Zor_op.to_instruction()

b0=np.array([[1/sqrt(N) for i in range(N)]])
k0=b0.T
# print(k0,b0)
HZH=2*k0@b0-np.identity(N)
# print(HZ/H)
Zf=np.identity(N)
Zf[c,c]=-1
G=HZH@Zf
# G_op = Operator(G)
# G = G_op.to_instruction()
print(G)

t=floor((pi*sqrt(N))/4)
print(t)
G=matrix_power(G,t)
Gt = Operator(G)
# Gt = Gt.to_instruction()

circ=QuantumCircuit(n)
circ.h(range(n))
# circ.append(Gt,range(n))
circ.unitary(Gt, range(n), label=f"G^{t}")
# circ.draw('mpl')
# plt.show()

state = Statevector.from_int(0, 2**n)
state = state.evolve(circ)
# print(state)
# state.draw('city')
state.draw('qsphere')

meas = QuantumCircuit(n, n)
meas.measure(range(n),range(n))
circ = meas.compose(circ, front=True)
circ.draw('mpl')
# plt.show()

backend = AerSimulator()
qc_compiled = transpile(circ, backend)
job_sim = backend.run(qc_compiled, shots=10000)
result_sim = job_sim.result()
counts = result_sim.get_counts(qc_compiled)
plot_histogram(counts)
plt.show()
