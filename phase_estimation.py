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

n=6
# theta = 1/(2**(n-1))
theta=0.54321 
e = np.exp(2j * pi * theta)
U = np.array([
    [e, 0],
    [0, e]
])
# U = 0.5*np.array([
#     [e+1, e-1],
#     [e-1, e+1]
# ])
# N,a=3,2
# n1 = int(np.ceil(np.log2(N)))
# dim = 2**n1
# print(n1,dim)
# U = np.zeros((dim, dim), dtype=complex)
# for k in range(dim):
#     if k < N:
#         k_out = (a * k) % N
#     else:
#         k_out = k
#     U[k_out, k] = 1
    
u={}
for i in range(n-1):
    Up = matrix_power(U, 2**i)
    U_op = Operator(Up)
    # Convert to a gate
    U_gate = U_op.to_instruction()
    # Convert to controlled gate
    CU_gate = U_gate.control(1)
    u[i]=CU_gate
# print(u[1])

def qft_dagger(m):
    qc = QuantumCircuit(m)
    for i in range(m // 2):
        qc.swap(i, m - i - 1)
    for j in range(m):
        qc.h(j)
        for k in range(j+1, m):
            qc.cp(pi / 2**(k - j), k, j)
    qci=qc.inverse()
    return qci

# qft_circ = QFT(num_qubits=n-1, do_swaps=True)
# qft_dagger = qft_circ.inverse()

circ=QuantumCircuit(n)
circ.h(range(n-1))
circ.h(n-1) #preparing eigenstate

# controlled-U gate
for i in range(n-1):
    circ.append(u[i], [i,n-1])
circ.barrier()
# circ.unitary(Operator(U), [4], label="U_phase")
circ.append(qft_dagger(n-4).to_gate(label="QFT†"), range(n-4))
# circ.append(qft_dagger,range(n-1))
circ.barrier()
circ.draw('mpl')
plt.show()

state = Statevector.from_int(0, 2**n)
state = state.evolve(circ)
# print(state)
# state.draw('city')
# state.draw('qsphere')
# plt.show()
# state.draw('bloch')
# plt.show()

rho_full = DensityMatrix(state)               
rho_nth = partial_trace(rho_full, range(n-1))        
print(rho_nth)  
# Check if the state is pure
# rho_qubit2.draw('city')
purity = rho_nth.purity()
print(f"Purity: {purity}")
if abs(purity - 1) < 1e-9:
    sv2 = rho_nth.to_statevector()
    print(sv2)
    sv2.draw('qsphere')
    state.draw('bloch')
else:
    print("The state is mixed.")
plt.show()

meas = QuantumCircuit(n, n-1)
meas.measure(range(n-1),range(n-1))
circ = meas.compose(circ, front=True)
circ.draw('mpl')
plt.show()

backend = AerSimulator()
qc_compiled = transpile(circ, backend)
job_sim = backend.run(qc_compiled, shots=10000)
result_sim = job_sim.result()
counts = result_sim.get_counts(qc_compiled)
plot_histogram(counts)
plt.show()
