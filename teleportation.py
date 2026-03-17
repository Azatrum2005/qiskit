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
from qiskit.visualization import plot_histogram,plot_state_city,plot_bloch_multivector
from math import*
pi=np.pi
# qr = QuantumRegister(3)
circ=QuantumCircuit(3)
cr1=ClassicalRegister(1, 'cl1') 
circ.add_register(cr1)
cr2=ClassicalRegister(1, 'cl2') 
circ.add_register(cr2)
cr3=ClassicalRegister(1, 'cl3') 
circ.add_register(cr3)
for qubit in range(1):
    circ.u(pi/3, 0, pi, qubit)
# custom_state = [1/(sqrt(2)), 1/(sqrt(2))]
# state = Statevector(custom_state)
# prep = StatePreparation(state)
# circ.append(prep, [0])
circ.h(1)
circ.cx(1,2)
circ.cx(0, 1)
circ.h(0)
# circ.cx(1,2)
# circ.cz(0,2)
circ.draw('mpl')
plt.show() 

state = Statevector.from_int(0, 2**3)
state = state.evolve(circ)
print(state)
# plot_state_city(state)
# state.draw('city')
state.draw('qsphere')
state.draw('bloch')

rho_full = DensityMatrix(state)                          # full 3-qubit density
rho_qubit = partial_trace(rho_full, [2, 1])             # trace out qubits
print(rho_qubit)                                        # shows single‑qubit density matrix
# rho_qubit2.draw('city')
purity = rho_qubit.purity()
print(f"Purity: {purity}")
# Check if the state is pure
if abs(purity - 1) < 1e-9:
    sv2 = rho_qubit.to_statevector()
    print(sv2)
    sv2.draw('qsphere')
else:
    print("The state is mixed.")
plt.show()

U = Operator(circ)
print(U.data)
#qubit operation based on classical bit
circ.measure(1, cr1[0])
circ.measure(0, cr2[0])
with circ.if_test((cr1, 1)): 
    circ.x(2)
with circ.if_test((cr2, 1)):
    circ.z(2)
circ.measure(2,cr3[0])
circ.draw('mpl')
plt.show()

# circ.measure(2,cr3[0])
backend = AerSimulator()
qc_compiled = transpile(circ, backend)
job_sim = backend.run(qc_compiled, shots=100000)
result_sim = job_sim.result()
counts = result_sim.get_counts(qc_compiled)

print(counts)
counts={'1':(counts['1 1 1']+counts['1 0 0']+counts['1 1 0']+counts['1 0 1'])/100 , '0':(counts['0 0 0']+counts['0 0 1']+counts['0 1 0']+counts['0 1 1'])/100}
plot_histogram(counts)
plt.show()
