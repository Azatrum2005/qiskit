import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit import QuantumRegister, ClassicalRegister
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import DensityMatrix, partial_trace
from qiskit.quantum_info import Operator
from qiskit import transpile ,assemble
from qiskit_aer import AerSimulator, Aer
from qiskit.visualization import plot_histogram

n = 4
s = '0110'
bv_circuit = QuantumCircuit(n+1, n)

bv_circuit.h(n)
bv_circuit.z(n)

for i in range(n):
    bv_circuit.h(i)

bv_circuit.barrier()

s = s[::-1]
for q in range(n):
    if s[q] == '1':
        bv_circuit.cx(q,n)
    
bv_circuit.barrier()

for i in range(n):
    bv_circuit.h(i)

# bv_circuit.draw('mpl')
# plt.show()

qc = bv_circuit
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