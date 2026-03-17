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
pi= np.pi

def qft_rotations(circuit, n):
    if n == 0:
        return circuit
    n -= 1
    circuit.h(n)
    for qubit in range(n):
        circuit.cp(pi/2**(n-qubit), qubit, n)
        circuit.barrier()
    circuit.barrier()
    qft_rotations(circuit, n)

def swap_registers(circuit, n):
    for qubit in range(n//2):
        circuit.swap(qubit, n-qubit-1)
        circuit.barrier()
    return circuit

def qft(circuit, n):
    qft_rotations(circuit, n)
    swap_registers(circuit, n)
    return circuit

def i_qft(circuit, n):
    qft_circ = qft(QuantumCircuit(n), n)
    invqft_circ = qft_circ.inverse()
    circuit.append(invqft_circ, circuit.qubits[:n])
    return circuit.decompose()

n=4
qc = QuantumCircuit(n,n)
# Encode the state 5
qc.x(0)
qc.x(2)
qc.barrier()
qft(qc,n)
qc = i_qft(qc,n)
# qc.draw('mpl')
# plt.show()


state = Statevector.from_int(0, 2**(n))
state = state.evolve(qc)
state.draw("bloch")
plt.show()

meas = QuantumCircuit(n, n)
meas.measure(range(n),range(n))
mqc = meas.compose(qc, qubits=range(n), clbits=range(n), front=True)
mqc.draw('mpl')
plt.show()

backend = AerSimulator()
qc_compiled = transpile(mqc, backend)
job_sim = backend.run(qc_compiled, shots=100)
result_sim = job_sim.result()
counts = result_sim.get_counts(qc_compiled)

print(counts)
plot_histogram(counts)
plt.show()

