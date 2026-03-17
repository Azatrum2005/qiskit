import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer.primitives import Estimator
from qiskit.quantum_info import Pauli
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import Operator
from qiskit import transpile 
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram

# qc = QuantumCircuit(2)
# qc.h(0)
# qc.cx(0, 1)

# # fig = qc.draw(output='mpl')
# # plt.show() 

# ZZ = Pauli('ZZ')
# ZI = Pauli('ZI')
# IZ = Pauli('IZ')
# XX = Pauli('XX')
# XI = Pauli('XI')
# IX = Pauli('IX')
# ZX = Pauli('ZX')

# observables = [ZZ, ZI, IZ, XX, XI, IX ,ZX]

# estimator = Estimator()

# job = estimator.run([qc] * len(observables), observables)

# # print(job.result())

# data = ['ZZ', 'ZI', 'IZ', 'XX', 'XI', 'IX' ,'ZX']
# values = job.result().values

# plt.plot(data, values, '-o')
# plt.xlabel('Observables')
# plt.ylabel('Expectation value')
# plt.show()

circ = QuantumCircuit(3)
# Add a H gate on qubit 0, putting this qubit in superposition.
circ.h(0)
# Add a CX (CNOT) gate on control qubit 0 and target qubit 1, putting
# the qubits in a Bell state.
circ.cx(0, 1)
# Add a CX (CNOT) gate on control qubit 0 and target qubit 2, putting
# the qubits in a GHZ state.
circ.cx(0, 2)
# circ.cx(0, 3)
circ.draw('mpl')
plt.show() 
# Set the initial state of the simulator to the ground state using from_int
state = Statevector.from_int(0, 2**3)
# Evolve the state by the quantum circuit
state = state.evolve(circ)
#draw using bloch sphere
# state.draw('qsphere')
# plt.show()

U = Operator(circ)
# Show the results
# print(U.data)

from math import*

H=np.array([[1/sqrt(2),1/sqrt(2)],[1/sqrt(2),-1/sqrt(2)]])
I=np.array([[1,0],[0,1]])
o=np.array([[1,0],[0,0]])
l=np.array([[0,0],[0,1]])
sx=np.array([[0,1],[1,0]])

m0=np.kron(I,np.kron(I,H))

m10=np.kron(I,np.kron(I,o))
m11=np.kron(sx,np.kron(sx,l))
m1=m10+m11

u=m1@m0
# u=U.data
s1=np.array([1,0,0,0,0,0,0,0])
# print(U.data@s1)

meas = QuantumCircuit(3, 3)
meas.barrier(range(3))
# map the quantum measurement to the classical bits
meas.measure(range(3), range(3))
# The Qiskit circuit object supports composition.
# Here the meas has to be first and front=True (putting it before) 
# as compose must put a smaller circuit into a larger one.
qc = meas.compose(circ, range(3), front=True)
#drawing the circuit
# qc.draw('mpl')
# plt.show()

# Adding the transpiler to reduce the circuit to QASM instructions
# supported by the backend
backend = AerSimulator()
# First we have to transpile the quantum circuit 
# to the low-level QASM instructions used by the 
# backend
qc_compiled = transpile(qc, backend)
# Execute the circuit on the qasm simulator.
# We've set the number of repeats of the circuit
# to be 1024, which is the default.
job_sim = backend.run(qc_compiled, shots=2)
# Grab the results from the job.
result_sim = job_sim.result()
counts = result_sim.get_counts(qc_compiled)
print(counts)
plot_histogram(counts)
plt.show() 