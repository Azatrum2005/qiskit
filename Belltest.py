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

cr=ClassicalRegister(2, 'ab')
q=QuantumRegister(4) 
circ=QuantumCircuit(q,cr)
cr1=ClassicalRegister(1, 'x')
circ.add_register(cr1)
cr2=ClassicalRegister(1, 'y') 
circ.add_register(cr2)

circ.h(q[2])
circ.h(q[3])
circ.measure(q[2], cr1[0])
circ.measure(q[3], cr2[0])

circ.h(0)
circ.cx(0,1)
with circ.if_test((cr1, 0)): 
    circ.u(0,0,0,0)
with circ.if_test((cr1, 1)): 
    circ.u(2*pi/4,pi,pi,0)
with circ.if_test((cr2, 0)): 
    circ.u(2*pi/8,pi,pi,1)
with circ.if_test((cr2, 1)): 
    circ.u(-2*pi/8,pi,pi,1)
    
circ.measure(0,cr[0])
circ.measure(1,cr[1])
circ.draw('mpl')
plt.show()

backend = AerSimulator()
qc_compiled = transpile(circ, backend)
job_sim = backend.run(qc_compiled, shots=40000)
result_sim = job_sim.result()
counts = result_sim.get_counts(qc_compiled)

print(counts)
# for k in counts:
#     v=counts[k]//100
#     counts[k]=v
plot_histogram(counts)
plt.show()