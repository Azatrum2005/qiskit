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

N=15
while True:
    a=np.random.randint(2,N)
    if gcd(N,a)==1:
        n=int(np.floor(np.log2(N))+1)
        m=2*n
        dim = 2**n
        print(a,n,dim)

        u={} 
        for i in range(m):
            U = np.zeros((dim, dim), dtype=complex)
            ap=a**(2**i)%N #modular exponentiation of a
            for k in range(dim): 
                if k < N:
                    k_out = (ap * k) % N
                else:
                    k_out = k
                U[k_out, k] = 1  #permutation matrix
            U_op = Operator(U)
            U_gate = U_op.to_instruction()
            CU_gate = U_gate.control(1)
            u[i]=CU_gate
        # print(U)

        # u={}
        # for i in range(m):
            # Up = matrix_power(U, 2**i)
            # U_op = Operator(Up)
            # # Convert to a gate
            # U_gate = U_op.to_instruction()
            # # Convert to controlled gate
            # CU_gate = U_gate.control(1)
            # u[i]=CU_gate
        # # print(u[1])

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

        circ=QuantumCircuit(m+n)
        circ.h(range(m))
        circ.x(m)
        # Apply the controlled-U gate
        for i in range(m):
            circ.append(u[i], [i]+[x+m for x in range(n)])
        # circ.unitary(Operator(U), [4], label="U_phase")
        circ.append(qft_dagger(m).to_gate(label="QFT†"), range(m))
        # circ.append(qft_dagger,range(n-1))
        # circ.draw('mpl')
        # plt.show()

        state = Statevector.from_int(0, 2**(m+n))
        state = state.evolve(circ)
        # print(state)
        # state.draw('city')
        # state.draw('qsphere')

        # rho_full = DensityMatrix(state)               
        # rho_qubit2 = partial_trace(rho_full, range(m))        
        # print(rho_qubit2)                                        
        # # rho_qubit2.draw('city')
        # purity = rho_qubit2.purity()
        # print(f"Purity: {purity}")
        # # Check if the state is pure
        # if abs(purity - 1) < 1e-9:
        #     sv2 = rho_qubit2.to_statevector()
        #     print(sv2)
        #     sv2.draw('qsphere')
        # else:
        #     print("The state is mixed.")
        # plt.show()

        meas = QuantumCircuit(m+n, m)
        meas.measure(range(m),range(m))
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
        r=0
        for state in counts:
            if counts[state]>900:
                r+=1
        print("r:",r)
        b=gcd(N,int(a**(r/2)-1))
        if r%2==0 and b!=1:
            print("factors:",b,",",int(N/b))
            break
        if r%2!=0 or b==1:
            print("Rerunning")
            continue
        
    else:
        b=gcd(N,a)
        print("factors:",b,",",int(N/b))
        break