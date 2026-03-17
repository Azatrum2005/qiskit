import matplotlib.pyplot as plt
import rustworkx as rx
from rustworkx.visualization import mpl_draw as draw_graph
import numpy as np
from scipy.optimize import minimize
from collections import defaultdict
from typing import Sequence
from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit.library import QAOAAnsatz
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

n = 5
graph = rx.PyGraph()
graph.add_nodes_from(np.arange(0, n, 1))
edge_list = [
    (0, 1, 1.0),
    (0, 2, 1.0),
    (0, 4, 1.0),
    (1, 2, 1.0),
    (2, 3, 1.0),
    (3, 4, 1.0),
]
graph.add_edges_from(edge_list)

# from qiskit.transpiler import CouplingMap
# rows, cols = 3, 4
# edges = []
# for r in range(rows):
#     for c in range(cols):
#         i = r * cols + c
#         if c + 1 < cols:
#             edges.append((i, i + 1))
#         if r + 1 < rows:
#             edges.append((i, i + cols))
# coupling_map = CouplingMap(edges)
# n = rows*cols
# graph = rx.PyGraph()
# graph.add_nodes_from(range(n))
# elist = [(u, v, 1.0) for u, v in coupling_map.get_edges()]
# graph.add_edges_from(elist)

draw_graph(graph, node_size=500, with_labels=True)
plt.show()

def build_max_cut_paulis(graph: rx.PyGraph) -> list[tuple[str, float]]:
    pauli_list = []
    for edge in list(graph.edge_list()):
        weight = graph.get_edge_data(edge[0], edge[1])
        pauli_list.append(("ZZ", [edge[0], edge[1]], weight))
    return pauli_list

 
max_cut_paulis = build_max_cut_paulis(graph)
cost_hamiltonian = SparsePauliOp.from_sparse_list(max_cut_paulis, n)
print("Cost Function Hamiltonian:", cost_hamiltonian)

circuit = QAOAAnsatz(cost_operator=cost_hamiltonian, reps=1)
# circuit.measure_all()
circuit.decompose().decompose().draw("mpl")
plt.show()
print(circuit.parameters)

from qiskit import transpile 
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram

backend = AerSimulator(method="statevector")

from qiskit.quantum_info import Statevector
def qaoa_expectation(params):
    bound = circuit.assign_parameters(
        dict(zip(circuit.parameters, params))
    )
    # bound = bound.remove_final_measurements(inplace=False)
    statevec = Statevector.from_instruction(bound)
    # print(statevec.expectation_value(cost_hamiltonian))
    return np.real(statevec.expectation_value(cost_hamiltonian))

from scipy.optimize import minimize

init_params = np.random.rand(len(circuit.parameters))
res = minimize(lambda x: 1*qaoa_expectation(x), init_params, method="COBYLA")
print("Optimal parameters:", res.x)

backend = AerSimulator()
optimal_params = res.x
bound_circuit = circuit.assign_parameters(dict(zip(circuit.parameters, optimal_params)))
bound_circuit.measure_all()
qc_compiled = transpile(bound_circuit, backend)
counts = backend.run(qc_compiled, shots=10000).result().get_counts()
plot_histogram(counts)
plt.show()

keys = list(counts.keys())
values = list(counts.values())
bitstring = keys[np.argmax(np.abs(values))]
bit_list = [int(b) for b in bitstring]
bit_list.reverse()
print(bit_list)

def plot_result(G, x):
    colors = ["tab:grey" if i == 0 else "tab:purple" for i in x]
    pos, _default_axes = rx.spring_layout(G), plt.axes(frameon=True)
    rx.visualization.mpl_draw(
        G, node_color=colors, node_size=400, alpha=0.8, pos=pos, with_labels=True
    )
plot_result(graph, bit_list)
plt.show()

def evaluate_sample(x: Sequence[int], graph: rx.PyGraph) -> float:
    assert len(x) == graph.num_nodes()
    cut = 0.0
    for u, v in graph.edge_list():
        w = graph.get_edge_data(u, v)
        cut += w * (x[u] ^ x[v])
    return cut
 
cut_value = evaluate_sample(bit_list, graph)
print("The value of the cut is:", cut_value)