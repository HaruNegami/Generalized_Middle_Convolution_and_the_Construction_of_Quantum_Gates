# Generalized_Middle_Convolution_and_the_Construction_of_Quantum_Gates

© 2026 Haru Negami. All rights reserved for the manuscript, including the PDF and LaTeX source.

## Worked examples and code

[From Group Relations to Quantum Gates](group_relations_and_quantum_gates.pdf) includes the one-qubit dihedral family, a two-qubit example and inverse Fourier circuits.

- [Download the interactive demo](mc_gate_playground.html) and open the HTML file in a browser. Compare the same anticommutation relation at rotation orders 4 and 8, or enter a braid relation of your own.
- [Python demo](mc_gates.py) requires NumPy. Run `python mc_gates.py --m 8` to calculate the Hadamard pair and the four-dimensional quotient. Set `--m 4` for the Pauli pair.

Both demos use numerical linear algebra. Relations select an output quotient. The Python example also computes the change to a unitary basis.
