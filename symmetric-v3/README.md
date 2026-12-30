# Quantum Symmetric Engine V3

Experimental sparse local Walsh representation: |psi> = (tensor_i H^{b_i}) sum_x c_x |x>. The mask b selects the basis independently for each qubit. H toggles a mask bit. T converts the affected qubit to the computational basis. CX with two Walsh bases reverses control and target; mixed bases are aligned by a local transform. No dense conversion occurs in apply(), but sparse support can grow exponentially.

Run with Python and NumPy: python benchmark.py (from this directory). The initial state is |+>^n. The benchmark compares V2 and V3 against dense amplitudes after each gate. The archived results cover 15 completed configurations; the 16-qubit Clifford+T run was not completed. The script attempts that additional run and overwrites results.csv only on completion.

Payload estimates count 24 bytes per sparse entry plus 8 for the V3 mask; they are not actual Python object sizes. Tracemalloc peaks exclude interpreter baseline and dense verification. Timings are single runs. Clifford+T circuits here have no entangling gates. Grover and Ising are unfavorable. No comparison against stabilizer or tensor-network simulators has been performed. Local Walsh bases are known; novelty and general advantage are unestablished. No general affine quotient is implemented.

Historical benchmark data are from the local V3 run, not a GitHub CI run.
