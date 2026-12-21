VALIDATED_QUBIT_CANDIDATES=(4,6,8)
VALIDATED_CIRCUIT_DEPTHS=(1,2,3)
def validate_validated_profile(n_qubits:int,circuit_depth:int)->None:
    if n_qubits not in VALIDATED_QUBIT_CANDIDATES: raise ValueError(f'unvalidated n_qubits={n_qubits}')
    if circuit_depth not in VALIDATED_CIRCUIT_DEPTHS: raise ValueError(f'unvalidated circuit_depth={circuit_depth}')
