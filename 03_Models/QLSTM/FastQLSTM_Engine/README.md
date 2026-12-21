# Four-qubit QLSTM for chlorophyll-a forecasting

Each M2 model takes a batch of 24-hour windows with six standardized variables from one station per window. The encoder projects the six inputs and four previous hidden values onto four circuit coordinates. The forget, input, candidate and output branches share these coordinates. Each has its own rotation angles and linear readout.

The simulator initializes four qubits in the zero state. Each wire receives a Hadamard gate followed by Y and Z rotations with angles `atan(z)` and `atan(z²)`. A single layer applies CNOTs in order `0→1`, `1→2`, `2→3`, `3→0`, then a trainable Z–Y–Z rotation per wire. Each branch returns four Pauli-Z expectations. The cell updates the classical memory and hidden states sequentially. The prediction head uses the last hidden state.

## Study configuration

The four horizons use separate sets of weights. The [training configuration](../../../05_Training/QLSTM/M2_Confirm_Config.json) records the model settings. From this engine directory, the following constructs the architecture without loading fitted weights.

```python
import torch
from qlstm_engine import QLSTMEngine

model = QLSTMEngine(
    input_dim=6, hidden_dim=4, n_qubits=4, circuit_depth=1,
    output_dim=1, entanglement_offsets=(1,), quantum_seed_base=20261012,
).to(device="cuda", dtype=torch.float32)
```

For input shape `[B, 24, 6]`, `model(x)` returns one standardized prediction per window with shape `[B, 1]`. The optional `forward_with_sequence(x)` also returns the hidden sequence and final hidden and cell states. The study used GPU state-vector simulation. The [replay instructions](../../../README.md#replay-archived-checkpoints) cover the software environment and the archived checkpoints.

## File integrity

In [the release manifest](RELEASE_MANIFEST.json), `final_tree_sha256` identifies the study engine recorded in the archived M2 model lock. The public package has a separate file list and digest. To compute `distribution_tree_sha256`, sort the keys of `distribution_files` and hash each UTF-8 relative path followed by NUL, its lowercase hexadecimal SHA-256 and LF, in sequence. The manifest excludes itself.
