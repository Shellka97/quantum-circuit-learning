# dataset_generation_cpu.py
import torch
from torch.utils.data import Dataset
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

# Persistent dedupe (unchanged mechanism; now keyed by circuit vectors)
import os
import hashlib

class UnitaryDataset(Dataset):
    def __init__(self, num_samples=None, num_qubits=None, max_gates=None,
                 data_tensor=None, label_tensor=None,
                 dedupe_index_path=None):  # optional persistent index
        self.qcircs = []
        self.circuit_vectors = []
        #without I
        self.GATE_ENCODING = {
            "H": 0, "RX": 1, "RY": 2, "RZ": 3,
            "X": 4, "Y": 5, "Z": 6, "CX": 7, "CY": 8, "CZ": 9
        }
        
        # self.GATE_ENCODING = {
        #     "I": 0, "H": 1, "RX": 2, "RY": 3, "RZ": 4,
        #     "X": 5, "Y": 6, "Z": 7, "CX": 8, "CY": 9, "CZ": 10
        # }

        self.dedupe_index_path = dedupe_index_path

        # --- Keep tensors on CPU inside the dataset ---
        if data_tensor is not None and label_tensor is not None:
            self.data   = data_tensor.detach().cpu().contiguous()
            self.labels = label_tensor.detach().cpu().contiguous()
            return

        assert num_samples is not None and num_qubits is not None and max_gates is not None

        data_list, label_list = [], []
        seen_labels = set()  # in-run dedupe (now keyed by circuit vectors)

        # Load persistent dedupe set of hashes (circuit-vector-based)
        persistent_hashes = set()
        if self.dedupe_index_path and os.path.exists(self.dedupe_index_path):
            with open(self.dedupe_index_path, "r") as f:
                for line in f:
                    h = line.strip()
                    if h:
                        persistent_hashes.add(h)

        new_hashes = []

        while len(data_list) < num_samples:
            qc, circuit_vector = self.create_target_circuit(num_qubits, max_gates)
            U_q0_LSB = Operator(qc).data                      # numpy complex array
            U = self.reverse_qubit_order(U_q0_LSB)            # numpy complex array

            # Unit the same as before (data = flattened real/imag of unitary)
            U_tensor = torch.from_numpy(np.asarray(U)).to(torch.complex64)
            real = U_tensor.real.to(torch.float32).reshape(-1)
            imag = U_tensor.imag.to(torch.float32).reshape(-1)
            unitary_tensor = torch.cat([real, imag], dim=0)   # 2*d*d vector

            # (kept as-is) append before dedupe
            self.qcircs.append(qc)
            self.circuit_vectors.append(circuit_vector)

            # === NEW: de-dup by circuit vectors ===
            # Build a tuple key from (gate_id, qubit, round(angle,6), tgt) for each gate
            key_items = []
            for g_id, qb, ang, tgt in circuit_vector:
                key_items.extend([int(g_id), int(qb), round(float(ang), 6), int(tgt)])
            key_tuple = tuple(key_items)

            # Persistent hash from the same rounded representation
            key_bytes = np.asarray(key_tuple, dtype=np.float32).tobytes()
            key_hash = hashlib.sha256(key_bytes).hexdigest()

            if key_tuple in seen_labels:
                continue
            if self.dedupe_index_path and key_hash in persistent_hashes:
                continue

            # Accept sample
            seen_labels.add(key_tuple)
            if self.dedupe_index_path:
                persistent_hashes.add(key_hash)
                new_hashes.append(key_hash)

            # Data stays the same
            data_list.append(unitary_tensor)

            # === NEW: labels are the circuit vectors ===
            # Store as float32 tensor of shape [max_gates*4]
            lbl = torch.tensor(circuit_vector, dtype=torch.float32).reshape(-1)
            label_list.append(lbl)

        self.data   = torch.stack(data_list).contiguous()     # [N, 2*d*d], CPU
        self.labels = torch.stack(label_list).contiguous()    # [N, max_gates*4], CPU

        # Append new hashes to persistent index
        if self.dedupe_index_path and new_hashes:
            os.makedirs(os.path.dirname(self.dedupe_index_path), exist_ok=True)
            with open(self.dedupe_index_path, "a") as f:
                for h in new_hashes:
                    f.write(h + "\n")

    def create_target_circuit(self, num_qubits, max_gates=10):
        qc = QuantumCircuit(num_qubits)
        circuit_vector = []
        gate_types = list(self.GATE_ENCODING.keys())
        for _ in range(max_gates):
            gate_type = np.random.choice(gate_types)
            qubit = np.random.randint(0, num_qubits)
            angle = np.random.uniform(0, 2 * np.pi)
            tgt = -1

            if gate_type == "H": qc.h(qubit)
            elif gate_type == "RX": qc.rx(angle, qubit)
            elif gate_type == "RY": qc.ry(angle, qubit)
            elif gate_type == "RZ": qc.rz(angle, qubit)
            elif gate_type == "X": qc.x(qubit)
            elif gate_type == "Y": qc.y(qubit)
            elif gate_type == "Z": qc.z(qubit)
            elif gate_type in ["CX", "CY", "CZ"]:
                tgt = np.random.choice([q for q in range(num_qubits) if q != qubit])
                if gate_type == "CX": qc.cx(qubit, tgt)
                elif gate_type == "CY": qc.cy(qubit, tgt)
                elif gate_type == "CZ": qc.cz(qubit, tgt)
            # elif gate_type == "I":
            #     # Identity: count as a gate, no-op on the circuit.
            #     circuit_vector.append([self.GATE_ENCODING["I"], 0, 0.0, -1])
            #     continue  # avoid the generic append below

            circuit_vector.append([
                self.GATE_ENCODING[gate_type], qubit,
                float(angle if gate_type in ["RX", "RY", "RZ"] else 0.0),
                int(tgt)
            ])
        return qc, circuit_vector


    def reverse_qubit_order(self, U):
        n = int(np.log2(U.shape[0]))
        def bit_reversed(i, n):
            return int(f"{i:0{n}b}"[::-1], 2)
        perm = [bit_reversed(i, n) for i in range(2**n)]
        return U[np.ix_(perm, perm)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

    def get_qc(self, idx):
        return self.qcircs[idx]

    def get_circuit_vector(self, idx):
        return self.circuit_vectors[idx]


ds = UnitaryDataset(
    num_samples=2000000,
    num_qubits=2,
    max_gates=6,
    dedupe_index_path="/home/khen_proj_1/quantum_mamba_project/LabelsQuantumCirc/dataset_flattened/seen_circuit_vectors_2q_max6gates_withoutI_sha256.txt"  # keep consistent across runs
)


save_dataset_path = "/home/khen_proj_1/quantum_mamba_project/LabelsQuantumCirc/dataset_flattened/2q_max_gates6_2M_withoutI_samples.pt"

torch.save({
    'data': ds.data.cpu(),
    'labels': ds.labels.cpu()
}, save_dataset_path)

print(f"Dataset saved to: {save_dataset_path}")