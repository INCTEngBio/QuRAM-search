# -*- coding: utf-8 -*-
"""
QuRAM_search_5.py - Hybrid QRAM Master-Slave Genomic Pattern Search (Unlimited Streaming)
Architecture:
- Classical Master: Disk-streamed Quantum Chunking (16 MB blocks + overlap, O(1) RAM)
  with exact search and full-block NumPy-vectorized Hamming pre-screening.
- Quantum Slave: 2-Qubit-per-Base strictly orthogonal encoding (A->00, C->01, G->10, T->11),
  unitary QROM loader (U_DB), blind Hamming-threshold phase oracle (d <= t), exact
  uncomputation (U_DB†), and Indexed Grover amplification on Qiskit AerSimulator.
- Hardware Audit: Ideal AerSimulator vs. Realistic NISQ NoiseModel + OpenQASM/ASCII export.
- Auto-Bootstrap: Automatic local 'venv' setup with Linux/PEP-668 fallback.
"""

import os
import sys
import shutil
import subprocess
import importlib
import importlib.util


def _pip_install(packages):
    """Installs pip packages with fallback for PEP 668 externally-managed environments."""
    try:
        subprocess.call(
            [sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.check_call([sys.executable, "-m", "pip", "install", *packages])
        return
    except subprocess.CalledProcessError:
        pass

    for extra_flags in (["--user"], ["--user", "--break-system-packages"]):
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", *extra_flags, *packages])
            return
        except subprocess.CalledProcessError:
            continue

    raise RuntimeError(
        "Automatic pip installation failed. On Debian/Ubuntu Linux, run: "
        "sudo apt install python3-venv && python3 -m venv venv && source venv/bin/activate "
        f"&& pip install {' '.join(packages)}"
    )


def ensure_dependencies(required_packages):
    """
    Verifies required Python packages and bootstraps a local 'venv' when missing.
    Note: `python3-venv` is a Debian/Ubuntu OS package (not a PyPI package); if native
    `venv` is unavailable on Linux, any incomplete venv folder is removed and installation
    falls back cleanly to user-level pip.
    """
    missing = [
        pip_name
        for import_name, pip_name in required_packages
        if importlib.util.find_spec(import_name) is None
    ]
    if not missing:
        return

    in_venv = (sys.prefix != getattr(sys, "base_prefix", sys.prefix))
    already_bootstrapped = os.environ.get("QURAM_BOOTSTRAPPED") == "1"

    if in_venv or already_bootstrapped:
        print(f"[*] Missing libraries detected: {', '.join(missing)}. Installing automatically...")
        _pip_install(missing)
        importlib.invalidate_caches()
        print("[OK] Dependencies installed successfully!\n")
        return

    script_dir = os.path.dirname(os.path.abspath(__file__))
    venv_dir = os.path.join(script_dir, "venv")

    def _find_venv_python(v_dir):
        if os.name == "nt":
            return os.path.join(v_dir, "Scripts", "python.exe")
        for exe in ("python3", "python"):
            candidate = os.path.join(v_dir, "bin", exe)
            if os.path.exists(candidate):
                return candidate
        return os.path.join(v_dir, "bin", "python3")

    venv_python = _find_venv_python(venv_dir)

    try:
        if not os.path.exists(venv_python):
            print(f"[*] Creating local virtual environment at '{venv_dir}'...")
            subprocess.check_call([sys.executable, "-m", "venv", venv_dir])
            venv_python = _find_venv_python(venv_dir)

        # Verify pip is functional inside venv (catches Linux systems missing OS package `python3-venv`)
        subprocess.check_call(
            [venv_python, "-m", "pip", "--version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        print(f"[*] Switching automatically to virtual environment '{venv_dir}'...")
        env = os.environ.copy()
        env["QURAM_BOOTSTRAPPED"] = "1"
        exit_code = subprocess.call([venv_python, *sys.argv], env=env)
        sys.exit(exit_code)
    except Exception as e:
        if os.path.exists(venv_dir):
            shutil.rmtree(venv_dir, ignore_errors=True)
        print(f"[!] Local 'venv' unavailable ({e}).")
        print("    (Tip on Debian/Ubuntu Linux: install OS package via `sudo apt install python3-venv`.)")
        print("[*] Falling back to direct user-level pip installation...")
        _pip_install(missing)
        importlib.invalidate_caches()


ensure_dependencies([
    ("numpy", "numpy"),
    ("matplotlib", "matplotlib"),
    ("qiskit", "qiskit"),
    ("qiskit_aer", "qiskit-aer"),
])

import math
import re
import itertools
import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError

BASE_TO_BITS = {
    'A': '00',
    'C': '01',
    'G': '10',
    'T': '11'
}


# =============================================================================
# 1. UNLIMITED DISK-STREAMING FASTA READER & INTERACTIVE MENU
# =============================================================================

def read_targets_fasta(file_path):
    """Reads a target sequences .fasta or .txt file and returns a list of DNA sequences."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Error: The file '{file_path}' was not found.")

    sequences = []
    current_seq = []
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if current_seq:
                    sequences.append("".join(current_seq).upper())
                    current_seq = []
            else:
                clean = re.sub(r"[^ACGTN]", "", line.upper())
                if clean:
                    current_seq.append(clean)
        if current_seq:
            sequences.append("".join(current_seq).upper())
    return sequences


def fasta_block_streamer(file_path, block_size=16 * 1024 * 1024):
    """Streams arbitrarily large FASTA/TXT genomes directly from disk in fixed-size blocks."""
    buffer = []
    current_len = 0
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if not line or line.startswith('>'):
                continue
            clean = re.sub(r"[^ACGTN]", "", line.strip().upper())
            if not clean:
                continue
            buffer.append(clean)
            current_len += len(clean)
            if current_len >= block_size:
                joined = "".join(buffer)
                yield joined[:block_size]
                remainder = joined[block_size:]
                buffer = [remainder] if remainder else []
                current_len = len(remainder)
        if buffer:
            yield "".join(buffer)


def load_user_data():
    """Interactive menu supporting unlimited-size files, manual entry, or 280 bp quick test."""
    print("===============================================================")
    print("  QUANTUM GENOMIC ANALYSIS SYSTEM (QuRAM-search - Hybrid QRAM) ")
    print("===============================================================")
    print("Choose the data entry method:")
    print(" [1] Stream genome from file (.fasta / .txt - ANY size: kb, Mb, Gb+) + enter TARGET in prompt")
    print(" [2] Enter genome and TARGET sequences manually now")
    print(" [3] Use JCVI-Syn3B Reference Segment (280 bp Quick Test)")

    option = input("-> Enter option (1/2/3): ").strip()

    if option == '1':
        print("\n--- Streaming Files Mode (O(1) RAM) ---")
        genome_file = input("Enter the GENOME file name/path (e.g., genome.fasta): ").strip()
        target_input = input(
            "Enter the TARGET sequence(s) separated by comma (e.g., AAAATCTGTCATAAATTATC,ATTATTCTCCTTTCTTTAGT)\n"
            "OR enter a targets file path (.fasta/.txt): "
        ).strip()

        if os.path.exists(genome_file):
            if os.path.exists(target_input):
                target_sequences = read_targets_fasta(target_input)
            else:
                target_sequences = [
                    re.sub(r"[^ACGTN]", "", s.strip().upper())
                    for s in target_input.split(",")
                    if re.sub(r"[^ACGTN]", "", s.strip().upper())
                ]

            if target_sequences:
                print(f"\n[OK] Unlimited disk-streaming ready for: '{genome_file}'")
                print(f"[OK] {len(target_sequences)} target(s) loaded.\n")
                return target_sequences, genome_file, None
            else:
                print("\n[ERROR] No valid TARGET sequence provided. Loading 280 bp test segment...\n")
        else:
            print("\n[ERROR] Genome file not found. Loading 280 bp test segment...\n")

    if option == '2':
        print("\n--- Manual Entry ---")
        database_sequence = re.sub(r"[^ACGTN]", "", input("Paste the complete GENOME sequence: ").strip().upper())
        targets_input = input("Paste the TARGET sequence(s) separated by comma (e.g., ACGT,TGCA): ").strip().upper()
        target_sequences = [
            re.sub(r"[^ACGTN]", "", s.strip())
            for s in targets_input.split(",")
            if re.sub(r"[^ACGTN]", "", s.strip())
        ]
        return target_sequences, None, database_sequence

    print("\n--- Using JCVI-Syn3B Reference Segment (280 bp Quick Test) ---")
    target_sequences = ['AAAATCTGTCATAAATTATC', 'ATTATTCTCCTTTCTTTAGT']
    database_sequence = (
        'ATTTTTTTCTTTCTAAATACTTTTATATTTTATTTTAAATTCTTATGAATTTGATTTAAATAAGTCTGTTT'
        'ATTATTAATATCTTCAATATAAGCTGAAATTAAAATTCTAATAACTGGATCATTTATTTTTTTATTAATAG'
        'CTTTAATTATGTTAAATAAGTTTTTTTGAAAGTCTAATTCTAATCTTTCAAATTGATAGTTAAACATTAAA'
        'TTATTATCATAAGCTTTATTAAATTCAAAAATCTGTCATAAATTATCATTATTCTCCTTTCTTTAGT'
    )
    return target_sequences, None, database_sequence


# =============================================================================
# 2. ORTHOGONAL 2-QUBIT QROM + BLIND HAMMING ORACLE (d <= t) + NISQ NOISE
# =============================================================================

def dna_to_bitstring(seq):
    """Encodes a DNA sequence into a strictly orthogonal 2-qubit-per-base bitstring."""
    return "".join(BASE_TO_BITS.get(b, '00') for b in seq.upper())


def hamming(a, b):
    """Calculation of the Hamming distance (base-level mismatches)."""
    return sum(ch1 != ch2 for ch1, ch2 in zip(a, b))


def generate_hamming_ball(pattern_signature, max_mismatches):
    """
    Generates all canonical DNA strings within Hamming distance <= max_mismatches
    directly from the query signature (independent of database contents).
    """
    bases = ('A', 'C', 'G', 'T')
    L = len(pattern_signature)
    radius = max(0, min(max_mismatches, L - 1))
    ball = set()

    for k in range(radius + 1):
        for positions in itertools.combinations(range(L), k):
            alt_choices = [[b for b in bases if b != pattern_signature[p]] for p in positions]
            for replacements in itertools.product(*alt_choices):
                chars = list(pattern_signature)
                for p, r in zip(positions, replacements):
                    chars[p] = r
                ball.add("".join(chars))
    return sorted(ball)


def apply_qrom_load(qc, addr_reg, data_reg, window_signatures):
    """Unitary database loader U_DB: |i>|0> -> |i>|D_i> (self-inverse: U_DB† = U_DB)."""
    n_addr = len(addr_reg)
    for idx, seq in enumerate(window_signatures):
        addr_bits = format(idx, f'0{n_addr}b')
        data_bits = dna_to_bitstring(seq)

        for q_i, bit in enumerate(addr_bits):
            if bit == '0':
                qc.x(addr_reg[q_i])

        for d_i, d_bit in enumerate(data_bits):
            if d_bit == '1':
                qc.mcx(list(addr_reg), data_reg[d_i])

        for q_i, bit in enumerate(addr_bits):
            if bit == '0':
                qc.x(addr_reg[q_i])


def apply_single_pattern_phase_flip(qc, data_reg, pattern_signature):
    """Inverts the phase of a specific orthogonal 2-qubit-per-base state |pattern>."""
    target_bits = dna_to_bitstring(pattern_signature)
    n_data = len(data_reg)

    for d_i, bit in enumerate(target_bits):
        if bit == '0':
            qc.x(data_reg[d_i])

    qc.h(data_reg[n_data - 1])
    qc.mcx(list(data_reg[:-1]), data_reg[n_data - 1])
    qc.h(data_reg[n_data - 1])

    for d_i, bit in enumerate(target_bits):
        if bit == '0':
            qc.x(data_reg[d_i])


def apply_hamming_threshold_oracle(qc, data_reg, target_signature, max_mismatches=0):
    """
    Blind Hamming-threshold quantum phase oracle O_{d <= t}:
    Depends ONLY on (target_signature, max_mismatches) — never inspects window_signatures.
    Flips the phase of every basis state |D> in the Hilbert space with hamming(D, target) <= t.
    """
    hamming_ball = generate_hamming_ball(target_signature, max_mismatches)
    for pat in hamming_ball:
        apply_single_pattern_phase_flip(qc, data_reg, pat)


def apply_grover_diffuser(qc, addr_reg):
    """Grover diffusion operator (inversion about the mean) on the address register."""
    n_addr = len(addr_reg)
    qc.h(addr_reg)
    qc.x(addr_reg)

    qc.h(addr_reg[n_addr - 1])
    qc.mcx(list(addr_reg[:-1]), addr_reg[n_addr - 1])
    qc.h(addr_reg[n_addr - 1])

    qc.x(addr_reg)
    qc.h(addr_reg)


def build_indexed_grover_circuit(window_signatures, target_signature, iterations, max_mismatches=0):
    """Builds the full 2-qubit orthogonal QROM Indexed Grover circuit with blind Hamming oracle."""
    N = len(window_signatures)
    n_addr = int(math.log2(N))
    n_data = 2 * len(target_signature)

    addr_reg = QuantumRegister(n_addr, 'addr')
    data_reg = QuantumRegister(n_data, 'data')
    meas_reg = ClassicalRegister(n_addr, 'meas')
    qc = QuantumCircuit(addr_reg, data_reg, meas_reg)

    qc.h(addr_reg)

    for _ in range(iterations):
        apply_qrom_load(qc, addr_reg, data_reg, window_signatures)
        apply_hamming_threshold_oracle(qc, data_reg, target_signature, max_mismatches)
        apply_qrom_load(qc, addr_reg, data_reg, window_signatures)
        apply_grover_diffuser(qc, addr_reg)

    qc.measure(addr_reg, meas_reg)
    return qc


def build_nisq_noise_model(p1=0.001, p2=0.008, p_readout=0.015):
    """
    Constructs a realistic NISQ NoiseModel (1-qubit & 2-qubit depolarizing noise + readout error)
    for hardware-viability benchmarking (Emani et al., 2021).
    """
    noise_model = NoiseModel()
    err_1q = depolarizing_error(p1, 1)
    err_2q = depolarizing_error(p2, 2)
    ro_err = ReadoutError([[1 - p_readout, p_readout], [p_readout, 1 - p_readout]])

    noise_model.add_all_qubit_quantum_error(err_1q, ['x', 'h', 'u', 'u1', 'u2', 'u3', 'rz', 'sx'])
    noise_model.add_all_qubit_quantum_error(err_2q, ['cx'])
    noise_model.add_all_qubit_readout_error(ro_err)
    return noise_model


def export_circuit_artifacts(qc, txt_path="quram_search_circuit.txt", qasm_path="quram_search_circuit.qasm"):
    """Exports ASCII circuit diagram and OpenQASM representation for Supplementary Material."""
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(str(qc.draw(output='text', fold=120)))

    try:
        from qiskit import qasm2
        qasm_str = qasm2.dumps(qc)
    except Exception:
        try:
            qasm_str = qc.qasm()
        except Exception:
            qasm_str = "// OpenQASM export unavailable in this Qiskit version.\n"

    with open(qasm_path, 'w', encoding='utf-8') as f:
        f.write(qasm_str)

    print(f"[OK] Circuit artifacts exported: '{txt_path}' and '{qasm_path}'")


def run_quantum_window_search(window_signatures, target_signature, max_mismatches=0, shots=2048):
    """
    Runs both Ideal AerSimulator and Realistic NISQ NoiseModel across k = 0..8 iterations,
    exporting empirical success curves, real state distribution at k_opt, and circuit artifacts.
    """
    N = len(window_signatures)
    n_addr = int(math.log2(N))

    marked_indices = [
        i for i, sig in enumerate(window_signatures)
        if hamming(sig, target_signature) <= max_mismatches
    ]
    M = max(1, len(marked_indices))
    marked_bitstrings = {format(i, f'0{n_addr}b') for i in marked_indices}
    k_opt = max(1, int(math.floor((math.pi / 4.0) * math.sqrt(N / M))))

    ideal_sim = AerSimulator()
    nisq_sim = AerSimulator(noise_model=build_nisq_noise_model())

    max_iter = 8
    iters = np.arange(0, max_iter + 1)
    ideal_probs = []
    nisq_probs = []
    optimal_counts = None

    print(f"[*] Running Ideal vs. NISQ Indexed Grover (N={N}, M={M} marked for d<={max_mismatches}, k_opt={k_opt})...")
    for k in iters:
        qc = build_indexed_grover_circuit(
            window_signatures, target_signature, iterations=int(k), max_mismatches=max_mismatches
        )
        if k == 1:
            export_circuit_artifacts(qc)

        # Ideal execution
        t_qc_ideal = transpile(qc, ideal_sim, optimization_level=0)
        counts_ideal = ideal_sim.run(t_qc_ideal, shots=shots).result().get_counts()
        ordered_ideal = {b[::-1]: c for b, c in counts_ideal.items()}
        p_ideal = sum(ordered_ideal.get(mb, 0) for mb in marked_bitstrings) / shots
        ideal_probs.append(p_ideal)

        # NISQ noisy execution (transpiled to basic gates so 1q/2q noise applies accurately)
        t_qc_nisq = transpile(qc, basis_gates=['cx', 'rz', 'sx', 'x', 'h'], optimization_level=1)
        counts_nisq = nisq_sim.run(t_qc_nisq, shots=shots).result().get_counts()
        ordered_nisq = {b[::-1]: c for b, c in counts_nisq.items()}
        p_nisq = sum(ordered_nisq.get(mb, 0) for mb in marked_bitstrings) / shots
        nisq_probs.append(p_nisq)

        if k == k_opt:
            optimal_counts = ordered_ideal

    return iters, np.array(ideal_probs), np.array(nisq_probs), optimal_counts, k_opt, marked_bitstrings, M


# =============================================================================
# 3. UNLIMITED STREAMING PRE-SCREENING (O(1) RAM, FULL-BLOCK VECTORIZED SCAN)
# =============================================================================

def get_alignment_string(target, matched):
    """Generates a pipe '|' for matching bases and '.' for mutations."""
    return "".join(["|" if c1 == c2 else "." for c1, c2 in zip(target, matched)])


def vectorized_best_hamming_in_block(block_seq, target, current_best_dist, sub_chunk_size=2_000_000):
    """
    Scans 100% of a streamed block for the minimum Hamming distance using
    NumPy-vectorized sub-chunks (constant O(1) memory, no truncation).
    """
    block_len = len(block_seq)
    L = len(target)
    t_arr = np.frombuffer(target.encode('ascii'), dtype=np.uint8)

    local_best_d = current_best_dist
    local_best_p = -1

    sub_start = 0
    while sub_start <= block_len - L:
        sub_end = min(block_len, sub_start + sub_chunk_size + L - 1)
        sub_bytes = np.frombuffer(block_seq[sub_start:sub_end].encode('ascii'), dtype=np.uint8)
        W = len(sub_bytes) - L + 1

        mismatches = np.zeros(W, dtype=np.uint32)
        for j in range(L):
            mismatches += (sub_bytes[j:j + W] != t_arr[j])

        idx_min = int(np.argmin(mismatches))
        d_min = int(mismatches[idx_min])
        if d_min < local_best_d:
            local_best_d = d_min
            local_best_p = sub_start + idx_min
            if d_min == 0:
                break

        sub_start += sub_chunk_size

    return local_best_d, local_best_p


def stream_find_best_matches(targets, genome_file=None, in_memory_seq=None, block_size=16 * 1024 * 1024):
    """Streams through a genome of ANY size in constant O(1) memory with 100% block coverage."""
    if not targets:
        return [], 0, []

    max_L = max(len(t) for t in targets)
    overlap_len = max(0, max_L - 1)
    sig_len = min(4, len(targets[0]))

    best_state = {
        idx: {
            "target": t,
            "best_dist": len(t) + 1,
            "best_pos": -1,
            "out_seq": "",
            "context": "",
            "exact_found": False,
        }
        for idx, t in enumerate(targets)
    }

    background_sigs = []
    block_iter = fasta_block_streamer(genome_file, block_size=block_size) if genome_file else iter([in_memory_seq])

    total_bp = 0
    boundary_tail = ""

    print("[*] Streaming genomic dataset in fixed-size blocks (O(1) RAM, full-block coverage)...")
    for raw_block in block_iter:
        block_offset = total_bp - len(boundary_tail)
        total_bp += len(raw_block)
        block_seq = boundary_tail + raw_block
        block_len = len(block_seq)

        if len(background_sigs) < 32 and block_len >= sig_len:
            step = max(1, block_len // 32)
            for cursor in range(0, block_len - sig_len + 1, step):
                cand = block_seq[cursor:cursor + sig_len]
                if len(cand) == sig_len and all(b in BASE_TO_BITS for b in cand) and cand not in background_sigs:
                    background_sigs.append(cand)
                    if len(background_sigs) >= 32:
                        break

        for idx, st in best_state.items():
            if st["exact_found"]:
                continue

            target = st["target"]
            L = len(target)
            if L > block_len:
                continue

            exact_local = block_seq.find(target)
            if exact_local != -1:
                st["best_dist"] = 0
                st["best_pos"] = block_offset + exact_local
                st["out_seq"] = target
                ctx_s = max(0, exact_local - 40)
                ctx_e = min(block_len, exact_local + L + 40)
                st["context"] = f"...{block_seq[ctx_s:exact_local]}[{target}]{block_seq[exact_local + L:ctx_e]}..."
                st["exact_found"] = True
                continue

            local_best_d, local_best_p = vectorized_best_hamming_in_block(
                block_seq, target, st["best_dist"]
            )

            if local_best_p != -1:
                st["best_dist"] = local_best_d
                st["best_pos"] = block_offset + local_best_p
                matched = block_seq[local_best_p:local_best_p + L]
                st["out_seq"] = matched
                ctx_s = max(0, local_best_p - 40)
                ctx_e = min(block_len, local_best_p + L + 40)
                st["context"] = f"...{block_seq[ctx_s:local_best_p]}[{matched}]{block_seq[local_best_p + L:ctx_e]}..."
                if local_best_d == 0:
                    st["exact_found"] = True

        boundary_tail = (block_seq[-overlap_len:] if block_len >= overlap_len else block_seq) if overlap_len > 0 else ""

    results = []
    for idx in range(len(targets)):
        st = best_state[idx]
        target = st["target"]
        L = len(target)
        if st["best_pos"] == -1:
            print(f"Warning: Target {target[:12]}... ignored (size {L} > genome size {total_bp})")
            continue
        prob = max(0.0, 1.0 - (st["best_dist"] / L))
        alignment = get_alignment_string(target, st["out_seq"])
        results.append((prob, target, st["best_pos"], st["out_seq"], st["best_dist"], alignment, st["context"]))

    return results, total_bp, background_sigs


def build_qrom_candidate_chunk(matched_seq, background_sigs, max_mismatches=0, num_windows=16):
    """
    Builds a localized N = 16 candidate window chunk around the top pre-screened match.
    - Places the top candidate deterministically at index 5 (|0101>) for benchmark reproducibility.
    - For t = 0, background windows differ from target_sig (M = 1).
    - For t >= 1, natural background windows within d <= t are permitted (capped below N/4 so
      Grover amplitude amplification remains well-conditioned).
    """
    sig_len = min(4, len(matched_seq))
    target_sig = "".join(b if b in BASE_TO_BITS else 'A' for b in matched_seq[:sig_len])

    windows = []
    extra_marked = 0
    max_extra_marked = 0 if max_mismatches == 0 else max(1, (num_windows // 4) - 1)

    for s in background_sigs:
        if len(windows) >= num_windows - 1:
            break
        if len(s) != sig_len or s == target_sig:
            continue
        if hamming(s, target_sig) <= max_mismatches:
            if extra_marked < max_extra_marked:
                windows.append(s)
                extra_marked += 1
        else:
            windows.append(s)

    fallback_pool = ['ACGT', 'TGCA', 'GCTA', 'CGAT', 'ATAT', 'GCGC', 'TATA', 'CGCG',
                     'AACC', 'GGTT', 'CCAA', 'TTGG', 'AGCT', 'TCGA', 'GATC', 'CTAG']
    for fb in fallback_pool:
        if len(windows) >= num_windows - 1:
            break
        fb_cut = fb[:sig_len]
        if hamming(fb_cut, target_sig) > max_mismatches and fb_cut not in windows:
            windows.append(fb_cut)

    while len(windows) < num_windows - 1:
        filler = 'C' * sig_len if target_sig[0] != 'C' else 'G' * sig_len
        windows.append(filler)

    # Fixed benchmark index 5 (|0101>) for reproducible cross-genome comparison
    target_idx = min(5, num_windows - 1)
    windows.insert(target_idx, target_sig)
    return windows[:num_windows], target_sig


# =============================================================================
# 4. EXECUTION AND OUTPUTS EXPORT
# =============================================================================

if __name__ == "__main__":
    target_sequences, genome_file, in_memory_seq = load_user_data()

    t_in = input("-> Quantum Oracle Hamming threshold t (0 = exact, 1 = allow 1 mutation) [Enter for 0]: ").strip()
    max_mismatches = int(t_in) if t_in.isdigit() else 0

    results, total_genome_bp, background_sigs = stream_find_best_matches(
        target_sequences, genome_file=genome_file, in_memory_seq=in_memory_seq
    )

    if not results:
        print("[-] No valid targets found. Exiting.")
        sys.exit(0)

    sig_len = min(4, len(results[0][3]))
    if max_mismatches >= sig_len:
        print(f"[!] Clamping oracle Hamming threshold t from {max_mismatches} to {sig_len - 1} for {sig_len}-bp QROM signature.")
        max_mismatches = max(0, sig_len - 1)

    # Amplify the top pre-screened candidate window inside the localized 12-qubit QROM chunk
    window_sigs, target_sig = build_qrom_candidate_chunk(
        results[0][3], background_sigs, max_mismatches=max_mismatches, num_windows=16
    )
    iter_x, ideal_prob_y, nisq_prob_y, optimal_counts, k_opt, marked_bitstrings, M = run_quantum_window_search(
        window_sigs, target_sig, max_mismatches=max_mismatches, shots=2048
    )

    # --- SAVING THE TEXT REPORT ---
    with open('analysis_result.txt', 'w', encoding='utf-8') as f:
        header = "=== QUANTUM GENOMIC ANALYSIS REPORT (QuRAM-search - Hybrid QRAM, QROM & NISQ) ===\n"
        header += f"Analyzed Genomic Database Size : {total_genome_bp:,} bp\n"
        header += f"Total Targets Searched         : {len(target_sequences)}\n"
        header += f"Quantum Chunk Size (N)         : {len(window_sigs)} windows (4 addr + {2*len(target_sig)} data qubits)\n"
        header += f"Hamming Threshold (d <= t)     : t = {max_mismatches} (Marked solutions M = {M})\n"
        header += f"Optimal Iterations (k_opt)     : {k_opt}\n"
        header += f"Ideal AerSimulator Success     : {ideal_prob_y[k_opt]*100:.2f}%\n"
        header += f"NISQ Noisy Simulator Success   : {nisq_prob_y[k_opt]*100:.2f}%\n\n"
        print(header)
        f.write(header)

        for i, r in enumerate(results, 1):
            prob, target, pos, out_seq, dist, align, context = r
            info_str = (
                f"[Result #{i}]\n"
                f"  * Target (Input)              : {target}\n"
                f"  * Base Alignment              : {align}\n"
                f"  * Output Sequence (Database)  : {out_seq}\n"
                f"  * Alignment Position          : Index {pos}\n"
                f"  * Hamming Distance            : {dist} mutations\n"
                f"  * Match Accuracy              : {prob * 100:.1f}%\n\n"
                f"  [Context in Full Genome Sequence]:\n"
                f"  {context}\n"
                f"{'=' * 65}\n\n"
            )
            print(info_str, end='')
            f.write(info_str)

    print("Report successfully saved in 'analysis_result.txt'\n")

    # --- PUBLICATION-GRADE GRAPHS (100% REAL SIMULATOR DATA) ---
    print("Generating publication-grade graphs (Ideal vs. NISQ NoiseModel)...")

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'axes.edgecolor': '#334155',
        'axes.linewidth': 0.9,
        'axes.labelcolor': '#0f172a',
        'xtick.color': '#334155',
        'ytick.color': '#334155',
        'text.color': '#0f172a',
        'figure.facecolor': 'white',
        'axes.facecolor': 'white'
    })

    # Graph 1: Grover Curve (Theory vs. Ideal AerSimulator vs. NISQ NoiseModel)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    N_states = len(window_sigs)
    theta_val = np.arcsin(np.sqrt(M / N_states))
    iter_smooth = np.linspace(0, max(iter_x), 300)
    prob_smooth = np.sin((2 * iter_smooth + 1) * theta_val) ** 2
    ideal_k = (np.pi / 4) * np.sqrt(N_states / M)

    ax.fill_between(iter_smooth, prob_smooth, color='#0d9488', alpha=0.12)
    ax.plot(iter_smooth, prob_smooth, color='#0d9488', linewidth=2.0, alpha=0.85,
            label='Theoretical Evolution $P(k) = \\sin^2((2k+1)\\theta)$')
    ax.scatter(iter_x, ideal_prob_y, color='#0f766e', edgecolor='white', s=85, linewidth=1.6,
               zorder=5, label='Ideal AerSimulator (2,048 shots)')
    ax.plot(iter_x, nisq_prob_y, color='#f59e0b', linestyle='-.', marker='s', markersize=6,
            linewidth=1.8, zorder=5, label='NISQ NoiseModel (Depolarizing + Readout Error)')
    ax.axvline(x=ideal_k, color='#e11d48', linestyle='--', linewidth=1.5, zorder=4,
               label=f'Optimal Threshold ($k_{{ideal}} \\approx {ideal_k:.2f}$)')

    ax.annotate(f'Ideal Peak ($k={k_opt}$): {ideal_prob_y[k_opt]*100:.1f}%\nNISQ ($k={k_opt}$): {nisq_prob_y[k_opt]*100:.1f}%',
                xy=(k_opt, ideal_prob_y[k_opt]), xytext=(k_opt + 0.8, 0.78),
                arrowprops=dict(arrowstyle='->', color='#e11d48', lw=1.3, connectionstyle='arc3,rad=-0.15'),
                fontsize=9, fontweight='bold', color='#be123c',
                bbox=dict(boxstyle='round,pad=0.35', facecolor='#fff1f2', edgecolor='#fecdd3', lw=1))

    ax.set_title(f"1. Indexed Grover Amplification: Ideal vs. NISQ ($N={N_states}, d \\leq {max_mismatches}$, 2-Qubit QROM)",
                 fontsize=12, fontweight='bold', pad=14, loc='left')
    ax.set_xlabel('Quantum Iterations ($k$)', fontsize=10.5, fontweight='bold', labelpad=8)
    ax.set_ylabel('Target Address Probability $P(k)$', fontsize=10.5, fontweight='bold', labelpad=8)
    ax.set_xticks(iter_x)
    ax.set_ylim(-0.03, 1.12)
    ax.set_xlim(-0.3, max(iter_x) + 0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, linestyle=':', alpha=0.45, color='#94a3b8', zorder=0)
    ax.legend(frameon=True, facecolor='#f8fafc', edgecolor='#e2e8f0', fontsize=8.5, loc='lower left')
    plt.tight_layout()
    plt.savefig('graph1_grover.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Graph 2: Real State Distribution Histogram from AerSimulator
    n_addr = int(math.log2(N_states))
    states = [format(i, f'0{n_addr}b') for i in range(N_states)]
    total_shots = sum(optimal_counts.values())
    probs_hist = np.array([optimal_counts.get(s, 0) / total_shots for s in states])

    fig, ax = plt.subplots(figsize=(11, 4.5))
    bar_colors = ['#4f46e5' if s in marked_bitstrings else '#cbd5e1' for s in states]
    edge_colors = ['#312e81' if s in marked_bitstrings else '#94a3b8' for s in states]

    ax.bar(states, probs_hist, color=bar_colors, edgecolor=edge_colors, linewidth=0.9, width=0.68, zorder=3)
    first_marked = sorted(marked_bitstrings)[0]
    peak_idx = states.index(first_marked)
    peak_val = probs_hist[peak_idx]

    ax.annotate(f'Marked Address |{first_marked}⟩\n({peak_val * 100:.1f}%)',
                xy=(peak_idx, peak_val), xytext=(min(peak_idx + 2.2, N_states - 4), peak_val * 0.85),
                arrowprops=dict(arrowstyle='->', color='#4f46e5', lw=1.4, connectionstyle='arc3,rad=0.15'),
                fontsize=9.5, fontweight='bold', color='#312e81',
                bbox=dict(boxstyle='round,pad=0.35', facecolor='#eef2ff', edgecolor='#c7d2fe', lw=1))

    non_target = [probs_hist[i] for i, s in enumerate(states) if s not in marked_bitstrings]
    noise_mean = np.mean(non_target) if non_target else 0.0
    ax.axhline(y=noise_mean, color='#64748b', linestyle=':', linewidth=1.2, zorder=2,
               label=f'Suppressed Non-Target Baseline (~{noise_mean * 100:.2f}%)')

    ax.set_title(f'2. Empirical Quantum Address Distribution (AerSimulator Output at $k={k_opt}$)',
                 fontsize=12, fontweight='bold', pad=14, loc='left')
    ax.set_xlabel(f'{n_addr}-Qubit Address Register States ($|a_3 a_2 a_1 a_0\\rangle$)',
                  fontsize=10.5, fontweight='bold', labelpad=8)
    ax.set_ylabel('Measured Probability', fontsize=10.5, fontweight='bold', labelpad=8)
    ax.set_ylim(0, max(probs_hist) * 1.18)
    plt.xticks(rotation=45, fontsize=9, fontfamily='monospace')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle=':', alpha=0.45, color='#94a3b8', zorder=0)
    ax.legend(frameon=True, facecolor='#f8fafc', edgecolor='#e2e8f0', fontsize=9, loc='upper right')
    plt.tight_layout()
    plt.savefig('graph2_histogram.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Graph 3: Target Identification Accuracy
    targets_labels = []
    for idx, r in enumerate(results, 1):
        seq_str = r[1]
        short_seq = seq_str if len(seq_str) <= 22 else f"{seq_str[:10]}...{seq_str[-8:]}"
        targets_labels.append(f"Locus #{idx} (Idx {r[2]:,})\n{short_seq}")

    targets_probs = [r[0] for r in results]
    num_targets = len(results)
    fig_width = max(8.5, min(14, num_targets * 1.3 + 4))
    fig, ax = plt.subplots(figsize=(fig_width, 5))

    cmap = plt.get_cmap('GnBu')
    colors = [cmap(0.60 + 0.30 * (i / max(1, num_targets - 1))) for i in range(num_targets)]
    bars = ax.bar(range(num_targets), targets_probs, color=colors, edgecolor='#0f172a',
                  linewidth=1.0, width=0.52, zorder=3)

    ax.axhline(y=1.0, color='#e11d48', linestyle='--', linewidth=1.5, zorder=4,
               label='Ideal Deterministic Accuracy (100.0% / $d = 0$)')
    ax.set_title('3. Target Genomic Sequence Identification & Alignment Fidelity',
                 fontsize=12.5, fontweight='bold', pad=14, loc='left')
    ax.set_ylabel('Match Accuracy ($1 - d/L$)', fontsize=10.5, fontweight='bold', labelpad=8)
    ax.set_xticks(range(num_targets))
    ax.set_xticklabels(targets_labels, rotation=15 if num_targets > 2 else 0,
                       ha='right' if num_targets > 2 else 'center', fontsize=9)
    ax.set_ylim(0, 1.22)

    for bar, r in zip(bars, results):
        height = bar.get_height()
        dist_val = r[4]
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.035,
                f'{height * 100:.1f}%\n(d={dist_val})',
                ha='center', va='bottom', fontsize=9, fontweight='bold', color='#0f172a',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='#f1f5f9', edgecolor='#cbd5e1', lw=0.8))

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle=':', alpha=0.45, color='#94a3b8', zorder=0)
    ax.legend(frameon=True, facecolor='#f8fafc', edgecolor='#e2e8f0', fontsize=9.5, loc='lower right')
    plt.tight_layout()
    plt.savefig('graph3_targets.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("[SUCCESS!] Outputs exported:")
    print(" -> analysis_result.txt")
    print(" -> quram_search_circuit.txt & quram_search_circuit.qasm")
    print(" -> graph1_grover.png (Ideal vs. NISQ)")
    print(" -> graph2_histogram.png")
    print(" -> graph3_targets.png")