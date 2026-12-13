# 🧬 QuRAM-search: Hybrid QRAM Master–Slave Genomic Pattern Search

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Qiskit](https://img.shields.io/badge/Qiskit-Quantum%20SDK-6929C4?logo=qiskit&logoColor=white)](https://qiskit.org/)
[![Qiskit Aer](https://img.shields.io/badge/Backend-Qiskit%20Aer%20%28Ideal%20%2B%20NISQ%29-0F766E)](https://github.com/Qiskit/qiskit-aer)
[![Memory](https://img.shields.io/badge/Classical%20RAM-O%281%29%20Streaming-0284C7)](#architecture)
[![Ecosystem](https://img.shields.io/badge/Ecosystem-QuRAM%20Genomics-4F46E5)](#related-repositories)

**QuRAM-search** is a deterministic, scalable hybrid quantum–classical genomic search engine built on a **classical master–quantum slave Quantum Random Access Machine (QRAM)** architecture with localized **Quantum Read-Only Memory (QROM)** circuit virtualization. Designed to handle genomes of arbitrary size (from kilobases to gigabases) without out-of-memory (OOM) exhaustion, it combines disk-streamed exact and NumPy-vectorized Hamming pre-screening with a 12-qubit Indexed Grover QROM search circuit benchmarked under both noise-free and realistic NISQ hardware noise models.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Genome FASTA/TXT<br/>kb, Mb, Gb+] -->|16-MB Blocks<br/>O&#40;1&#41; RAM| B[Classical Master<br/>Exact + 2-Mb Vectorized Hamming]
    B -->|Quantum Chunking<br/>N = 16 Windows| C[12-Qubit Quantum Slave<br/>4 Addr + 8 Data Qubits]
    C -->|U_DB Load & Blind Oracle d<=t<br/>Exact Uncomputation U_DB†| D[Grover Amplification<br/>k = 0..8, 2048 Shots]
    D --> E[Ideal AerSimulator<br/>vs. NISQ NoiseModel]
    E --> F[analysis_result.txt<br/>OpenQASM & 3 PNG Plots]
```

---

## ✨ Key Features

* **Unlimited Constant-Memory Streaming ($O(1)$ RAM):** Reads `.fasta` and `.txt` files directly from disk in fixed **16-MB blocks** with an $L_{\max} - 1$ boundary overlap buffer so target motifs spanning block transitions are never missed.
* **Full-Block Vectorized Pre-Screening:** Performs exact substring matching first, followed by a 100% full-block NumPy-vectorized Hamming distance scan in **2-Mb sub-chunks** (`uint8`/`uint32`) with zero block truncation.
* **Strictly Orthogonal 2-Qubit-per-Base Encoding:** Maps canonical nucleotides in the computational $Z$ basis (`A → |00⟩`, `C → |01⟩`, `G → |10⟩`, `T → |11⟩`), eliminating superposition collapse and measurement-basis ambiguities (non-canonical symbols in query prefixes default to `00`).
* **Localized QROM & Blind Hamming-Threshold Oracle ($d \le t$):** Constructs an $N = 16$ candidate chunk (top pre-screened 4-bp signature placed deterministically at index `5` / `|0101⟩` plus 15 canonical background windows), loads signatures via unitary QROM ($U_{DB}$), applies a database-independent Hamming-ball phase oracle ($O_{d \le t}$), and restores the data register via exact uncomputation ($U_{DB}^\dagger$) before Grover diffusion.
* **Ideal vs. Realistic NISQ Benchmarking:** Evaluates $k = 0 \dots 8$ iterations (`2,048` shots/step) on both ideal `AerSimulator` (`optimization_level=0`) and a realistic NISQ `NoiseModel` ($p_1 = 0.001$, $p_2 = 0.008$, $p_{\text{ro}} = 0.015$, transpiled to `['cx', 'rz', 'sx', 'x', 'h']`).
* **Reproducible Artifacts & Zero-Config Bootstrap:** Automatically exports ASCII circuit diagrams, OpenQASM 2.0 files ($k = 1$), text reports, and 300-DPI diagnostic plots. Includes an automatic local `venv` dependency installer with Linux PEP-668 fallback.

---

## 📦 Requirements & Dependencies

| Dependency | Minimum Version / Role |
| :--- | :--- |
| **Python** | `3.8+` (UTF-8 runtime) |
| **Qiskit** | Quantum circuit construction, transpilation, and OpenQASM 2.0 export |
| **Qiskit Aer** (`qiskit-aer`) | `AerSimulator` backend and depolarizing/readout `NoiseModel` |
| **NumPy** | Vectorized `uint8`/`uint32` Hamming pre-screening and numerical modeling |
| **Matplotlib** | Publication-grade 300-DPI diagnostic plots |

---

## 💻 Installation

> **Auto-Bootstrap Note:** `QuRAM_search.py` automatically detects missing packages on first run and bootstraps a local `venv` (with fallback for PEP-668 Linux systems). However, creating a virtual environment manually beforehand is recommended for reproducible workflows.

### 1. Clone the Repository (All Platforms)
```bash
git clone [https://github.com/INCTEngBio/QuRAM-search.git](https://github.com/INCTEngBio/QuRAM-search.git)
cd QuRAM-search
```

### 2. Environment Setup & Dependency Installation

#### 🐧 Ubuntu / Debian Linux
```bash
# Install system prerequisites (required on Ubuntu 22.04+/24.04+ for venv & PEP 668)
sudo apt update
sudo apt install -y python3 python3-pip python3-venv

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade pip and install dependencies
pip install --upgrade pip
pip install qiskit qiskit-aer numpy matplotlib
```

#### 🐧 Other Linux Distributions (Fedora / Arch)
```bash
# Fedora: sudo dnf install python3 python3-pip
# Arch:   sudo pacman -S python python-pip

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install qiskit qiskit-aer numpy matplotlib
```

#### 🪟 Windows (PowerShell)
```powershell
# Ensure Python 3.8+ is installed and added to PATH
python -m venv venv
.\venv\Scripts\Activate.ps1

# If script execution is blocked by PowerShell policy, run once:
# Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

python -m pip install --upgrade pip
pip install qiskit qiskit-aer numpy matplotlib
```

#### 🪟 Windows (Command Prompt / CMD)
```cmd
python -m venv venv
venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install qiskit qiskit-aer numpy matplotlib
```

---

## 🚀 Step-by-Step Execution Guide

Run the script from your activated environment:

```bash
# Linux / Ubuntu
python3 QuRAM_search.py

# Windows
python QuRAM_search.py
```

### Step 1 — Select the Data Entry Mode
The interactive menu offers three execution modes:
* **`[1]` Disk-Streaming Mode (Recommended for whole genomes — kb, Mb, Gb+):**
  * Provide the path to the reference genome (`.fasta` or `.txt`), e.g., `genome.fasta`.
  * Provide one or more target DNA sequences separated by commas (e.g., `AAAATCTGTCATAAATTATC,ATTATTCTCCTTTCTTTAGT`) **or** the path to a targets `.fasta`/`.txt` file.
* **`[2]` Manual Entry Mode:** Paste the genome sequence and comma-separated target sequence(s) directly into the terminal.
* **`[3]` Built-in Quick Test (280 bp):** Immediately runs a self-contained JCVI-Syn3B 280-bp reference segment with two 20-nt anchoring targets.

### Step 2 — Configure the Quantum Oracle Hamming Threshold (`t`)
```text
-> Quantum Oracle Hamming threshold t (0 = exact, 1 = allow 1 mutation) [Enter for 0]:
```
* Press **Enter** (or type `0`) for exact matching ($d = 0$).
* Type `1` (or higher, automatically clamped to $s - 1$ for the $s$-bp QROM signature) to allow point mutations inside the blind Hamming-ball oracle.

### Example Interactive Session
```text
-> Enter option (1/2/3): 1
Enter the GENOME file name/path (e.g., genome.fasta): JCVI-syn3.0.fasta
Enter the TARGET sequence(s) separated by comma ...: AAAATCTGTCATAAATTATC,ATTATTCTCCTTTCTTTAGT
-> Quantum Oracle Hamming threshold t (0 = exact, 1 = allow 1 mutation) [Enter for 0]: 0
```

---

## 📂 Output Files

Upon completion, **QuRAM-search** exports six reproducible artifacts to the working directory:

| Output File | Description |
| :--- | :--- |
| `analysis_result.txt` | Full genomic alignment report (genome size, quantum chunk metrics, ideal vs. NISQ success at $k_{\text{opt}}$, coordinates, Hamming distance $d$, accuracy, and $\pm 40$ bp flanking context). Compatible as direct input for **QuRAM-assembly**. |
| `quram_search_circuit.txt` | ASCII diagram of the 12-qubit single-iteration ($k = 1$) QROM Grover circuit. |
| `quram_search_circuit.qasm` | Standard OpenQASM 2.0 representation of the $k = 1$ circuit. |
| `graph1_grover.png` | **Indexed Grover Amplification:** Analytical curve vs. empirical Ideal `AerSimulator` vs. NISQ `NoiseModel` across $k = 0 \dots 8$. |
| `graph2_histogram.png` | **Empirical Address Distribution:** 4-qubit address probability histogram at $k_{\text{opt}}$ highlighting the marked state `\|0101⟩` and suppressed non-target noise floor. |
| `graph3_targets.png` | **Target Alignment Fidelity:** Bar chart of match accuracy ($1 - d/L$), coordinates, and Hamming distance $d$ for each queried target. |

---

## 🔗 Related Repositories

* **Next Stage (Genome Splicing):** [QuRAM-assembly](https://github.com/INCTEngBio/QuRAM-assembly) — Disk-streamed $3' \to 5'$ reverse *in silico* genome assembler with 9-qubit $\text{MCP}(\pi)$ phase-kickback validation.
* **Foundational Purely Quantum Primitives:** [Qu-search](https://github.com/INCTEngBio/Qu-search) & [Qu-assembly](https://github.com/INCTEngBio/Qu-assembly).

---

## 👥 Authors

* **Deborah Bambil**
* **Patrícia Verdugo Pascoal**
* **Elíbio Leopoldo Rech Filho**
* **Rayane Nunes Lima**
* **Marco Antônio de Oliveira**
* **Luisa Mayumi Arake de Tacca**
