# H2O FCI Hamiltonian Matrix Calculator

This project calculates the Full Configuration Interaction (FCI) Hamiltonian matrix for the H2O molecule using PySCF, with both full and symmetry-adapted versions.

## Overview

The code generates two Hamiltonian matrices:
1. **Full FCI Matrix (441×441)**: Complete FCI space without symmetry constraints
2. **Symmetry-Adapted Matrix (133×133)**: Reduced space using C2v point group symmetry

The 133×133 dimension matches the matrix size reported in the literature for H2O/STO-3G with symmetry adaptation.

## Reference

This implementation is inspired by the methodology described in:

> Mniszewski, S.M., Dub, P.A., Tretiak, S. et al. "Reduction of the molecular hamiltonian matrix using quantum community detection." *Sci Rep* **11**, 4099 (2021). https://doi.org/10.1038/s41598-021-83561-x

## Setup Instructions

### 1. Create Python Virtual Environment

```bash
# Navigate to project directory
cd water_molecule_energy

# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
# On macOS/Linux:
source .venv/bin/activate
# On Windows:
# .venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Calculation

```bash
python h2o_fci_hamiltonian.py
```

## Output Files

The script generates the following files:

### NumPy Binary Format (.npy)
- `h2o_fci_hamiltonian_symmetry_133x133.npy` - Symmetry-adapted matrix
- `h2o_fci_hamiltonian_full_441x441.npy` - Full FCI matrix

### CSV Format (.csv)
- `h2o_fci_hamiltonian_symmetry_133x133.csv` - Symmetry-adapted matrix
- `h2o_fci_hamiltonian_full_441x441.csv` - Full FCI matrix

## Loading the Matrices

### Python (NumPy)
```python
import numpy as np

# Load symmetry-adapted matrix
sym_matrix = np.load('h2o_fci_hamiltonian_symmetry_133x133.npy')

# Load full matrix
full_matrix = np.load('h2o_fci_hamiltonian_full_441x441.npy')
```

### Python (CSV)
```python
import numpy as np

# Load from CSV
sym_matrix = np.loadtxt('h2o_fci_hamiltonian_symmetry_133x133.csv', delimiter=',')
full_matrix = np.loadtxt('h2o_fci_hamiltonian_full_441x441.csv', delimiter=',')
```

### Other Software
The CSV files can be imported into Excel, MATLAB, R, or any software that supports comma-separated values.

## Technical Details

### Molecule Specification
- **Geometry**: H2O in standard orientation
- **Basis Set**: STO-3G minimal basis (7 orbitals)
- **Electrons**: 10 electrons (5α, 5β)

### Symmetry Information
- **Point Group**: C2v
- **Ground State Symmetry**: A1
- **Orbital Symmetries**: A1, A1, B2, A1, B1, A1, B2

### Matrix Dimensions
- **Full FCI Space**: C(7,5) × C(7,5) = 21 × 21 = 441 determinants
- **Symmetry-Adapted Space**: 133 determinants (A1 symmetry only)
- **Space Reduction**: 69.8%

## Dependencies

- `pyscf>=2.0.0` - Quantum chemistry calculations
- `numpy>=1.20.0` - Numerical arrays and linear algebra
- `scipy>=1.7.0` - Scientific computing (PySCF dependency)

## System Requirements

- Python 3.8 or higher
- ~1 GB RAM for calculation
- ~10 MB disk space for output files

## Troubleshooting

### Common Issues

1. **Import Error**: Ensure virtual environment is activated and dependencies are installed
2. **Memory Error**: The calculation requires sufficient RAM; try closing other applications
3. **File Permission Error**: Ensure write permissions in the project directory

### Verification

The script outputs a summary showing:
- Matrix dimensions
- Point group symmetry
- Space reduction percentage
- File locations

Expected output should show a 133×133 symmetry-adapted matrix and 441×441 full matrix.

## License

This project is provided for educational and research purposes.