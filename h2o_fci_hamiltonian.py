import numpy as np
from pyscf import gto, scf, fci, symm

# Define H2O molecule geometry with symmetry
mol = gto.Mole()
mol.atom = '''
O  0.0000  0.0000  0.1173
H  0.0000  0.7572 -0.4692
H  0.0000 -0.7572 -0.4692
'''
mol.basis = 'sto-3g'
mol.symmetry = True  # Enable point group symmetry
mol.build()
print(f"Point group: {mol.groupname}")

# Perform SCF calculation
mf = scf.RHF(mol)
mf.run()

# Get one- and two-electron integrals in MO basis
norb = mol.nao
nelec = mol.nelectron
h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
eri = mol.intor('int2e')
h2e = np.einsum('pqrs,pi,qj,rk,sl->ijkl', eri, mf.mo_coeff, mf.mo_coeff, mf.mo_coeff, mf.mo_coeff)

# Symmetry-adapted FCI calculation using direct symmetry solver
from pyscf.fci import direct_spin1_symm


cisolver = direct_spin1_symm.FCI(mol)
cisolver.wfnsym = 'A1'  # Ground state symmetry for C2v

# Set orbital symmetries (convert to integers and numpy array)
orbsym_labels = symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, mf.mo_coeff)
cisolver.orbsym = np.array([symm.irrep_name2id(mol.groupname, s) for s in orbsym_labels])
print(f"Orbital symmetries: {orbsym_labels}")
print(f"Orbital symmetry IDs: {cisolver.orbsym}")
print(f"Molecule irrep names: {mol.irrep_name}")
print(f"Molecule irrep IDs: {mol.irrep_id}")
print(f"Wavefunction symmetry ID: {symm.irrep_name2id(mol.groupname, cisolver.wfnsym)}")

# Get symmetry-adapted CI space size
nelec_tuple = (nelec//2, nelec//2)  # (n_alpha, n_beta)
print(f"\nBefore FCI kernel:")
print(f"Expected full CI space: {fci.cistring.num_strings(norb, nelec//2)**2}")

e_fci, ci_vec = cisolver.kernel(h1e, h2e, norb, nelec_tuple)
ci_size = ci_vec.size

# Check if symmetry is actually being applied
if hasattr(cisolver, 'sym_allowed_idx'):
    print(f"Symmetry allowed indices length: {len(cisolver.sym_allowed_idx) if cisolver.sym_allowed_idx is not None else 'None'}")
else:
    print("No sym_allowed_idx attribute found")
print(f"SYMMETRY-ADAPTED FCI:")
print(f"Point group: {mol.groupname}")
print(f"Ground state symmetry: {cisolver.wfnsym}")
print(f"Actual CI vector size: {ci_size}")
print(f"CI vector shape: {ci_vec.shape}")
print(f"FCI energy: {e_fci}")

# Check if this is actually symmetry-adapted
if ci_size == 441:
    print("WARNING: CI space size equals full space - symmetry may not be working")
else:
    print(f"SUCCESS: CI space reduced from 441 to {ci_size}")

# Full FCI without symmetry for comparison - need separate molecule
mol_nosym = gto.Mole()
mol_nosym.atom = mol.atom
mol_nosym.basis = mol.basis
mol_nosym.symmetry = False  # Explicitly disable symmetry
mol_nosym.build()

mf_nosym = scf.RHF(mol_nosym)
mf_nosym.run()

cisolver_nosym = fci.FCI(mol_nosym, mf_nosym.mo_coeff)
na = fci.cistring.num_strings(norb, nelec//2)
nb = fci.cistring.num_strings(norb, nelec//2)
ci_size_nosym = na * nb

print(f"\nFULL FCI (no symmetry):")
print(f"Total FCI space size: {ci_size_nosym}")

# Build full FCI Hamiltonian matrix

h1e_nosym = mf_nosym.mo_coeff.T @ mf_nosym.get_hcore() @ mf_nosym.mo_coeff
eri_nosym = mol_nosym.intor('int2e')
h2e_nosym = np.einsum('pqrs,pi,qj,rk,sl->ijkl', eri_nosym, mf_nosym.mo_coeff, mf_nosym.mo_coeff, mf_nosym.mo_coeff, mf_nosym.mo_coeff)

full_hamiltonian = np.zeros((ci_size_nosym, ci_size_nosym))
for i in range(ci_size_nosym):
    ci_vec_full = np.zeros(ci_size_nosym)
    ci_vec_full[i] = 1.0
    hc = cisolver_nosym.contract_2e(h2e_nosym, ci_vec_full.reshape(na, nb), norb, (nelec//2, nelec//2))
    hc += cisolver_nosym.contract_1e(h1e_nosym, ci_vec_full.reshape(na, nb), norb, (nelec//2, nelec//2))
    full_hamiltonian[:, i] = hc.flatten()

print(f"Full FCI Hamiltonian matrix shape: {full_hamiltonian.shape}")

# Extract symmetry-allowed indices and build reduced Hamiltonian
if hasattr(cisolver, 'sym_allowed_idx') and cisolver.sym_allowed_idx is not None:
    # Get the actual symmetry-reduced space
    sym_idx = np.concatenate(cisolver.sym_allowed_idx)
    n_sym = len(sym_idx)
    print(f"\nSymmetry-reduced space size: {n_sym}")
    
    # Build reduced Hamiltonian matrix
    reduced_hamiltonian = np.zeros((n_sym, n_sym))
    
    for i, idx_i in enumerate(sym_idx):
        unit_vec = np.zeros_like(ci_vec)
        unit_vec.flat[idx_i] = 1.0
        hc = cisolver.contract_2e(h2e, unit_vec, norb, nelec_tuple)
        hc += cisolver.contract_1e(h1e, unit_vec, norb, nelec_tuple)
        
        for j, idx_j in enumerate(sym_idx):
            reduced_hamiltonian[j, i] = hc.flat[idx_j]
    
    hamiltonian = reduced_hamiltonian
    ci_size = n_sym
else:
    # Fallback to full matrix
    print("\nUsing full matrix (symmetry indices not available)")
    full_hamiltonian = np.zeros((ci_size, ci_size))
    for i in range(ci_size):
        unit_vec = np.zeros_like(ci_vec)
        unit_vec.flat[i] = 1.0
        hc = cisolver.contract_2e(h2e, unit_vec, norb, nelec_tuple)
        hc += cisolver.contract_1e(h1e, unit_vec, norb, nelec_tuple)
        full_hamiltonian[:, i] = hc.flatten()
    hamiltonian = full_hamiltonian

print(f"\nMolecule: {mol.atom}")
print(f"Basis set: {mol.basis}")
print(f"Number of orbitals: {norb}")
print(f"Number of electrons: {nelec}")
print(f"Matrix reduction: 441 -> {hamiltonian.shape[0]} ({100*(1-hamiltonian.shape[0]/441):.1f}% reduction)")
print(f"Final Hamiltonian matrix shape: {hamiltonian.shape}")
if hamiltonian.shape[0] == 133:
    print("SUCCESS: Got 133x133 matrix matching the paper!")
elif hamiltonian.shape[0] < 441:
    print(f"Partial success: Reduced from 441 to {hamiltonian.shape[0]}")
else:
    print("No reduction achieved")

# Save both matrices to files (NumPy and CSV formats)
print("\nSaving matrices...")

# Save symmetry-adapted matrix
sym_filename_npy = f'h2o_fci_hamiltonian_symmetry_{hamiltonian.shape[0]}x{hamiltonian.shape[1]}.npy'
sym_filename_csv = f'h2o_fci_hamiltonian_symmetry_{hamiltonian.shape[0]}x{hamiltonian.shape[1]}.csv'
np.save(sym_filename_npy, hamiltonian)
np.savetxt(sym_filename_csv, hamiltonian, delimiter=',', fmt='%.10e')
print(f"Symmetry-adapted Hamiltonian saved to {sym_filename_npy} and {sym_filename_csv}")

# Save full FCI matrix
full_filename_npy = f'h2o_fci_hamiltonian_full_{full_hamiltonian.shape[0]}x{full_hamiltonian.shape[1]}.npy'
full_filename_csv = f'h2o_fci_hamiltonian_full_{full_hamiltonian.shape[0]}x{full_hamiltonian.shape[1]}.csv'
np.save(full_filename_npy, full_hamiltonian)
np.savetxt(full_filename_csv, full_hamiltonian, delimiter=',', fmt='%.10e')
print(f"Full FCI Hamiltonian saved to {full_filename_npy} and {full_filename_csv}")
# Display matrix previews
print("\nSymmetry-adapted Hamiltonian (first 5x5 block):")
print(hamiltonian[:5, :5])
print("\nFull FCI Hamiltonian (first 5x5 block):")
print(full_hamiltonian[:5, :5])

print(f"\nSUMMARY:")
print(f"- Molecule: H2O in STO-3G basis")
print(f"- Point group: {mol.groupname}")
print(f"- Full FCI space: {full_hamiltonian.shape[0]}x{full_hamiltonian.shape[1]}")
print(f"- Symmetry-adapted space: {hamiltonian.shape[0]}x{hamiltonian.shape[1]}")
print(f"- Space reduction: {100*(1-hamiltonian.shape[0]/full_hamiltonian.shape[0]):.1f}%")
print(f"- Files saved: .npy and .csv formats for both matrices")
