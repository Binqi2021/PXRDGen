# MP20 Dataset Format

## Overview

| Split | Samples | File |
|-------|---------|------|
| Train | 27,136 | `data/mp20/train.pt` |
| Valid | 9,047 | `data/mp20/valid.pt` |
| Test | 9,046 | `data/mp20/test.pt` |
| **Total** | **45,229** | |

Each `.pt` file is a Python list of dicts, loaded via `torch.load(path, weights_only=False)`.

## Fields

| Key | Type | Description |
|-----|------|-------------|
| `mp_id` | `str` | Materials Project unique ID, e.g. `"mp-1221227"` |
| `spacegroup` | `int` | Space group number (1–230) |
| `cif` | `str` | Full CIF file content (pymatgen-generated) |
| `graph_arrays` | `tuple(5)` | Crystal structure arrays (see below) |
| `xrd_array` | `np.ndarray (7501,) float64` | Simulated PXRD pattern, normalized to [0, 1]. Training uses first 7500 points (last point dropped). |
| `formation_energy_per_atom` | `float` | DFT formation energy (eV/atom) |

## `graph_arrays` Structure

A tuple of 5 elements:

| Index | Content | Shape | Dtype | Description |
|-------|---------|-------|-------|-------------|
| `[0]` | `frac_coords` | `(num_atoms, 3)` | float64 | Fractional coordinates in unit cell |
| `[1]` | `atom_types` | `(num_atoms,)` | int64 | Atomic numbers (e.g. 11=Na, 8=O, 44=Ru) |
| `[2]` | `lengths` | `(3,)` | float64 | Lattice lengths `[a, b, c]` in Angstroms |
| `[3]` | `angles` | `(3,)` | float64 | Lattice angles `[alpha, beta, gamma]` in degrees |
| `[4]` | `num_atoms` | scalar `int` | — | Number of atoms in the unit cell |

---

## Example Samples

### Sample 0: Na3MnCoNiO6 (`mp-1221227`)

```
mp_id:            mp-1221227
spacegroup:       1 (P 1)
formula:          Na3Mn1Co1Ni1O6
formation_energy: -1.6375 eV/atom
num_atoms:        12

lengths: [3.0293, 5.6371, 7.9776] Å
angles:  [107.51, 100.94, 90.00] °

atom_types: [11, 11, 11, 25, 27, 28, 8, 8, 8, 8, 8, 8]
             Na   Na   Na   Mn   Co   Ni  O  O  O  O  O  O

frac_coords (12 × 3):
  Na  [0.6665, 0.0018, 0.3330]
  Na  [0.0001, 0.9997, 0.0002]
  Na  [0.3320, 0.9957, 0.6641]
  Mn  [0.4998, 0.5007, 0.9996]
  Co  [0.1737, 0.4935, 0.3475]
  Ni  [0.8330, 0.5058, 0.6659]
  O   [0.0723, 0.6901, 0.1446]
  O   [0.4187, 0.6983, 0.8374]
  O   [0.7412, 0.7108, 0.4824]
  O   [0.9292, 0.3055, 0.8585]
  O   [0.2488, 0.2914, 0.4975]
  O   [0.5846, 0.3067, 0.1692]

xrd_array: shape=(7501,), range=[0.0061, 1.0000]
```

### Sample 100: RuRh4 (`mp-1219522`)

```
mp_id:            mp-1219522
spacegroup:       1 (P 1)
formula:          Ru1Rh4
formation_energy: 0.0135 eV/atom
num_atoms:        5

lengths: [2.7225, 2.7225, 11.1588] Å
angles:  [82.99, 82.99, 60.00] °

atom_types: [44, 45, 45, 45, 45]
             Ru   Rh   Rh   Rh   Rh

frac_coords (5 × 3):
  Ru  [0.0000, 0.0000, 0.0000]
  Rh  [0.6011, 0.6011, 0.1968]
  Rh  [0.1998, 0.1998, 0.4006]
  Rh  [0.8002, 0.8002, 0.5994]
  Rh  [0.3989, 0.3989, 0.8032]

xrd_array: shape=(7501,), range=[0.0009, 1.0000]
```
