# KMS states of the abelian quantum double with interacting anyons

Yitzchak Shmalo

[Paper (PDF)](kms-states-of-interacting-anyons.pdf)

Take Kitaev's quantum double model of a finite abelian group on the square lattice and let its anyons
interact through any bounded finite range function of the charges and fluxes.

- The KMS states at inverse temperature beta are in one-to-one correspondence with the Gibbs measures of
  the classical lattice gas of charges and fluxes with the same energy.
- Weak interactions leave exactly one KMS state.
- For the toric code with bounded charge energies and a ferromagnetic coupling between neighbouring
  plaquette operators there are exactly two extremal KMS states below the Onsager temperature and one
  above. For Z/3Z with a Potts coupling there are three below the Potts critical temperature.

Interactions which do not commute with the vertex and plaquette operators, non-abelian groups and three
dimensions are not covered.

## Files

- `kms-states-of-interacting-anyons.tex`: the source of the paper.
- `code/`: the programs, their output, and the two figure files that the source reads. No proof depends on
  them.

## Running the code

Python 3 with numpy.

```
cd code
python strip.py          # transfer matrix on a cylinder; writes strip.out, figa.tex, figb.tex
python lemma_check.py    # exact enumeration, Z/2Z fluxes on a 4x4 box
python lemma_check3.py   # exact enumeration, Z/3Z fluxes on a 3x3 box
```
