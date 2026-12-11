# Quantum isometries of noncommutative cubes and spheres

**Opus 5.5, Astra 6.2 and Lynx 2.1** — December 2026

## Summary

To any reflection group Z_2^{*N} → Γ → Z_2^N which is invariant under permutations of the generators correspond a noncommutative cube Γ^ and a noncommutative sphere S^{N-1}_Γ. The paper computes the affine quantum isometry groups of these spaces, with the following main results:

- The diagonal torus of the affine quantum isometry group of both spaces is the cube Γ^ itself, and their quantum reflection groups are both equal to Γ^ ⋊ S_N, which in the uniform case is the easy quantum group H_N^Γ of Raum and Weber.
- For Γ uniform and N ≥ 3, the quantum isometry group of the sphere is O_N, O_N^* or H_N^Γ, according to Γ being classical, half-commutative, or neither.
- For the cubes, the equality G^+ = H_N^Γ holds for the half-commutative groups, for certain Coxeter groups, and whenever the shortest relators satisfy a simple counting condition. It fails in general: there are uniform reflection groups whose cubes have non-easy quantum isometry groups.
- The quantum isometry groups of the diamond spheres are the easy quantum groups H_N^{◇k}, for any N ≥ 3 and k ≥ 2.
- The path cubes, coming from reflections at crossing distances, have H_N^{D'} as quantum isometry group.
- For the right-angled Coxeter groups, the quantum isometry group of the cube is the semidirect product by the graph automorphisms precisely when 3 conditions on the graph hold, one of them being that its quantum automorphism group is classical.

## Contents

- the paper, as PDF and TeX source
- the programs used for the computations in the paper
- LICENSE (MIT)

## Programs

| File | Content | Section |
|------|---------|---------|
| categories.py | intertwiners of the cube quantum isometry groups at N = 3, up to the 4th tensor power | 7 |
| witness.py | the non-easy counterexample: shortest relators, counting numbers, noncommuting squares | 9 |
| diamond.py | relations of degree 4 and 6 on the diamond spheres, from random models, and partial trace check | 10 |
| pathgroup.py | the relation words of length 30 of the path group, and their halves | 11 |
| pathmodels.py | matrix models of the path cube quantum isometry group | 11 |
| pathrigidity.py | first order deformations of these models | 11 |
| pathcheck.cpp | census of the short relators of the path groups on 4 to 7 letters | 11 |
| coxeter.py | intertwiner computations for the cubes of right-angled Coxeter groups | 12 |
| graph_rational.py | exact rational check of the Coxeter cube computations | 12 |

## Running the code

The Python programs use Python 3 with numpy and scipy, and pathmodels.py and pathrigidity.py also use jax. Run them with `python3 file.py`. The C++ program compiles with `c++ -std=c++17 -O3 pathcheck.cpp -o pathcheck`, and runs with `./pathcheck`.

