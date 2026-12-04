"""Physical constants and unit conventions used throughout the package.

Units
-----
* energy        : eV
* length        : Angstrom (A)
* wave vector   : 1/A
* conductance   : e^2/h unless stated otherwise

The only dimensionful constant needed by the k.p models is hbar^2 / (2 m0).
"""

#: hbar^2 / (2 m0) in eV * A^2  (CODATA 2018: 3.80998212 eV A^2)
E0 = 3.80998212

#: conversion 1 nm^-1 = 0.1 A^-1
NM_INV = 0.1
