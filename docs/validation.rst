Validation
==========

Validation is performed against:

- The reference ``virtual-casing`` C++ implementation.
- SIMSOPT virtual casing tests and benchmarks.
- Analytical or semi-analytical test cases (e.g., axisymmetric surfaces).

The default suite uses generated analytic cases and needs no downloaded data.
Upstream C++ and SIMSOPT parity data live in a checksummed release archive,
rather than in git. Fetch them and run the scheduled suite with:

.. code-block:: bash

   python tools/fetch_reference_data.py
   pytest -m "large or reference"

The ``input.QH_finitebeta`` VMEC input under ``examples/inputs/`` remains in
the repository because it is small and useful in examples.

Test Categories
---------------

1. **Surface Operator Parity**

   - FFT-based resampling and derivatives match C++ outputs.
   - Surface normals, dot/cross products, and area elements match dumps.

2. **Kernel Parity**

   - Laplace and Biot-Savart kernels match analytic formulas and reference
     scaling (``1/(4*pi)``).

3. **Boundary Integral Parity**

   - Singular-corrected ``LaplaceFxdU`` matches reference at ~1e-3
     relative error on small grids.
   - Singular-corrected ``LaplaceFxd2U`` (Hedgehog order 8) matches
     reference at ~5e-3 relative error on the GradB parity case.
   - Baseline direct-sum ``LaplaceFxdU`` matches reference up to
     singular-correction errors.
   - Double-layer self-test returns the ``-0.5`` principal value for constant density.

4. **End-to-End Virtual Casing Parity**

   - ``VirtualCasingTestData`` B/GradB datasets are regenerated in JAX and
     matched against C++ dumps (``case_testdata_axisym``).
   - Baseline ``ComputeB`` using direct-sum integrals matches reference
     within coarse tolerances.
   - Singular-corrected ``ComputeB`` achieves ~1e-4 relative error on
     small grids.
   - Internal ``ComputeB`` matches reference on the internal parity cases
     (``case_vc_int`` and ``case_simsopt_int``).
   - ``ComputeGradB`` matches reference within ~5e-3 on the GradB parity
     case.
   - ``VirtualCasingJAX.compute_external_gradB`` matches reference on
     the internal test case and SIMSOPT VMEC case.
   - ``VirtualCasingJAX.compute_internal_gradB`` is validated independently
     against analytic synthetic loop fields, the total-field decomposition,
     and vacuum symmetry/divergence identities. Historical internal-GradB
     dumps are not treated as an oracle because they encode the former
     sign-only implementation.
   - ``VirtualCasingJAX.compute_external_B`` matches reference on the
     internal test case and SIMSOPT VMEC case.
   - ``VirtualCasingJAX.compute_internal_B`` matches reference on the
     internal test case and SIMSOPT VMEC case.
   - ``VirtualCasingJAX.compute_external_B`` matches the W7-X parity case
     (``case_vc_w7x``) to ~1e-3 relative error.
   - ``VirtualCasingJAX.compute_external_gradB`` matches the W7-X parity
     case (``case_vc_w7x``) to ~2e-2 relative error.
   - Large-grid parity cases (``case_vc_large``, ``case_vc_w7x_large``,
     ``case_simsopt_large``) exercise higher-resolution B/GradB paths.
   - Off-surface B/GradB parity includes larger target sets via
     ``case_vc_large``.
   - Autodiff of ``compute_external_B_autodiff`` matches the C++
     ``ComputeGradB`` outputs on both parity cases.
   - ``B_external_normal`` matches reference for SIMSOPT and BIEST test cases.
   - Off-surface ``ComputeBOffSurf`` baseline is validated using
     upsampled direct-sum quadrature.
   - Off-surface adaptive refinement is validated against the reference
     for small target sets.
   - Off-surface ``ComputeGradBOffSurf`` matches reference on the
     internal virtual-casing test case.
   - Off-surface adaptive ``GradB`` is validated against a finite-difference
     gradient of ``ComputeBOffSurf``.

Accuracy Against An Exact Field
-------------------------------

The oracle of ``tests/test_offsurface_level_choice.py`` has a known answer on
both sides: a surface with ``R0 = 1``, ``a = 0.3`` and ``nfp = 3``, carrying a
circular filament on its axis (inside) and the current on the z axis
(outside). The internal field on the surface is then the filament field, and
the external field is the z-axis field. Errors are the maximum over the grid
relative to the largest ``|B|`` on the surface, in float64 on a CPU. The
internal and external limits agree to the digits shown.

On the surface (``VirtualCasingJAX.compute_internal_B`` and
``compute_external_B``, the quadrature grid chosen from ``digits``),
``(nphi per period) x (ntheta)`` data:

.. list-table::
   :header-rows: 1

   * - Surface, data grid
     - digits 3
     - digits 6
     - digits 9
     - digits 12
   * - Axisymmetric torus, 12 x 24
     - 1.0e-5
     - 1.7e-8
     - 7.0e-10
     - 5.3e-12
   * - Axisymmetric torus, 32 x 64
     - 3.4e-6
     - 1.4e-8
     - 3.4e-10
     - 1.1e-11
   * - Rotating ellipse (``delta = 0.08``), 12 x 24
     - 4.3e-5
     - 4.1e-5
     - 4.1e-5
     - 4.1e-5
   * - Rotating ellipse, 16 x 32
     - 6.0e-6
     - 2.9e-6
     - 2.9e-6
     - 2.9e-6
   * - Rotating ellipse, 24 x 48
     - 3.6e-6
     - 1.6e-8
     - 1.5e-8
     - 1.5e-8
   * - Rotating ellipse, 32 x 64
     - 2.7e-6
     - 4.2e-10
     - 1.4e-10
     - 7.4e-11

On the axisymmetric torus the error follows ``10**-digits`` to within a factor
of ten. On the rotating ellipse it stops at a floor set by the resolution of
the boundary data. This floor falls spectrally with the data grid (4e-5, 3e-6,
1.5e-8 and 7e-11 on the four grids). Raising ``digits`` does not lower it, so
sample the boundary field more finely instead.

Next to the surface (``VirtualCasingExteriorField.B_and_derivatives_accurate_xyz``
on 32 x 48 data, six targets per distance, digits 6 and 9), the error is
1.6e-11 to 1.5e-10 at distances of 0.1, 0.01, 1e-3, 1e-4, 1e-6 and 0 minor
radii on both sides. That is the data-resolution floor of this case. The
returned error estimate, 1e-8 to 1e-7, bounds it.

Tolerance Policy
----------------

We use strict tolerances for small grids and looser tolerances for
large-scale problems where floating point and algorithmic noise
are amplified.
