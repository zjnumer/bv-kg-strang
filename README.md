# Strang splitting with a coefficient of bounded variation

Reproduce Tables 1–3 and B.1 and Figures 1–2 in “Sharp long-time error bounds for Strang splitting of Klein-Gordon equations with coefficients of bounded variation”.

## Run

Test environment: Windows-11-10.0.26200-SP0, Python 3.13.9, XeLaTeX (TeX Live 2022, fix-cm and amsmath). Use a 64-bit Windows system for the memory check. Allow 16 GB of free memory and 20 GB of free disk space for the largest run. Run in PowerShell from this folder. Use the same thread settings for both runs.

    python -m pip install numpy==2.3.5 scipy==1.16.3 matplotlib==3.10.6 pymupdf==1.25.5 psutil==7.0.0
    $env:OPENBLAS_NUM_THREADS="1"
    $env:MKL_NUM_THREADS="1"
    $env:OMP_NUM_THREADS="1"
    
## Run one section

Each script works on its own. Files go to build/. Run the matching check after each section.

| Section | Run | Output | Check |
|---|---|---|---|
| 5.1 First-step error on the odd modes | python ex1.py | Table 1 and Figure 1a,b | python verify.py 1 |
| 5.2 Long-time convergence at fixed cutoffs | python ex2.py | Table 2 and Figure 2a,b | python verify.py 2 |
| 5.3 First-step scaling at high cutoffs | python ex3.py | Table 3 | python verify.py 3 |

Add --archive to any of the three commands to use the saved CSV files in data/. Section 5.3 needs no plotting tools.

## Run all sections

    python reproduce.py
    python verify.py

This also writes Table B.1 from the solver settings. Run the following in a fresh copy to check all saved measurements.

    python reproduce.py --archive
    python verify.py

For a full run, allow an hour or more. After a break use python reproduce.py --resume, python ex2.py --resume or python ex3.py --resume. With unchanged source files, these commands reuse the complete long-time data and finished cutoffs for Table 3 where available. Section 5.1 runs from scratch. Keep the CSV files in build/ unchanged. A temporary memory map holds the large vectors only while the calculation runs.

## Outputs and checks

1. Table 1 and Figure 1 use ex1.py with a strip coefficient, constant data, N from 16 to 512 and step 0.5/sqrt(1+N²). The table uses rho = 0.01. The plots also use 1 and 0.1. The archive input is fixed.csv.
2. Table 2 and Figure 2 use ex2.py with rough data, N from 8 to 128, three time grids and final time 0.5/rho. The table uses N = 16 and 128. The plots use the coarsest grid and histories at N = 64. The archive inputs are long.csv and history.csv.
3. Table 3 uses ex3.py for ten first steps from N = 64 to 5793. The archive input is large.csv. From N = 1024, the reference uses Gauss quadrature and a nonlinear remainder bound. The allowance includes a floating-point estimate. The normalized endpoints are rounded outwards.
4. Table B.1 gives the DOP853 settings. The runs use double precision. The reference gap or allowance must pass the one percent test in each section. For the largest runs the test uses the lower bound on the error.

Compare build/ with reference/ at the precision of each table. verify.py checks table cells and rendered plot pixels and page size. Inspect the four PDF panels for clipping and legend placement. The lines in Figure 1b nearly coincide at large N.
