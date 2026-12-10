# embedding-search
Duke Math 465 Final - Study aims to determine how much nearest neighbor recall is lost when a database is searched after random Gaussian Projection into `m` dimensions.

The files are set up such that files under src relate to data generation, projections, search, bounds and estimates. Experiments are just the scripts to run the empirical tests.

The following is local env set up instructions.

pip install -r requirements.txt

Run each experiment as a module from the repository root:

python -m experiments.collapse

Each one prints a summary and writes its figures to the results file. Consult the written report for more information on experiments and methodology.

`collapse` - Recall loss over intrinsic dimension and projection dimension, plotted against ell/sqrt(m) 
`sharpness` - Loss normalized by ell/sqrt(m), with ell = 1 as a negative control 
`database_size` - Loss as the database grows from 1,000 to 1,000,000 points 
`neighbor_count` - Loss as a function of the number of neighbors k 
`swap` - Swap probability formula checked against Monte Carlo 
`bound` - Distance-only bound compared to the observed loss 
`scifact` - Per-query loss on SciFact embeddings against local intrinsic dimension 

