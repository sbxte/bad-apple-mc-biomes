# Recorded measurements

Timing results depend on the machine and its temperature, so the measurements behind
the paper's figures are kept here instead of being regenerated with the figures.

- `crossover_2048_12t.json`: SVD vs tiled FFT time per frame on the 2048^2 map for
  ranks 20 to 240 (`fig_crossover.pdf`, measured crossover k ≈ 174). Test machine:
  Intel Core i7-1355U, 12 threads, Dec. 2026. Re-measure with

      badapple-mc breakeven --sizes 2048 --ks 20,40,60,120,160,180,200,220,240 \
          --threads 12 --out-json data/results/crossover_2048_12t.json

  The mismatch columns are deterministic and were reproduced exactly by this command.
