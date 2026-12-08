# Configuration index

Group letters and clip values are unchanged. Each group has two tasks and five seeds per task (10 independent runs). All 80 runnable files match the corresponding configurations under `provenance/configs/`.

|Clip (group)|Configuration directory|Learning curves|
|---|---|---|
|0.01 (Z)|[Z/](Z/)|[clip = 0.01 (Z)](../figures/config_z.pdf)|
|0.025 (G)|[G/](G/)|[clip = 0.025 (G)](../figures/config_g.pdf)|
|0.05 (F)|[F/](F/)|[clip = 0.05 (F)](../figures/config_f.pdf)|
|0.1 (A)|[A/](A/)|[clip = 0.1 (A)](../figures/config_a.pdf)|
|0.2 (B)|[B/](B/)|[clip = 0.2 (B)](../figures/config_b.pdf)|
|0.3 (C)|[C/](C/)|[clip = 0.3 (C)](../figures/config_c.pdf)|
|0.5 (E)|[E/](E/)|[clip = 0.5 (E)](../figures/config_e.pdf)|
|1.0 (D)|[D/](D/)|[clip = 1.0 (D)](../figures/config_d.pdf)|

Filenames are `close_seed2201.json` through `close_seed2205.json`, and `open_seed2201.json` through `open_seed2205.json`. Use the `configs/<GROUP>/` path when training. After following the [environment setup](../environments/README.md) and exporting `PYTHONPATH="$PWD/src"`, run from the repository root. Example:

```bash
python scripts/train.py --config configs/G/open_seed2201.json --output outputs/reproduction/g_open_seed2201
```

[index.json](index.json) maps every runnable config to its corresponding configuration and hash. Historical batch folders and resource files are under [provenance/configs](../provenance/configs/); they are not the primary execution interface. Config contents still reference their original protocol names, resolved by the validator through that provenance directory.

Directories retain their original letters for lookup. This index and comparison figures are ordered by increasing clip; display labels put the parameter value first and the original letter in parentheses.
