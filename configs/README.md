# Configuration index

Group letters and clip values are unchanged. Each group has two tasks and five seeds per task (10 independent runs). All 80 runnable files are exact copies of the frozen originals.

|Group|Clip|Configuration directory|Learning curves|
|---|---:|---|---|
|A|0.1|[A/](A/)|[A (clip=0.1)](../figures/config_a.pdf)|
|B|0.2|[B/](B/)|[B (clip=0.2)](../figures/config_b.pdf)|
|C|0.3|[C/](C/)|[C (clip=0.3)](../figures/config_c.pdf)|
|D|1|[D/](D/)|[D (clip=1)](../figures/config_d.pdf)|
|E|0.5|[E/](E/)|[E (clip=0.5)](../figures/config_e.pdf)|
|F|0.05|[F/](F/)|[F (clip=0.05)](../figures/config_f.pdf)|
|G|0.025|[G/](G/)|[G (clip=0.025)](../figures/config_g.pdf)|
|Z|0.01|[Z/](Z/)|[Z (clip=0.01)](../figures/config_z.pdf)|

Filenames are `close_seed2201.json` through `close_seed2205.json`, and `open_seed2201.json` through `open_seed2205.json`. Use the `configs/<GROUP>/` path when training. After following the [environment setup](../environments/README.md) and exporting `PYTHONPATH="$PWD/src"`, run from the repository root. Example:

```bash
python scripts/train.py --config configs/G/open_seed2201.json --output outputs/reproduction/g_open_seed2201
```

[index.json](index.json) maps every runnable config to its immutable source and hash. Historical batch folders and resource files are under [provenance/configs](../provenance/configs/); they are not the primary execution interface. Config contents still reference their original protocol names, resolved by the validator through that provenance directory.

Directories are alphabetic for lookup. Comparison plots remain ordered by increasing clip: Z, G, F, A, B, C, E, D; captions always include both group and value.
