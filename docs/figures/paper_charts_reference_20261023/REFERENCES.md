# Design references

Only visualization and evaluation conventions are adapted. No result values from these papers are mixed into the supplied experiments.

- [KIVI, ICML 2024](https://arxiv.org/abs/2402.02750): distinguish K/V quantization, precision choices, quality and system costs. Used for Figs. 1, 8, 10.
- [KVQuant, NeurIPS 2024](https://arxiv.org/abs/2401.18079): memory/quality trade-offs and component ablations (Fig. 1; Table 1). Used for Figs. 3, 6, 7, 10.
- [SnapKV, NeurIPS 2024](https://arxiv.org/abs/2404.14469): selected-position overlap (Figs. 4–5), pooling ablations and latency curves (Fig. 7). Used for Figs. 4, 5, 9.
- [PyramidKV](https://arxiv.org/abs/2406.02069): quality at multiple cache budgets with separate model panels (Fig. 4). Used for Figs. 1–3, 6.

Style: user-supplied reference image; sans-serif typography, large black-outlined pastel markers, thin lines, boxed internal legends and bold bottom panel captions, vector PDF/SVG, sparse English labels. Bars start at zero; focused point/line axes retain visible tick labels. No invented variance, interpolation fits or significance markers.
