# A Controlled Evaluation of Bidirectional YOLOv12–U-Net 3+ Interaction for Perception-Driven Parameter Recommendation in Chemical Wastewater Treatment

**Authors:** Chahira Cherif, Mohammed Maiza, Samira Chouraqui, Mustapha Kamel Abdi, Adeel Ahmad, Abdelmalik Taleb-Ahmed

**Status:** manuscript under revision (Babylonian Journal of Machine Learning).

> **About this code.** This is a reference implementation written from the manuscript's equations and settings. It is **not yet verified against the code that produced the reported results**, and it does not include the YOLOv12 or U-Net 3+ networks, their training loop, trained weights or the surrogate model.

## Summary

The study tests a bidirectional bridge between a detector and a segmentation network. The data give **insufficient evidence that the bridge is better than running the two networks in parallel**.

| Full vs. parallel | Difference (pp) | 95% CI | p |
|---|---|---|---|
| mAP@0.5 | +0.2 | [-0.14, 0.54] | 0.46 (Holm) |
| Segmentation IoU | +0.1 | [-0.19, 0.39] | 0.47 (Holm) |

Treatment outcomes in the manuscript are surrogate-model projections, not plant measurements.

## Structure

| Folder | Content |
|---|---|
| `configs/` | Settings listed in the manuscript (unknown values are `null`) |
| `data/` | Data description and partition manifest template (no plant data) |
| `notebooks/` | Recomputes the statistical comparison |
| `results/` | Summary values copied from the manuscript (not per-seed outputs) |
| `src/` | Interaction bridge, recommendation module, metrics, perturbations, statistics |

## Use

```bash
pip install -r requirements.txt
python -m src.stats
```

## Data availability

The images and SCADA records are confidential under agreements with the participating facilities and are not publicly available.

## License

CC BY 4.0 (see `LICENSE`).
