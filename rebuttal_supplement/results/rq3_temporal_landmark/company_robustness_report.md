# Company-level robustness for temporally valid RQ3

Features use only the first 12, 24, or 36 months after project creation. LOO models use the best company-grouped model selected in the corresponding five-fold temporal landmark evaluation.

## Selected grouped models

| Window | Model | Five-fold pooled AUC | Five-fold fold mean ± SD |
|---:|---|---:|---:|
| 12 months | extratrees | 0.678 | 0.673 ± 0.064 |
| 24 months | deep_attentive_mlp | 0.745 | 0.723 ± 0.029 |
| 36 months | rf | 0.778 | 0.773 ± 0.049 |

## Notes

Bootstrap intervals resample companies with replacement (2000 replicates). Per-company AUC is undefined when a company contains only one outcome class; such values are reported as NA.
