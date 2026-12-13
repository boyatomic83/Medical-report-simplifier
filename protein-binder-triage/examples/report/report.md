# Binder triage report

- Designs in: **500**
- Passed full funnel: **60**
- Ordered (top-N): **48** into `pET28a_cHis` (NdeI / XhoI)

## Thresholds

| min_plddt | max_ipae | min_iptm | max_rmsd | max_gravy | max_hydrophobic_run | max_free_cysteines |
| --- | --- | --- | --- | --- | --- | --- |
| 85.0 | 10.0 | 0.5 | 1.5 | 0.3 | 6 | 2 |

## Attrition funnel

| stage | n_in | n_pass | n_fail | pass_rate |
| --- | --- | --- | --- | --- |
| input | 500 | 500 | 0 | 1.0 |
| confidence | 500 | 110 | 390 | 0.22 |
| interface | 110 | 67 | 43 | 0.6091 |
| self_consistency | 67 | 63 | 4 | 0.9403 |
| developability | 63 | 60 | 3 | 0.9524 |

## Top-ranked designs

_Ranked by composite score; `passed` = survived the full funnel. A high score with `passed=False` is usually a confident fold vetoed on developability (the 'great score, won't express' case)._

| id | passed | score | plddt | ipae | iptm | rmsd | gravy | free_cysteines | longest_hydrophobic_run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| demo_0111 | True | 0.788 | 90.24 | 2.75 | 0.792 | 0.869 | -1.444 | 0 | 2 |
| demo_0038 | True | 0.776 | 88.92 | 3.32 | 0.752 | 0.71 | -0.329 | 0 | 2 |
| demo_0188 | True | 0.775 | 94.23 | 3.74 | 0.801 | 0.953 | -1.271 | 0 | 3 |
| demo_0205 | True | 0.767 | 98.6 | 4.38 | 0.655 | 0.861 | -1.142 | 0 | 2 |
| demo_0234 | True | 0.766 | 90.49 | 3.96 | 0.78 | 0.863 | -0.784 | 0 | 2 |
| demo_0321 | True | 0.763 | 87.2 | 2.94 | 0.718 | 0.521 | -0.66 | 0 | 4 |
| demo_0499 | True | 0.758 | 87.89 | 2.6 | 0.796 | 0.947 | -0.59 | 0 | 4 |
| demo_0001 | False | 0.754 | 92.38 | 3.27 | 0.656 | 0.26 | 0.37 | 6 | 3 |
| demo_0221 | True | 0.751 | 91.37 | 3.74 | 0.688 | 0.379 | 0.184 | 0 | 4 |
| demo_0465 | True | 0.75 | 91.95 | 4.01 | 0.739 | 0.918 | -1.103 | 0 | 3 |

## DNA order summary

| name | insert_len_bp | gc_percent | cai | sites_removed | n_warnings |
| --- | --- | --- | --- | --- | --- |
| demo_0111_pET28a_cHis | 219 | 53.4 | 1.0 | 0 | 0 |
| demo_0038_pET28a_cHis | 252 | 54.4 | 1.0 | 0 | 0 |
| demo_0188_pET28a_cHis | 222 | 49.1 | 1.0 | 0 | 0 |
| demo_0205_pET28a_cHis | 255 | 53.3 | 1.0 | 0 | 0 |
| demo_0234_pET28a_cHis | 240 | 52.1 | 1.0 | 0 | 0 |
| demo_0321_pET28a_cHis | 219 | 57.1 | 1.0 | 0 | 1 |
| demo_0499_pET28a_cHis | 267 | 51.7 | 1.0 | 0 | 0 |
| demo_0221_pET28a_cHis | 261 | 56.7 | 1.0 | 0 | 0 |
| demo_0465_pET28a_cHis | 273 | 55.3 | 1.0 | 0 | 0 |
| demo_0176_pET28a_cHis | 240 | 44.6 | 1.0 | 0 | 0 |

_Full orders in `orders.csv` / `orders.fasta`._
