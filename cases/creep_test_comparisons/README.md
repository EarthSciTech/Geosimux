# Comparisons with laboratory creep tests

Drained material-point simulations with the production constitutive laws, fitted to and
tested against published laboratory data on sandstone. Calibration and held-out tests are
fixed in the scripts (`DESIGN` in `fit_b.py`, `SPECIMENS` in `fit_a2.py`).

| Case | Data | Script |
| --- | --- | --- |
| A | Slochteren sandstone, poroelastic and pore-volume response: Pijnenburg et al. (2019), GFZ Data Services, doi:10.5880/fidgeo.2019.013 (CC BY 4.0) | `case_a.py` |
| A2 | Slochteren sandstone, stress relaxation: Pijnenburg et al. (2018), GFZ Data Services, doi:10.5880/fidgeo.2018.005 (CC BY 4.0) | `fit_a2.py`, `refine_a2.py` |
| B | Bleursville sandstone, creep at 20, 75 and 150 °C: Jefferd et al. (2025), NERC EDS National Geoscience Data Centre, doi:10.5285/164834e4-efda-44c7-9bd2-aa0641482227 (Open Government Licence) | `prep_b.py`, `fit_b.py` |

The datasets are not part of this repository. Download each archive from its DOI landing
page, extract it unmodified (for example under `data/external/<case>/`, which git ignores)
and pass the folders below. `case_a.py` also needs `openpyxl` (`pip install openpyxl`).

```bash
export PYTHONPATH=src:cases/creep_test_comparisons
R=results/creep_test_comparisons; mkdir -p $R
# A: the "01_Mechanical-data" folder of the 2019 archive
python3 cases/creep_test_comparisons/case_a.py "<A>/01_Mechanical-data" $R/case_a.json
# A2: the "Mechanical data" folder of the 2018 archive
python3 cases/creep_test_comparisons/fit_a2.py prep "<A2>/Mechanical data" $R/A2
for law in L1 L2 L3; do python3 cases/creep_test_comparisons/fit_a2.py fit $R/A2 $law $R/fit_a2_$law.json; done
python3 cases/creep_test_comparisons/refine_a2.py $R/A2 $R/fit_a2_L2.json 2 $R/refine_a2_L2.json
# B: the folder with the SS*data.csv files of the archive
python3 cases/creep_test_comparisons/prep_b.py "<B>" $R/B
for T in 20 75 150; do for law in L1 L2 L3; do
  python3 cases/creep_test_comparisons/fit_b.py $R/B $T $law $R/fit_b_${T}_${law}.json
done; done
```
