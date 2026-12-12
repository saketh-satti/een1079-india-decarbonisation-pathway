# India energy decarbonisation pathway model (EEN1079 Assignment II)

Python model behind the report "A transitional pathway to a net-zero CO2 energy system for India by 2065" (Saketh Devi Sree Tej Satti, Dublin City University).

## Files

- `india_pathway.py`: model core (inventory, demand, hourly dispatch, costs, EROI)
- `analysis.py`: runs the NZ65 and REF scenarios, sensitivity and Monte Carlo analysis, and writes all figures and CSV tables
- `h2_module.py`: wind-to-hydrogen electrolyser sizing (method adapted from Gunawan et al., Energies 13(7) 1798, 2020)
- `out/`: the figures and CSV results used in the report

## How to run

Tested with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18 and matplotlib 3.11.

```
pip install numpy pandas scipy matplotlib
python3 analysis.py out
python3 h2_module.py out
```

The full analysis takes about ten minutes. All random processes use seed 42, so results are reproducible. The hourly profiles are synthetic and calibrated to Indian conditions; see the report's methodology section for details and data sources.
