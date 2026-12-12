# SystemGuard AI

Unsupervised anomaly detection in server metrics (SMD dataset) – SWE403 Capstone Project, Group 5.

## Setup
```
pip install torch scikit-learn scipy numpy matplotlib
git clone https://github.com/NetManAIOps/OmniAnomaly
```
Copy `OmniAnomaly/ServerMachineDataset` to `data/ServerMachineDataset` in this folder, or set `SMD_DIR` to its location.
Outputs go to this folder by default; set `SG_DIR` to use another working folder.

## Run
```
python run.py iforest 0        # one detector, one seed, all 28 machines -> scores/
python evaluate_all.py         # -> results/results.json
python make_figs.py            # -> results/summary.json and figures/
```
Methods: `random`, `seasonal_mad`, `iforest`, `usad`, `usad_paper`, `tranad`. Seeds 0–2 for iforest, usad, usad_paper and tranad; seed 0 only for random and seasonal_mad.

## Notes
- P/R/F1, F1-PA and event counts are micro-averaged over the 28 machines; AP is the mean of per-machine AP.
- Standard deviations are sample standard deviations over seeds (ddof=1).
- Oracle thresholds (oracle_f1, oracle_pa) use test labels, separately per machine; they are for comparison only.

`results/` holds the numbers used in the end-of-semester report.
