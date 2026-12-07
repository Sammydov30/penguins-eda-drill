# Penguins EDA Drill

Full five-step exploratory data analysis on the Palmer Penguins dataset
(`seaborn.load_dataset("penguins")`): Overview → Target → Univariate →
Bivariate → Write-up.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python penguins_drill.py
```

The script loads the data via seaborn (downloaded from the
[`mwaskom/seaborn-data`](https://github.com/mwaskom/seaborn-data) GitHub repo
and cached locally) and writes five PNG plots to this folder. Plots are
git-ignored — rerun to regenerate.

> The python.org build lacks CA certificates, so the script points
> `SSL_CERT_FILE` at the `certifi` bundle before calling `load_dataset`.
