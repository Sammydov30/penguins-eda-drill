"""
Chapter 2 drill — full five-step EDA flow on the Penguins dataset.

Run with the project venv:
    cd /Users/mac/Documents/data-science-course
    source .venv/bin/activate
    python penguins/penguins_drill.py

Target variable: species.
Steps: Overview -> Target -> Univariate -> Bivariate -> Write-up.
Figures are saved as PNGs in this folder (no GUI needed).
"""

# --- make sns.load_dataset work on python.org builds that lack CA certs ---
import os
import certifi
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from pathlib import Path
import matplotlib
matplotlib.use("Agg")            # non-interactive backend: save to file, don't pop a window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

HERE = Path(__file__).parent
sns.set_theme(style="whitegrid")


def banner(text):
    print("\n" + "=" * 64)
    print(text)
    print("=" * 64)


def save(fig, name):
    path = HERE / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved plot -> {name}")


# Load fresh — this drill stands alone, no Chapter 1 results needed.
p = sns.load_dataset("penguins")   # 344 penguins

# ----------------------------------------------------------------------
# 1. OVERVIEW
# ----------------------------------------------------------------------
banner("1. OVERVIEW — shape, info, % missing")
print("shape:", p.shape)
print()
p.info()
print("\n% missing per column:")
print((p.isnull().mean() * 100).round(1).astype(str) + " %")

# ----------------------------------------------------------------------
# 2. TARGET — species
# ----------------------------------------------------------------------
banner("2. TARGET — value_counts on species (balanced?)")
counts = p["species"].value_counts()
print(counts)
print("\nas proportions:")
print((p["species"].value_counts(normalize=True) * 100).round(1).astype(str) + " %")
imbalance = counts.max() / counts.min()
print(f"\nmajority/minority ratio = {imbalance:.2f}  "
      f"({'roughly balanced' if imbalance < 2 else 'imbalanced'})")

# ----------------------------------------------------------------------
# 3. UNIVARIATE
# ----------------------------------------------------------------------
banner("3a. UNIVARIATE — body_mass_g: histogram + skew")
mass = p["body_mass_g"].dropna()
print(f"skew(body_mass_g) = {mass.skew():.3f}  "
      f"({'right-skewed' if mass.skew() > 0.5 else 'left-skewed' if mass.skew() < -0.5 else 'fairly symmetric'})")
fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(mass, kde=True, ax=ax)
ax.set_title(f"body_mass_g (skew = {mass.skew():.2f})")
save(fig, "01_body_mass_hist.png")

banner("3b. UNIVARIATE — flipper_length_mm: boxplot + IQR outlier rule")
flip = p["flipper_length_mm"].dropna()
q1, q3 = flip.quantile(0.25), flip.quantile(0.75)
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
outliers = flip[(flip < low) | (flip > high)]
print(f"Q1={q1}, Q3={q3}, IQR={iqr}")
print(f"IQR fences: [{low}, {high}]")
print(f"outliers by the 1.5*IQR rule: {len(outliers)}")
if len(outliers):
    print("  values:", sorted(outliers.tolist()))
fig, ax = plt.subplots(figsize=(7, 3))
sns.boxplot(x=flip, ax=ax)
ax.set_title(f"flipper_length_mm — {len(outliers)} IQR outlier(s)")
save(fig, "02_flipper_boxplot.png")

# ----------------------------------------------------------------------
# 4. BIVARIATE
# ----------------------------------------------------------------------
banner("4a. BIVARIATE — median body_mass_g per species")
med_mass = p.groupby("species")["body_mass_g"].median()
print(med_mass)
fig, ax = plt.subplots(figsize=(7, 4))
sns.boxplot(data=p, x="species", y="body_mass_g", ax=ax)
ax.set_title("body_mass_g by species")
save(fig, "03_mass_by_species_box.png")

banner("4b. BIVARIATE — crosstab species x island")
ct = pd.crosstab(p["species"], p["island"])
print(ct)
print("\nSpecies found on only ONE island:")
for sp in ct.index:
    islands = ct.columns[ct.loc[sp] > 0].tolist()
    if len(islands) == 1:
        print(f"  {sp:10s} -> only {islands[0]}")

banner("4c. BIVARIATE — flipper vs mass (hue=species) + corr heatmap")
fig, ax = plt.subplots(figsize=(7, 5))
sns.scatterplot(data=p, x="flipper_length_mm", y="body_mass_g",
                hue="species", ax=ax)
ax.set_title("flipper_length_mm vs body_mass_g")
save(fig, "04_flipper_vs_mass_scatter.png")

num = p.select_dtypes("number")
corr = num.corr()
print("correlation matrix (numeric columns):")
print(corr.round(2))
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
ax.set_title("Correlation heatmap")
save(fig, "05_corr_heatmap.png")

# ----------------------------------------------------------------------
# 5. WRITE-UP — 4 findings in plain English (data-driven)
# ----------------------------------------------------------------------
banner("5. WRITE-UP — 4 findings")
findings = [
    f"Classes are {'roughly balanced' if imbalance < 2 else 'imbalanced'}: "
    f"Adelie {counts.get('Adelie', 0)}, Gentoo {counts.get('Gentoo', 0)}, "
    f"Chinstrap {counts.get('Chinstrap', 0)} (max/min ratio {imbalance:.2f}).",

    f"Gentoo are by far the heaviest (median {med_mass.get('Gentoo', float('nan')):.0f} g) "
    f"vs Adelie {med_mass.get('Adelie', float('nan')):.0f} g and "
    f"Chinstrap {med_mass.get('Chinstrap', float('nan')):.0f} g.",

    "Island is almost a giveaway for species: Gentoo live only on Biscoe and "
    "Chinstrap only on Dream, so island strongly predicts species.",

    f"Flipper length and body mass are strongly positively correlated "
    f"(r = {corr.loc['flipper_length_mm', 'body_mass_g']:.2f}); the scatter separates "
    f"Gentoo (long flippers, heavy) from the other two.",
]
for i, f in enumerate(findings, 1):
    print(f"{i}. {f}")

banner("Done — 5 PNGs written to the penguins/ folder")
