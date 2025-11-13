# Simple ANOVA example for a biomedical-style experiment
# one-way : temp -> chanchu
# two-way : temp x cuihuaji -> chanchu
# cuihuaji= catalyse chanchu=yield

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

# one-way ANOVA

rng = np.random.default_rng(123)

temp_list = ["T1", "T2", "T3", "T4", "T5"]   
n_rep = 4                                    

# assume different temp gives different mean chanchu
chanchu_mu = {
    "T1": 50,
    "T2": 55,
    "T3": 60,
    "T4": 63,
    "T5": 67,
}

noise = 3.0

data_one = []
for t in temp_list:
    vals = rng.normal(loc=chanchu_mu[t], scale=noise, size=n_rep)
    for v in vals:
        data_one.append({"temp": t, "chanchu": v})

df_one = pd.DataFrame(data_one)

print("=== One-way: temp -> chanchu ===")
print(df_one.head(), "\n")

model_one = smf.ols("chanchu ~ C(temp)", data=df_one).fit()
anova_one = anova_lm(model_one)
print(anova_one, "\n")

sst1 = anova_one["sum_sq"].sum()
ssa1 = anova_one.loc["C(temp)", "sum_sq"]
sse1 = anova_one.loc["Residual", "sum_sq"]

print("one-way SST/SSA/SSE:")
print("SST =", round(sst1, 4))
print("SSA =", round(ssa1, 4))
print("SSE =", round(sse1, 4), "\n")


# two-way ANOVA

rng = np.random.default_rng(456)

cuihuaji_list = ["low", "high"]   
n_cell = 4

# catalyst main effect
cuihuaji_eff = {"low": 0, "high": 3}

# jiaohu = 交互作用 (interaction effect)
jiaohu = {(t, c): 0 for t in temp_list for c in cuihuaji_list}
jiaohu[("T3", "high")] = 2
jiaohu[("T4", "high")] = 2
jiaohu[("T5", "high")] = 3

data_two = []
for t in temp_list:
    for c in cuihuaji_list:
        mu = chanchu_mu[t] + cuihuaji_eff[c] + jiaohu[(t, c)]
        vals = rng.normal(loc=mu, scale=noise, size=n_cell)
        for v in vals:
            data_two.append({"temp": t, "cuihuaji": c, "chanchu": v})

df_two = pd.DataFrame(data_two)

print("=== Two-way: temp x cuihuaji -> chanchu ===")
print(df_two.head(), "\n")

model_two = smf.ols("chanchu ~ C(temp) * C(cuihuaji)", data=df_two).fit()
anova_two = anova_lm(model_two)
print(anova_two, "\n")

ssa = anova_two.loc["C(temp)", "sum_sq"]
ssb = anova_two.loc["C(cuihuaji)", "sum_sq"]
ssab = anova_two.loc["C(temp):C(cuihuaji)", "sum_sq"]
sse = anova_two.loc["Residual", "sum_sq"]
sst = anova_two["sum_sq"].sum()

print("two-way variance:")
print("SST =", round(sst, 4))
print("SSA(temp) =", round(ssa, 4))
print("SSB(cuihuaji) =", round(ssb, 4))
print("SSAB(jiaohu) =", round(ssab, 4))
print("SSE =", round(sse, 4))
print("Check sum =", round(ssa+ssb+ssab+sse, 4), "\n")

print("Summary:")
print("- one-way only looks at temp")
print("- two-way splits the effects: temp / cuihuaji / jiaohu(interaction)")