# Tokopedia: Growth Quality & Unit Economics, 2024–2025

A business-analysis case study in Python, by **Muhammad Choirul Anam**.

<a href="https://colab.research.google.com/github/aroeeli/tokopedia-growth-analytics/blob/main/tokopedia_growth_unit_economics.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>

GMV grew 48% in 2025. This notebook asks whether that growth was healthy: where it came from, which orders and customers make money, where the checkout leaks, which acquisition channels pay back, and whether raising the free-shipping threshold from Rp50,000 to Rp75,000 should ship. It ends with a costed plan.

## What it found

- **2025 bought growth, not profit.** GMV +48%, driven by 58% more buyers; contribution margin fell from 1.04% to 0.94% of GMV.
- **Three in four orders sit in basket sizes that lose money.** Free shipping from Rp50k turns Rp50–75k baskets into a Rp7,222 loss each.
- **Half the acquisition budget buys buyers who never pay back.** Social ads and referral vouchers: 51% of 2025 spend, CLV/CAC below zero.
- **Android checkout leaks**, and broke for seven weeks in May–June 2025 (about 18,200 orders lost in the panel).
- **A/B test:** free shipping from Rp75k lifts contribution per visitor from Rp15 to Rp417; ship it in Tier 1–2 cities, not in Tier 3, where conversion falls past the guardrail.
- **The plan** (threshold, budget, Android fix) is worth about Rp1.5 bn a year in the panel at P50, in a 20,000-run Monte Carlo.

## Methods

KPI driver tree and log-decomposition GMV bridge · per-order unit economics · funnel analysis with ±3σ incident detection · cohort retention · CLV vs CAC and payback · A/B test with sample-ratio check, two-proportion z-test, Welch's t-test and guardrails, plus a by-tier read · RFM segmentation · Monte Carlo of the plan.

Working with 1.65 million order rows: typed loading (656 MB → 235 MB), chunked aggregation, vectorised maths throughout.

## Files

| File | What it is |
|---|---|
| `tokopedia_growth_unit_economics.ipynb` | the analysis, with every output saved |
| `tokopedia_simulator.py` | builds the dataset (seeded: same data every run, about 10 seconds) |

## Run it

Open the notebook in Colab with the badge above and choose **Runtime → Run all**. It downloads the simulator, builds the data and runs end to end in 2–3 minutes with Colab's standard packages (pandas, NumPy, SciPy, Matplotlib).

Locally: `python tokopedia_simulator.py data` builds the five CSV files.

## About the data

All data is **simulated** for this portfolio by `tokopedia_simulator.py`. It is not Tokopedia's data, and this project is not affiliated with Tokopedia, GoTo or TikTok. The cost assumptions in section 5 of the notebook are planning figures for the exercise.

Portfolio: [muhammad-choirul-anam.vercel.app](https://muhammad-choirul-anam.vercel.app)
