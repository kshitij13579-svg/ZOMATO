# Zomato Data-Driven Growth Dashboard

**Group 03** | SP Jain School of Global Management | DAIDM Session 5 Assignment

A Streamlit dashboard applying Bariş Karaman's 9-part *Data-Driven Growth with Python* framework to solve three real Zomato business problems using synthetic data.

## Problems Covered

| # | Problem | Technique | Articles |
|---|---------|-----------|----------|
| 1 | Customer Churn & Retention | RFM Segmentation + CLV Prediction + Churn Prediction | 1–4 |
| 2 | Promotional Spend Waste | Next Purchase Day + Market Response + Uplift Modeling | 5–8 |
| 3 | No Experimentation Culture | A/B Testing Framework | 9 |

## Dashboard Tabs

- **Overview**: Zomato KPIs, GOV decomposition, monthly trends
- **RFM Segmentation**: Interactive clustering with segment profiles
- **CLV Prediction**: Lifetime value tiers and budget allocation
- **Churn Prediction**: XGBoost model with feature importance
- **Uplift & A/B Testing**: 4-quadrant uplift framework and experiment results

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set `app.py` as the main file
5. Deploy

## Team

- Mehul Sinha
- Kshitij Singh
- Shambhavi Chaturvedi
- Prema Katriel Vase (Kate)
- Vansh Mehrotra

## References

Based on [Bariş Karaman's Data-Driven Growth with Python](https://medium.com/@karamanbk) series (9 articles).
