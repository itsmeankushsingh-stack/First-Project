# AI-Powered Financial Analysis Dashboard

A comprehensive institutional-grade financial analysis system built with Python and Streamlit.

## Features

- **Multiple Input Methods**: Screener.in URL, CSV/Excel upload, or sample data
- **Comprehensive Ratio Analysis**: Profitability, Liquidity, Leverage, Efficiency ratios
- **DCF Valuation**: Full discounted cash flow model with WACC calculation
- **Forecasting**: 5-year revenue and margin projections
- **Scenario Analysis**: Bull, Base, and Bear case scenarios
- **Risk Assessment**: Altman Z-Score and Piotroski F-Score
- **DuPont Analysis**: ROE decomposition into components
- **AI Insights**: Automated investment recommendations
- **Interactive Charts**: Plotly visualizations for all key metrics
- **Export Capability**: Download analysis results as CSV

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

Then open your browser to http://localhost:8501

## Project Structure

```
financial_analysis_dashboard/
├── app.py                      # Main Streamlit application
├── modules/
│   ├── data_extractor.py       # Data extraction from Screener.in / uploads
│   ├── data_processor.py       # Data cleaning and structuring
│   ├── financial_analysis.py   # Ratio analysis, common size statements
│   ├── forecasting.py          # Revenue/margin forecasting
│   ├── beta_regression.py      # Beta calculation via regression
│   ├── cost_of_capital.py      # CAPM, Cost of Debt, WACC
│   ├── dcf_valuation.py        # DCF model and intrinsic value
│   ├── comparable_analysis.py  # Comparable company valuation
│   ├── dupont_analysis.py      # DuPont ROE decomposition
│   ├── altman_zscore.py        # Bankruptcy risk score
│   └── ai_insights.py          # AI-generated insights
├── utils/
│   ├── charts.py               # Plotly chart utilities
│   └── helpers.py              # Helper functions
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Modules Overview

### 1. Data Extraction
- Scrapes financial data from Screener.in URLs
- Parses uploaded CSV/Excel files
- Includes sample data generator for testing

### 2. Financial Analysis
- Common Size Statements (% of revenue/assets)
- Comprehensive ratio analysis (Profitability, Liquidity, Leverage, Efficiency)

### 3. Forecasting
- Revenue growth projections based on historical CAGR
- EBITDA and net margin forecasts
- Capex and working capital projections
- Bull/Base/Bear scenario analysis

### 4. Valuation
- Beta calculation via regression against market index
- CAPM cost of equity
- WACC calculation
- DCF valuation with terminal value
- Comparable company analysis (P/E, EV/EBITDA, P/B)

### 5. Risk Analysis
- Altman Z-Score for bankruptcy prediction
- Piotroski F-Score for financial strength

### 6. DuPont Analysis
- Three-stage and five-stage ROE decomposition

### 7. AI Insights
- Automated strength/weakness identification
- Investment recommendation (BUY/HOLD/SELL)
- Risk and opportunity assessment

## Requirements

- Python 3.8+
- streamlit
- pandas
- numpy
- plotly
- yfinance
- scikit-learn
- scipy
- beautifulsoup4
- requests

## License

MIT License
