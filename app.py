"""
AI-Powered Financial Analysis Dashboard
Main Streamlit Application
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from typing import Dict, Optional
import warnings

# Import all modules
from modules.data_extractor import (
    extract_from_screener, 
    extract_from_file, 
    create_sample_data,
    get_company_info_from_screener
)
from modules.data_processor import normalize_financials, structure_for_analysis, get_latest_values
from modules.financial_analysis import (
    comprehensive_ratio_analysis,
    calculate_common_size_income,
    calculate_common_size_balance,
    create_ratio_summary_table
)
from modules.forecasting import create_full_forecast, scenario_forecast
from modules.beta_regression import create_beta_analysis
from modules.cost_of_capital import comprehensive_wacc_analysis
from modules.dcf_valuation import perform_dcf_valuation, sensitivity_analysis
from modules.comparable_analysis import get_valuation_multiples, get_typical_peer_multiples, compare_with_peers
from modules.dupont_analysis import calculate_dupont_components, dupont_summary
from modules.altman_zscore import comprehensive_risk_analysis
from modules.ai_insights import generate_ai_insights, format_insights_for_display
from utils.charts import (
    create_revenue_trend_chart,
    create_profit_margin_chart,
    create_ratio_bar_chart,
    create_dcf_waterfall_chart,
    create_football_field_chart,
    create_dupont_chart,
    create_scenario_chart
)
from utils.helpers import format_currency, format_percentage, create_valuation_indicator

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="AI Financial Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
.big-font {
    font-size: 20px !important;
    font-weight: bold;
}
.metric-card {
    background-color: #f0f2f6;
    padding: 20px;
    border-radius: 10px;
    margin: 10px 0;
}
.positive { color: green; }
.negative { color: red; }
.neutral { color: orange; }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'company_name' not in st.session_state:
        st.session_state.company_name = ""
    if 'analysis_complete' not in st.session_state:
        st.session_state.analysis_complete = False
    if 'results' not in st.session_state:
        st.session_state.results = {}


def load_sample_data():
    """Load sample data for demonstration."""
    st.session_state.data = create_sample_data()
    st.session_state.company_name = "Sample Company Ltd."
    st.session_state.analysis_complete = False


def run_analysis(data: Dict[str, pd.DataFrame], current_price: float = None) -> Dict:
    """Run complete financial analysis."""
    results = {}
    
    # Structure data
    structured = structure_for_analysis(data)
    results['structured'] = structured
    
    # Ratio Analysis
    ratios = comprehensive_ratio_analysis(data)
    results['ratios'] = ratios
    
    # Common Size Statements
    results['common_size_income'] = calculate_common_size_income(data.get('income_statement', pd.DataFrame()))
    results['common_size_balance'] = calculate_common_size_balance(data.get('balance_sheet', pd.DataFrame()))
    
    # Forecasting
    forecast = create_full_forecast(data, forecast_years=5)
    results['forecast'] = forecast
    
    # Scenario Analysis
    scenarios = scenario_forecast(data, forecast_years=5)
    results['scenarios'] = scenarios
    
    # Beta Analysis (using default beta if ticker not available)
    results['beta'] = {'adjusted_beta': 1.0, 'raw_beta': 1.0}  # Default
    
    # WACC Analysis
    wacc_analysis = comprehensive_wacc_analysis(data, beta=1.0, current_price=current_price)
    results['wacc'] = wacc_analysis
    
    # DCF Valuation
    wacc = wacc_analysis['wacc']['wacc']
    dcf_result = perform_dcf_valuation(
        data=data,
        wacc=wacc,
        current_price=current_price,
        shares_outstanding=10  # Default assumption
    )
    results['dcf'] = dcf_result
    
    # Comparable Analysis
    multiples = get_valuation_multiples(data, current_price=current_price)
    peer_multiples = get_typical_peer_multiples('General')
    peer_comparison = compare_with_peers(multiples, peer_multiples)
    results['multiples'] = multiples
    results['peer_comparison'] = peer_comparison
    
    # DuPont Analysis
    dupont = calculate_dupont_components(data)
    results['dupont'] = dupont
    
    # Risk Analysis
    risk = comprehensive_risk_analysis(data)
    results['risk'] = risk
    
    # AI Insights
    insights = generate_ai_insights(
        data=data,
        ratios=ratios,
        dcf_result=dcf_result,
        risk_analysis=risk,
        forecast=forecast,
        current_price=current_price
    )
    results['insights'] = insights
    
    return results


def render_sidebar():
    """Render sidebar with input options."""
    st.sidebar.title("📥 Input Options")
    
    input_method = st.sidebar.radio(
        "Select Input Method:",
        ["Screener.in URL", "Upload File", "Use Sample Data"]
    )
    
    data = None
    company_name = ""
    
    if input_method == "Screener.in URL":
        url = st.sidebar.text_input("Enter Screener.in URL:", placeholder="https://www.screener.in/company/RELIANCE/")
        
        if st.sidebar.button("Fetch Data"):
            if url and 'screener.in/company/' in url.lower():
                with st.spinner("Fetching data from Screener.in..."):
                    try:
                        data = extract_from_screener(url)
                        company_info = get_company_info_from_screener(url)
                        company_name = company_info.get('company_name', 'Unknown Company')
                        
                        if all(df.empty for df in data.values()):
                            st.sidebar.warning("Could not extract data. Try using Sample Data instead.")
                        else:
                            st.sidebar.success(f"Loaded: {company_name}")
                    except Exception as e:
                        st.sidebar.error(f"Error: {str(e)}")
            else:
                st.sidebar.error("Please enter a valid Screener.in URL")
    
    elif input_method == "Upload File":
        uploaded_file = st.sidebar.file_uploader("Upload CSV/Excel file", type=['csv', 'xlsx', 'xls'])
        
        if uploaded_file is not None:
            with st.spinner("Processing uploaded file..."):
                try:
                    # Save temporarily
                    temp_path = f"/tmp/{uploaded_file.name}"
                    with open(temp_path, 'wb') as f:
                        f.write(uploaded_file.getvalue())
                    
                    data = extract_from_file(temp_path)
                    company_name = uploaded_file.name.split('.')[0]
                    st.sidebar.success(f"Loaded: {company_name}")
                except Exception as e:
                    st.sidebar.error(f"Error processing file: {str(e)}")
    
    elif input_method == "Use Sample Data":
        if st.sidebar.button("Load Sample Data"):
            sample = create_sample_data()
            data = sample
            company_name = "Sample Company Ltd."
            st.sidebar.success("Sample data loaded successfully!")
    
    return data, company_name


def render_company_overview(results: Dict, company_name: str):
    """Render company overview section."""
    st.header("🏢 Company Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Get key metrics
    ratios = results.get('ratios', {})
    profitability = ratios.get('Profitability', {})
    
    with col1:
        roe = profitability.get('ROE (%)', 0)
        st.metric("ROE", f"{roe:.1f}%", delta=None)
    
    with col2:
        net_margin = profitability.get('Net Profit Margin (%)', 0)
        st.metric("Net Margin", f"{net_margin:.1f}%", delta=None)
    
    with col3:
        leverage = ratios.get('Leverage', {})
        debt_equity = leverage.get('Debt/Equity', 0)
        st.metric("Debt/Equity", f"{debt_equity:.2f}", delta=None)
    
    with col4:
        dupont = results.get('dupont', {})
        roa = profitability.get('ROA (%)', 0)
        st.metric("ROA", f"{roa:.1f}%", delta=None)


def render_financial_statements(data: Dict[str, pd.DataFrame]):
    """Render financial statements section."""
    st.header("📄 Financial Statements")
    
    tab1, tab2, tab3 = st.tabs(["Income Statement", "Balance Sheet", "Cash Flow"])
    
    with tab1:
        if not data.get('income_statement', pd.DataFrame()).empty:
            st.dataframe(data['income_statement'], use_container_width=True)
        else:
            st.info("No income statement data available")
    
    with tab2:
        if not data.get('balance_sheet', pd.DataFrame()).empty:
            st.dataframe(data['balance_sheet'], use_container_width=True)
        else:
            st.info("No balance sheet data available")
    
    with tab3:
        if not data.get('cash_flow', pd.DataFrame()).empty:
            st.dataframe(data['cash_flow'], use_container_width=True)
        else:
            st.info("No cash flow data available")


def render_ratio_analysis(results: Dict):
    """Render ratio analysis section."""
    st.header("📊 Ratio Analysis")
    
    ratios = results.get('ratios', {})
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Profitability Ratios")
        prof = ratios.get('Profitability', {})
        for ratio, value in prof.items():
            if value:
                st.write(f"**{ratio}:** {value:.2f}" + ("%" if "Margin" in ratio or "RO" in ratio else ""))
    
    with col2:
        st.subheader("Liquidity & Leverage")
        liq = ratios.get('Liquidity', {})
        lev = ratios.get('Leverage', {})
        for ratio, value in {**liq, **lev}.items():
            if value:
                st.write(f"**{ratio}:** {value:.2f}")
    
    # Chart
    if any(ratios.values()):
        fig = create_ratio_bar_chart(ratios)
        st.plotly_chart(fig, use_container_width=True)


def render_valuation_section(results: Dict, current_price: float = None):
    """Render valuation section."""
    st.header("💰 Valuation Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("DCF Valuation")
        dcf = results.get('dcf', {})
        
        if dcf:
            intrinsic_value = dcf.get('intrinsic_value_per_share', 0)
            st.metric("Intrinsic Value per Share", f"₹{intrinsic_value:.2f}")
            
            if current_price and current_price > 0:
                upside = ((intrinsic_value - current_price) / current_price) * 100
                indicator = create_valuation_indicator(intrinsic_value, current_price)
                st.markdown(f"**{indicator['text']}**")
            
            # WACC details
            wacc = results.get('wacc', {})
            if wacc:
                st.write(f"**WACC:** {wacc['wacc']['wacc_pct']:.2f}%")
    
    with col2:
        st.subheader("Valuation Multiples")
        multiples = results.get('multiples', {})
        for mult, value in multiples.items():
            if value:
                st.write(f"**{mult}:** {value:.2f}")
    
    # DCF Waterfall
    if results.get('dcf'):
        fig = create_dcf_waterfall_chart(results['dcf'])
        st.plotly_chart(fig, use_container_width=True)


def render_forecasting_section(results: Dict):
    """Render forecasting section."""
    st.header("📈 Forecasting & Scenarios")
    
    forecast = results.get('forecast', {})
    
    if forecast.get('revenue') is not None and not forecast['revenue'].empty:
        # Revenue forecast chart
        fig = create_forecast_chart(forecast['revenue'])
        st.plotly_chart(fig, use_container_width=True)
    
    # Scenario analysis
    scenarios = results.get('scenarios', {})
    if scenarios:
        st.subheader("Scenario Analysis (Bull/Base/Bear)")
        fig = create_scenario_chart(scenarios)
        st.plotly_chart(fig, use_container_width=True)


def render_risk_section(results: Dict):
    """Render risk analysis section."""
    st.header("⚠️ Risk Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Altman Z-Score")
        risk = results.get('risk', {})
        altman = risk.get('altman_z_public', {})
        
        z_score = altman.get('z_score', 0)
        st.metric("Z-Score", f"{z_score:.2f}")
        st.write(f"**Assessment:** {altman.get('interpretation', 'N/A')}")
    
    with col2:
        st.subheader("Piotroski F-Score")
        piotroski = risk.get('piotroski_f_score', {})
        f_score = piotroski.get('f_score', 0)
        st.metric("F-Score", f"{f_score}/9")
        st.write(f"**Strength:** {piotroski.get('strength', 'N/A')}")


def render_dupont_section(results: Dict):
    """Render DuPont analysis section."""
    st.header("🔍 DuPont Analysis")
    
    dupont = results.get('dupont', {})
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = create_dupont_chart(dupont)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.write(dupont_summary(dupont))


def render_ai_insights(results: Dict):
    """Render AI insights section."""
    st.header("🤖 AI Investment Insights")
    
    insights = results.get('insights', {})
    
    if insights:
        # Executive summary
        st.subheader("Executive Summary")
        st.info(insights.get('executive_summary', 'No summary available'))
        
        # Strengths and Weaknesses
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("💪 Strengths")
            for s in insights.get('strengths', []):
                st.success(f"✓ {s}")
        
        with col2:
            st.subheader("⚠️ Weaknesses")
            for w in insights.get('weaknesses', []):
                st.warning(f"✗ {w}")
        
        # Opportunities and Risks
        col3, col4 = st.columns(2)
        
        with col3:
            st.subheader("🚀 Opportunities")
            for o in insights.get('opportunities', []):
                st.info(f"➤ {o}")
        
        with col4:
            st.subheader("⚡ Risks")
            for r in insights.get('risks', []):
                st.error(f"⚠ {r}")
        
        # Investment Recommendation
        st.subheader("🎯 Investment Recommendation")
        rec = insights.get('investment_recommendation', {})
        
        rec_col1, rec_col2, rec_col3 = st.columns(3)
        
        with rec_col1:
            rating = rec.get('recommendation', 'HOLD')
            color = 'green' if 'BUY' in rating else ('red' if 'SELL' in rating else 'orange')
            st.markdown(f"<h3 style='color: {color}; text-align: center;'>{rating}</h3>", unsafe_allow_html=True)
        
        with rec_col2:
            st.metric("Confidence", rec.get('confidence', 'MEDIUM'))
        
        with rec_col3:
            target = rec.get('target_price', 0)
            st.metric("Target Price", f"₹{target:.2f}")


def render_charts_section(data: Dict[str, pd.DataFrame], results: Dict):
    """Render charts section."""
    st.header("📊 Charts & Visualizations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Revenue trend
        fig = create_revenue_trend_chart(data.get('income_statement', pd.DataFrame()))
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Profit margins
        fig = create_profit_margin_chart(data.get('income_statement', pd.DataFrame()))
        st.plotly_chart(fig, use_container_width=True)


def main():
    """Main application function."""
    st.title("📊 AI-Powered Financial Analysis Dashboard")
    st.markdown("---")
    
    # Initialize session state
    initialize_session_state()
    
    # Render sidebar
    data, company_name = render_sidebar()
    
    # Current price input
    st.sidebar.header("💵 Valuation Inputs")
    current_price = st.sidebar.number_input(
        "Current Stock Price (₹)",
        min_value=0.0,
        value=1000.0,
        step=10.0
    )
    
    # Store data in session state
    if data is not None and all(not df.empty for df in data.values() if isinstance(df, pd.DataFrame)):
        st.session_state.data = data
        st.session_state.company_name = company_name
    
    # Run analysis button
    if st.session_state.data is not None:
        if st.sidebar.button("🚀 Run Full Analysis"):
            with st.spinner("Running comprehensive financial analysis..."):
                try:
                    results = run_analysis(st.session_state.data, current_price)
                    st.session_state.results = results
                    st.session_state.analysis_complete = True
                    st.sidebar.success("Analysis complete!")
                except Exception as e:
                    st.sidebar.error(f"Analysis error: {str(e)}")
    
    # Display results
    if st.session_state.analysis_complete and st.session_state.results:
        results = st.session_state.results
        company_name = st.session_state.company_name
        
        st.markdown(f"### Analysis for: {company_name}")
        st.markdown("---")
        
        # Create tabs for different sections
        tab_overview, tab_statements, tab_ratios, tab_valuation, \
        tab_forecast, tab_risk, tab_dupont, tab_charts, tab_ai = st.tabs([
            "🏢 Overview",
            "📄 Statements",
            "📊 Ratios",
            "💰 Valuation",
            "📈 Forecast",
            "⚠️ Risk",
            "🔍 DuPont",
            "📉 Charts",
            "🤖 AI Insights"
        ])
        
        with tab_overview:
            render_company_overview(results, company_name)
        
        with tab_statements:
            render_financial_statements(st.session_state.data)
        
        with tab_ratios:
            render_ratio_analysis(results)
        
        with tab_valuation:
            render_valuation_section(results, current_price)
        
        with tab_forecast:
            render_forecasting_section(results)
        
        with tab_risk:
            render_risk_section(results)
        
        with tab_dupont:
            render_dupont_section(results)
        
        with tab_charts:
            render_charts_section(st.session_state.data, results)
        
        with tab_ai:
            render_ai_insights(results)
        
        # Export option
        st.markdown("---")
        st.subheader("📥 Export Results")
        
        # Create summary DataFrame for export
        summary_data = {
            'Metric': [],
            'Value': []
        }
        
        ratios = results.get('ratios', {}).get('Profitability', {})
        for k, v in ratios.items():
            if v:
                summary_data['Metric'].append(k)
                summary_data['Value'].append(v)
        
        if summary_data['Metric']:
            export_df = pd.DataFrame(summary_data)
            csv = export_df.to_csv(index=False)
            st.download_button(
                label="Download Summary as CSV",
                data=csv,
                file_name=f"{company_name}_analysis.csv",
                mime="text/csv"
            )
    
    else:
        # Welcome message when no data loaded
        st.markdown("""
        ### Welcome to the AI-Powered Financial Analysis Dashboard!
        
        This tool provides comprehensive financial analysis including:
        
        - 📊 **Financial Statement Analysis** - Income Statement, Balance Sheet, Cash Flow
        - 📈 **Ratio Analysis** - Profitability, Liquidity, Leverage, Efficiency ratios
        - 💰 **DCF Valuation** - Intrinsic value calculation with WACC
        - 🔮 **Forecasting** - Revenue and margin projections
        - ⚠️ **Risk Analysis** - Altman Z-Score, Piotroski F-Score
        - 🔍 **DuPont Analysis** - ROE decomposition
        - 🤖 **AI Insights** - Automated investment recommendations
        
        **Get started by:**
        1. Enter a Screener.in URL, OR
        2. Upload a CSV/Excel file with financial data, OR
        3. Load sample data for demonstration
        
        Then click "Run Full Analysis" to generate comprehensive insights!
        """)


if __name__ == "__main__":
    main()
