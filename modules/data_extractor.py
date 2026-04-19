"""
Data Extraction Module
Handles data extraction from Screener.in URLs and uploaded CSV/Excel files.
"""

import requests
import pandas as pd
import re
from typing import Dict, Optional, Tuple
from bs4 import BeautifulSoup


def extract_from_screener(url: str) -> Dict[str, pd.DataFrame]:
    """
    Extract financial data from Screener.in company page.
    
    Args:
        url: Screener.in company URL
        
    Returns:
        Dictionary containing Income Statement, Balance Sheet, Cash Flow, and Ratios
    """
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Find all tables with class 'data-table'
        tables = soup.find_all('table', class_='data-table')
        
        if not tables:
            # Try alternative class name
            tables = soup.find_all('table', class_='ratios-table')
        
        result = {
            'income_statement': pd.DataFrame(),
            'balance_sheet': pd.DataFrame(),
            'cash_flow': pd.DataFrame(),
            'ratios': pd.DataFrame()
        }
        
        section_names = ['income_statement', 'balance_sheet', 'cash_flow', 'ratios']
        
        for i, table in enumerate(tables[:4]):
            rows = table.find_all('tr')
            if not rows:
                continue
                
            # Extract headers from first row
            headers = [th.get_text(strip=True) for th in rows[0].find_all(['th', 'td'])]
            
            # Extract data rows
            data = []
            for row in rows[1:]:
                cells = row.find_all(['td', 'th'])
                row_data = [cell.get_text(strip=True) for cell in cells]
                if row_data:
                    data.append(row_data)
            
            if data and headers:
                df = pd.DataFrame(data, columns=headers)
                
                # Assign to appropriate section based on content analysis
                if i < len(section_names):
                    result[section_names[i]] = df
        
        return result
        
    except Exception as e:
        print(f"Error extracting from Screener.in: {str(e)}")
        return {
            'income_statement': pd.DataFrame(),
            'balance_sheet': pd.DataFrame(),
            'cash_flow': pd.DataFrame(),
            'ratios': pd.DataFrame()
        }


def extract_from_file(file_path: str, file_type: str = 'auto') -> Dict[str, pd.DataFrame]:
    """
    Extract financial data from uploaded CSV or Excel file.
    
    Args:
        file_path: Path to the file
        file_type: 'csv', 'excel', or 'auto' for auto-detection
        
    Returns:
        Dictionary containing financial statements
    """
    if file_type == 'auto':
        if file_path.endswith('.csv'):
            file_type = 'csv'
        elif file_path.endswith(('.xlsx', '.xls')):
            file_type = 'excel'
        else:
            raise ValueError("Unsupported file type. Use CSV or Excel.")
    
    result = {
        'income_statement': pd.DataFrame(),
        'balance_sheet': pd.DataFrame(),
        'cash_flow': pd.DataFrame(),
        'ratios': pd.DataFrame()
    }
    
    try:
        if file_type == 'csv':
            df = pd.read_csv(file_path)
        else:
            # Try to read multiple sheets
            excel_file = pd.ExcelFile(file_path)
            sheet_names = excel_file.sheet_names
            
            for i, sheet in enumerate(sheet_names[:4]):
                df_temp = pd.read_excel(file_path, sheet_name=sheet)
                if i == 0:
                    result['income_statement'] = df_temp
                elif i == 1:
                    result['balance_sheet'] = df_temp
                elif i == 2:
                    result['cash_flow'] = df_temp
                else:
                    result['ratios'] = df_temp
            
            # If only one sheet, try to parse it intelligently
            if len(sheet_names) == 1:
                df = pd.read_excel(file_path, sheet_name=0)
                result = _parse_single_sheet(df)
            
            return result
        
        # For CSV, try to parse intelligently
        result = _parse_single_sheet(df)
        
    except Exception as e:
        print(f"Error reading file: {str(e)}")
    
    return result


def _parse_single_sheet(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Parse a single DataFrame into multiple financial statements.
    Uses keyword matching to identify sections.
    """
    result = {
        'income_statement': pd.DataFrame(),
        'balance_sheet': pd.DataFrame(),
        'cash_flow': pd.DataFrame(),
        'ratios': pd.DataFrame()
    }
    
    # Convert all columns to string for searching
    df_str = df.astype(str)
    
    # Keywords for each section
    income_keywords = ['revenue', 'sales', 'ebitda', 'operating', 'net profit', 'eps']
    balance_keywords = ['assets', 'liabilities', 'equity', 'capital', 'reserves', 'debt']
    cashflow_keywords = ['cash flow', 'operating cash', 'investing', 'financing', 'capex']
    ratio_keywords = ['roe', 'roa', 'current ratio', 'debt', 'margin', 'turnover']
    
    # Simple heuristic: split by row indices if we can detect section headers
    income_rows = []
    balance_rows = []
    cashflow_rows = []
    ratio_rows = []
    
    for idx, row in df_str.iterrows():
        row_text = ' '.join(row.values).lower()
        
        if any(kw in row_text for kw in income_keywords):
            income_rows.append(idx)
        elif any(kw in row_text for kw in balance_keywords):
            balance_rows.append(idx)
        elif any(kw in row_text for kw in cashflow_keywords):
            cashflow_rows.append(idx)
        elif any(kw in row_text for kw in ratio_keywords):
            ratio_rows.append(idx)
    
    # Assign rows to sections
    if income_rows:
        result['income_statement'] = df.iloc[income_rows].reset_index(drop=True)
    if balance_rows:
        result['balance_sheet'] = df.iloc[balance_rows].reset_index(drop=True)
    if cashflow_rows:
        result['cash_flow'] = df.iloc[cashflow_rows].reset_index(drop=True)
    if ratio_rows:
        result['ratios'] = df.iloc[ratio_rows].reset_index(drop=True)
    
    # If no categorization worked, assign entire dataframe to income statement
    if all(df.empty for df in result.values()):
        result['income_statement'] = df
    
    return result


def create_sample_data() -> Dict[str, pd.DataFrame]:
    """
    Create sample financial data for testing purposes.
    """
    years = ['2019', '2020', '2021', '2022', '2023']
    
    # Sample Income Statement (in Crores)
    income_data = {
        'Metric': ['Revenue', 'Cost of Materials', 'Employee Costs', 'Other Expenses', 
                   'EBITDA', 'Depreciation', 'Interest', 'Profit Before Tax', 
                   'Tax', 'Net Profit', 'EPS'],
        '2019': [1000, 400, 150, 200, 250, 50, 30, 170, 50, 120, 12.0],
        '2020': [1200, 480, 180, 240, 300, 60, 35, 205, 60, 145, 14.5],
        '2021': [1500, 600, 225, 300, 375, 75, 40, 260, 75, 185, 18.5],
        '2022': [1800, 720, 270, 360, 450, 90, 45, 315, 90, 225, 22.5],
        '2023': [2200, 880, 330, 440, 550, 110, 50, 390, 110, 280, 28.0]
    }
    
    # Sample Balance Sheet (in Crores)
    balance_data = {
        'Metric': ['Share Capital', 'Reserves', 'Total Equity', 'Long-term Debt',
                   'Current Liabilities', 'Total Liabilities', 'Fixed Assets',
                   'Investments', 'Current Assets', 'Total Assets'],
        '2019': [100, 400, 500, 300, 200, 1000, 600, 100, 300, 1000],
        '2020': [100, 520, 620, 350, 230, 1200, 700, 120, 380, 1200],
        '2021': [100, 680, 780, 400, 270, 1450, 850, 150, 450, 1450],
        '2022': [100, 880, 980, 450, 320, 1750, 1000, 180, 570, 1750],
        '2023': [100, 1120, 1220, 500, 380, 2100, 1200, 220, 680, 2100]
    }
    
    # Sample Cash Flow (in Crores)
    cashflow_data = {
        'Metric': ['Operating Cash Flow', 'Investing Cash Flow', 'Financing Cash Flow',
                   'Capex', 'Free Cash Flow', 'Dividend Paid'],
        '2019': [200, -150, -30, 100, 100, 20],
        '2020': [240, -180, -40, 120, 120, 25],
        '2021': [300, -220, -50, 150, 150, 30],
        '2022': [360, -270, -60, 180, 180, 35],
        '2023': [440, -330, -70, 220, 220, 40]
    }
    
    # Sample Ratios
    ratios_data = {
        'Metric': ['ROE (%)', 'ROA (%)', 'Debt/Equity', 'Current Ratio', 
                   'Asset Turnover', 'EBITDA Margin (%)', 'Net Margin (%)',
                   'P/E Ratio', 'P/B Ratio', 'EV/EBITDA'],
        '2019': [24.0, 12.0, 0.60, 1.50, 1.00, 25.0, 12.0, 25.0, 6.0, 15.0],
        '2020': [23.4, 12.1, 0.56, 1.65, 1.00, 25.0, 12.1, 28.0, 6.5, 16.0],
        '2021': [23.7, 12.8, 0.51, 1.67, 1.03, 25.0, 12.3, 30.0, 7.0, 17.0],
        '2022': [23.0, 12.9, 0.46, 1.78, 1.03, 25.0, 12.5, 32.0, 7.5, 18.0],
        '2023': [23.0, 13.3, 0.41, 1.79, 1.05, 25.0, 12.7, 35.0, 8.0, 19.0]
    }
    
    return {
        'income_statement': pd.DataFrame(income_data),
        'balance_sheet': pd.DataFrame(balance_data),
        'cash_flow': pd.DataFrame(cashflow_data),
        'ratios': pd.DataFrame(ratios_data)
    }


def get_company_info_from_screener(url: str) -> Dict:
    """
    Extract basic company information from Screener.in page.
    """
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        info = {
            'company_name': '',
            'sector': '',
            'industry': '',
            'market_cap': '',
            'current_price': ''
        }
        
        # Extract company name
        title = soup.find('h1', class_='company-name')
        if title:
            info['company_name'] = title.get_text(strip=True)
        else:
            title = soup.find('title')
            if title:
                info['company_name'] = title.get_text(strip=True).replace('Screener', '').strip()
        
        # Try to find market cap and price
        for div in soup.find_all('div', class_='key-value'):
            text = div.get_text(strip=True).lower()
            if 'market cap' in text:
                value_div = div.find_next('div', class_='value')
                if value_div:
                    info['market_cap'] = value_div.get_text(strip=True)
            elif 'current price' in text:
                value_div = div.find_next('div', class_='value')
                if value_div:
                    info['current_price'] = value_div.get_text(strip=True)
        
        return info
        
    except Exception as e:
        print(f"Error getting company info: {str(e)}")
        return {
            'company_name': 'Unknown Company',
            'sector': 'N/A',
            'industry': 'N/A',
            'market_cap': 'N/A',
            'current_price': 'N/A'
        }
