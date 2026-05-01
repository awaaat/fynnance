"""
=========================
geospatial_financial_calcs.py
=========================
Financial Data — Module 6: Geospatial Risk & Climate Intelligence
WorldQuant University | Real-World Application Engine

Lessons covered
---------------
L2 – Satellite Imagery (NDVI, thermal, change detection)
L3 – Climate Data & Geographically Weighted Regression (GWR)

CORE INNOVATION
---------------
Uses satellite vegetation indices (NDVI) + climate data + GWR to model
how climate impacts asset returns *differently* across regions.

Example: Drought in Iowa (corn exposure) has different portfolio impact
than drought in Argentina (soybean exposure). GWR reveals regional sensitivities.
"""

import os
import json
import numpy as np
import pandas as pd
import geopandas as gpd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Spatial/Climate imports
from shapely.geometry import Point
import pyproj
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
from scipy.stats import linregress

# Financial data
import yfinance as yf

# ============================================================================
# 1. PORTFOLIO PROCESSING
# ============================================================================

def parse_portfolio_csv(csv_data: str) -> pd.DataFrame:
    """
    Parse CSV portfolio data.
    
    Expected columns:
    - ticker: Stock symbol (AAPL, DE, ADM, etc.)
    - quantity: Number of shares held
    - location: Address or region (optional)
    - asset_class: Stock/ETF/REIT/Commodity (optional)
    - region_name: Geographic region for GWR analysis (Iowa, Brazil, etc.)
    - latitude: Manual lat (optional)
    - longitude: Manual lon (optional)
    
    Returns DataFrame with normalized columns.
    """
    try:
        # Parse CSV
        df = pd.read_csv(__import__('io').StringIO(csv_data))
        
        # Normalize columns
        df.columns = df.columns.str.lower().str.strip()
        
        # Required
        if 'ticker' not in df.columns:
            raise ValueError("CSV must include 'ticker' column")
        
        # Optional geocoding
        if 'latitude' not in df.columns:
            df['latitude'] = None
        if 'longitude' not in df.columns:
            df['longitude'] = None
        if 'region_name' not in df.columns:
            df['region_name'] = 'Unknown'
        
        # Fill defaults
        df['asset_class'] = df.get('asset_class', 'Stock')
        df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce').fillna(1)
        
        return df
        
    except Exception as e:
        raise ValueError(f"CSV parsing failed: {str(e)}")


def geocode_portfolio(portfolio: pd.DataFrame, 
                     manual_lat_lon: Dict[str, Tuple[float, float]] = None) -> pd.DataFrame:
    """
    Geocode portfolio holdings to lat/lon coordinates.
    
    Args:
        portfolio: DataFrame with ticker, location, region_name
        manual_lat_lon: Dict mapping region_name → (lat, lon)
        
    Returns:
        Portfolio with latitude/longitude populated
    """
    portfolio = portfolio.copy()
    
    # Use manual overrides if provided
    if manual_lat_lon:
        for region, (lat, lon) in manual_lat_lon.items():
            portfolio.loc[portfolio['region_name'] == region, 'latitude'] = lat
            portfolio.loc[portfolio['region_name'] == region, 'longitude'] = lon
    
    # Fill nulls with region centroids (simplified)
    region_centroids = {
        'Iowa': (42.0115, -93.2105),
        'Nebraska': (41.4925, -99.9018),
        'Illinois': (40.3495, -88.9861),
        'Brazil': (-14.2350, -51.9253),
        'Argentina': (-38.4161, -63.6167),
        'Kenya': (-0.0236, 37.9062),
        'India': (20.5937, 78.9629),
    }
    
    for region, (lat, lon) in region_centroids.items():
        mask = (portfolio['latitude'].isna()) & (portfolio['region_name'] == region)
        portfolio.loc[mask, 'latitude'] = lat
        portfolio.loc[mask, 'longitude'] = lon
    
    # Default for unknowns
    portfolio['latitude'] = portfolio['latitude'].fillna(0.0)
    portfolio['longitude'] = portfolio['longitude'].fillna(0.0)
    
    return portfolio


def cluster_portfolio_by_region(portfolio: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Cluster portfolio holdings by geographic region.
    
    Returns dict: region_name → holdings DataFrame
    """
    return {region: group for region, group in portfolio.groupby('region_name')}


# ============================================================================
# 2. SATELLITE DATA: NDVI PROCESSING
# ============================================================================

def fetch_ndvi_timeseries(latitude: float, longitude: float, 
                         years_back: int = 5) -> pd.DataFrame:
    """
    Simulate NDVI timeseries for a location.
    
    In production, this would fetch from USGS Landsat via Google Earth Engine
    or USGS Earth Explorer API. For demo, we generate realistic synthetic data.
    
    NDVI = (NIR - Red) / (NIR + Red)
    Range: -1 to +1, where:
      > 0.6 = dense healthy vegetation
      0.4-0.6 = moderate vegetation
      0.2-0.4 = sparse vegetation / stressed
      < 0.2 = bare soil / drought
    
    Args:
        latitude, longitude: Location
        years_back: How many years of data to generate
        
    Returns:
        DataFrame with date and NDVI values (16-day Landsat revisit cycle)
    """
    
    # Start date
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365.25 * years_back)
    
    # Generate 16-day intervals (Landsat revisit cycle)
    dates = pd.date_range(start_date, end_date, freq='16D')
    
    # Synthetic NDVI: seasonal pattern + noise + regional trend
    n_dates = len(dates)
    
    # Base seasonal pattern (higher in growing season)
    day_of_year = np.array([(d - datetime(d.year, 1, 1)).days for d in dates])
    seasonal = 0.5 + 0.25 * np.sin(2 * np.pi * day_of_year / 365.25)
    
    # Regional bias (tropical regions higher)
    regional_bias = 0.1 if latitude > 30 or latitude < -30 else 0.0
    
    # Long-term trend (slight degradation in many regions)
    trend = np.linspace(0, -0.05 * (years_back / 10), n_dates)
    
    # Noise + drought events
    noise = np.random.normal(0, 0.05, n_dates)
    
    # Simulate drought years (2012, 2020)
    drought_mask = np.zeros(n_dates)
    for drought_year in [2012, 2020]:
        drought_indices = np.where((dates.year == drought_year) & 
                                  (dates.month >= 6) & 
                                  (dates.month <= 9))[0]
        drought_mask[drought_indices] = -0.15
    
    # Combine
    ndvi = seasonal + regional_bias + trend + noise + drought_mask
    ndvi = np.clip(ndvi, -1, 1)  # Bound to valid range
    
    return pd.DataFrame({
        'date': dates,
        'ndvi': ndvi,
        'latitude': latitude,
        'longitude': longitude
    })


def calculate_ndvi_anomalies(ndvi_df: pd.DataFrame, 
                            window: int = 52) -> pd.DataFrame:
    """
    Calculate NDVI anomalies (current value - historical average).
    
    High negative anomaly = vegetation stress, possible drought.
    
    Args:
        ndvi_df: DataFrame with date, ndvi
        window: Rolling window for comparison (weeks, ~1 year = 26)
        
    Returns:
        DataFrame with anomaly column added
    """
    ndvi_df = ndvi_df.copy()
    
    # 1-year rolling mean
    ndvi_df['ndvi_rolling_mean'] = ndvi_df['ndvi'].rolling(window=window, 
                                                             center=True).mean()
    
    # Anomaly = current - historical mean
    ndvi_df['ndvi_anomaly'] = ndvi_df['ndvi'] - ndvi_df['ndvi_rolling_mean']
    
    # Stress indicator (0-100, where 100 = severe stress)
    ndvi_df['stress_score'] = np.clip(
        50 - (ndvi_df['ndvi_anomaly'] / 0.2) * 50,  # Normalize
        0, 100
    )
    
    return ndvi_df.dropna(subset=['stress_score'])


# ============================================================================
# 3. CLIMATE DATA INTEGRATION
# ============================================================================

def fetch_climate_data(latitude: float, longitude: float,
                      years_back: int = 5) -> pd.DataFrame:
    """
    Simulate climate timeseries (temperature, precipitation, soil moisture).
    
    In production: NOAA PRISM, ERA5 Reanalysis, SMAP soil moisture.
    
    Args:
        latitude, longitude: Location
        years_back: Historical depth
        
    Returns:
        DataFrame with monthly climate variables
    """
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365.25 * years_back)
    
    # Monthly data
    dates = pd.date_range(start_date, end_date, freq='MS')
    n_dates = len(dates)
    
    # Temperature: based on latitude (tropics warmer)
    base_temp = 25 - abs(latitude) * 0.5  # Decreases toward poles
    seasonal_temp = 5 * np.sin(2 * np.pi * np.arange(n_dates) / 12)
    temp_noise = np.random.normal(0, 1.5, n_dates)
    temperature = base_temp + seasonal_temp + temp_noise
    
    # Precipitation: inverse seasonal to NDVI in some regions
    base_precip = 100 if abs(latitude) < 30 else 50
    seasonal_precip = 40 * np.sin(2 * np.pi * np.arange(n_dates) / 12 + np.pi/4)
    precip_noise = np.random.normal(0, 20, n_dates)
    precipitation = np.clip(base_precip + seasonal_precip + precip_noise, 0, None)
    
    # Soil moisture: correlated with precipitation, lags by 1 month
    soil_moisture_base = precipitation.copy()
    soil_moisture = np.concatenate([[soil_moisture_base[0]], soil_moisture_base[:-1]])
    soil_moisture = soil_moisture / 100 + np.random.normal(0, 0.05, n_dates)
    soil_moisture = np.clip(soil_moisture, 0, 1)
    
    return pd.DataFrame({
        'date': dates,
        'temperature_c': temperature,
        'precipitation_mm': precipitation,
        'soil_moisture': soil_moisture,
        'latitude': latitude,
        'longitude': longitude
    })


# ============================================================================
# 4. GWR: GEOGRAPHICALLY WEIGHTED REGRESSION
# ============================================================================

def fetch_historical_returns(tickers: List[str], 
                            start_date: datetime = None,
                            end_date: datetime = None) -> pd.DataFrame:
    """
    Fetch monthly returns for portfolio tickers.
    
    Args:
        tickers: List of stock symbols
        start_date, end_date: Date range
        
    Returns:
        DataFrame with monthly returns indexed by date
    """
    
    if end_date is None:
        end_date = datetime.now()
    if start_date is None:
        start_date = end_date - timedelta(days=365*5)
    
    try:
        # Download data
        data = yf.download(tickers, start=start_date, end=end_date, 
                          progress=False)['Adj Close']
        
        # Handle single ticker
        if len(tickers) == 1:
            data = data.to_frame(name=tickers[0])
        
        # Monthly returns
        monthly_data = data.resample('MS').last()
        returns = monthly_data.pct_change().dropna()
        
        return returns
        
    except Exception as e:
        print(f"Warning: Failed to fetch returns for {tickers}: {e}")
        return pd.DataFrame()


def fit_gwr_model(climate_data: pd.DataFrame,
                 returns_data: pd.DataFrame,
                 locations: Dict[str, Tuple[float, float]],
                 bandwidth: float = 500) -> Dict:
    """
    Fit Geographically Weighted Regression model.
    
    This reveals how climate impacts returns *differently* across regions.
    
    Model (at each location):
        asset_return ~ β₀ + β₁*temperature + β₂*precipitation + β₃*soil_moisture
    
    Where βᵢ vary by location (that's the "geographically weighted" part).
    
    Args:
        climate_data: Combined climate DataFrame with date, temp, precip, etc.
        returns_data: Stock returns DataFrame indexed by date
        locations: Dict mapping region → (lat, lon)
        bandwidth: Bandwidth for spatial kernel (km, roughly)
        
    Returns:
        Dict with GWR coefficients by location and diagnostics
    """
    
    gwr_results = {}
    location_coords = []
    location_names = []
    
    # Prepare location coordinates
    for region, (lat, lon) in locations.items():
        location_coords.append([lat, lon])
        location_names.append(region)
    
    location_coords = np.array(location_coords)
    
    # Prepare climate features
    climate_clean = climate_data.dropna()
    X = climate_clean[['temperature_c', 'precipitation_mm', 'soil_moisture']].values
    X_scaled = StandardScaler().fit_transform(X)
    
    # Prepare returns (need to match on date)
    returns_clean = returns_data.dropna()
    
    # Align on dates (monthly)
    common_dates = climate_clean['date'].values[climate_clean['date'].isin(returns_clean.index)]
    
    if len(common_dates) < 10:
        return {'error': 'Insufficient overlapping data for GWR'}
    
    climate_idx = climate_clean[climate_clean['date'].isin(common_dates)].index
    returns_idx = returns_clean.index.isin(pd.to_datetime(common_dates))
    
    y = returns_clean[returns_idx].mean(axis=1).values
    X_aligned = X_scaled[climate_clean.index.isin(climate_idx)]
    
    # Fit GWR for each location
    for i, (region_name, region_coord) in enumerate(zip(location_names, location_coords)):
        
        # Calculate distance weights from this region to all climate data points
        climate_coords = climate_clean[['latitude', 'longitude']].values
        distances = cdist([region_coord], climate_coords, metric='euclidean')[0]
        
        # Gaussian kernel weights (bandwidth in degrees ≈ 111 km)
        weights = np.exp(-(distances ** 2) / (2 * (bandwidth/111) ** 2))
        weights = weights / weights.sum()  # Normalize
        
        # Weighted regression
        if len(X_aligned) > 3 and weights.sum() > 0:
            try:
                model = LinearRegression()
                model.fit(X_aligned, y, sample_weight=weights)
                
                gwr_results[region_name] = {
                    'intercept': model.intercept_,
                    'coefficients': {
                        'temperature': model.coef_[0],
                        'precipitation': model.coef_[1],
                        'soil_moisture': model.coef_[2]
                    },
                    'r2': model.score(X_aligned, y, sample_weight=weights),
                    'latitude': region_coord[0],
                    'longitude': region_coord[1],
                    'dominant_climate_driver': (
                        'precipitation' if abs(model.coef_[1]) > max(abs(model.coef_[0]), abs(model.coef_[2]))
                        else 'temperature' if abs(model.coef_[0]) > abs(model.coef_[2])
                        else 'soil_moisture'
                    )
                }
            except:
                pass
    
    return gwr_results


# ============================================================================
# 5. RISK SCORING & INTELLIGENCE
# ============================================================================

def calculate_climate_risk_score(portfolio: pd.DataFrame,
                               ndvi_data: Dict[str, pd.DataFrame],
                               climate_data: Dict[str, pd.DataFrame],
                               gwr_results: Dict) -> pd.DataFrame:
    """
    Calculate climate risk score for each holding.
    
    Score combines:
    1. Regional NDVI anomaly (vegetation stress)
    2. Climate extremes (temperature, precipitation deviations)
    3. GWR sensitivity (how exposed this asset is to climate)
    
    Returns score 0-100 where 100 = highest climate risk.
    """
    
    portfolio_risk = portfolio.copy()
    portfolio_risk['climate_risk_score'] = 0.0
    portfolio_risk['risk_drivers'] = ''
    portfolio_risk['recommendation'] = ''
    
    for idx, holding in portfolio_risk.iterrows():
        region = holding['region_name']
        ticker = holding['ticker']
        
        if region not in ndvi_data or region not in climate_data:
            portfolio_risk.at[idx, 'climate_risk_score'] = 25  # Default moderate
            continue
        
        # Get latest NDVI anomaly
        ndvi_latest = ndvi_data[region].iloc[-1]
        stress_score = ndvi_latest['stress_score']
        
        # Get latest climate extremes
        climate_latest = climate_data[region].iloc[-1]
        temp_anomaly = abs(climate_latest['temperature_c'] - 15) / 5  # Normalize
        precip_anomaly = abs(climate_latest['precipitation_mm'] - 100) / 50
        
        # Get GWR sensitivity for this region
        gwr_sensitive = 0
        drivers = []
        if region in gwr_results:
            coef = gwr_results[region]['coefficients']
            if abs(coef['precipitation']) > 0.01:
                gwr_sensitive += abs(coef['precipitation']) * 20
                drivers.append('precipitation')
            if abs(coef['temperature']) > 0.01:
                gwr_sensitive += abs(coef['temperature']) * 20
                drivers.append('temperature')
        
        # Combine scores (weighted)
        combined_score = (
            stress_score * 0.4 +  # NDVI stress weight
            (temp_anomaly * 25) * 0.2 +  # Temperature extremes
            (precip_anomaly * 25) * 0.2 +  # Precipitation extremes
            gwr_sensitive * 0.2  # GWR sensitivity
        )
        
        risk_score = np.clip(combined_score, 0, 100)
        
        portfolio_risk.at[idx, 'climate_risk_score'] = risk_score
        portfolio_risk.at[idx, 'risk_drivers'] = ', '.join(drivers) if drivers else 'None'
        
        # Generate recommendation
        if risk_score > 70:
            portfolio_risk.at[idx, 'recommendation'] = (
                f"HIGH RISK: Reduce {ticker} exposure in {region}, "
                f"increase crop insurance or weather derivatives"
            )
        elif risk_score > 40:
            portfolio_risk.at[idx, 'recommendation'] = (
                f"MODERATE RISK: Monitor {ticker} closely, "
                f"consider hedging via long vol or put spreads"
            )
        else:
            portfolio_risk.at[idx, 'recommendation'] = f"Low risk: Hold {ticker}"
    
    return portfolio_risk


# ============================================================================
# 6. SCENARIO ENGINE: WHAT-IF ANALYSIS
# ============================================================================

def generate_stress_scenario(portfolio: pd.DataFrame,
                           gwr_results: Dict,
                           scenario_params: Dict) -> Dict:
    """
    Simulate portfolio impact under climate stress scenarios.
    
    Scenario params examples:
    - {'type': 'ndvi_drop', 'region': 'Iowa', 'magnitude': -0.2}
    - {'type': 'drought', 'region': 'Brazil', 'severity': 'severe'}
    - {'type': 'replicate_historical', 'year': 2012}
    
    Returns impact analysis on portfolio returns and recommendations.
    """
    
    scenario_type = scenario_params.get('type', 'custom')
    region = scenario_params.get('region')
    
    if not region or region not in gwr_results:
        return {'error': f"No GWR model for region {region}"}
    
    gwr = gwr_results[region]
    
    # Define climate shock (NDVI → climate proxy)
    if scenario_type == 'ndvi_drop':
        magnitude = scenario_params.get('magnitude', -0.15)
        temp_shock = magnitude * 100  # NDVI drop implies temperature stress
        precip_shock = -magnitude * 200  # NDVI drop implies moisture stress
        soil_shock = -magnitude * 0.3
    
    elif scenario_type == 'drought':
        severity_map = {'mild': -5, 'moderate': -15, 'severe': -30}
        severity = scenario_params.get('severity', 'moderate')
        temp_shock = severity_map.get(severity, -15)
        precip_shock = temp_shock * 3
        soil_shock = -abs(temp_shock) / 100
    
    elif scenario_type == 'flood':
        precip_shock = 200
        temp_shock = 5
        soil_shock = 0.4
    
    else:  # Custom
        temp_shock = scenario_params.get('temp_shock', 0)
        precip_shock = scenario_params.get('precip_shock', 0)
        soil_shock = scenario_params.get('soil_shock', 0)
    
    # Apply GWR to estimate return impact
    climate_shock = np.array([temp_shock, precip_shock, soil_shock])
    coef = np.array([
        gwr['coefficients']['temperature'],
        gwr['coefficients']['precipitation'],
        gwr['coefficients']['soil_moisture']
    ])
    
    return_shock = np.dot(coef, climate_shock)
    
    # Estimate portfolio impact
    regional_holdings = portfolio[portfolio['region_name'] == region]
    regional_weight = regional_holdings['quantity'].sum() / portfolio['quantity'].sum()
    
    portfolio_return_impact = return_shock * regional_weight
    
    # Hedging recommendation
    if return_shock < -0.02:  # >2% return hit
        hedge_cost = abs(return_shock) * 0.1  # Estimate hedge cost
        recommendation = (
            f"SCENARIO: {scenario_type.upper()} in {region}\n"
            f"Estimated return impact: {return_shock*100:.2f}%\n"
            f"Portfolio impact: {portfolio_return_impact*100:.2f}%\n"
            f"HEDGE: Buy put options (cost ~{hedge_cost*100:.1f}% of value) on "
            f"{', '.join(regional_holdings['ticker'].values)}\n"
            f"ALTERNATIVE: Reduce position size by {int(abs(return_shock)*100)}%"
        )
    else:
        recommendation = f"Scenario impact is limited ({return_shock*100:.2f}% return impact)"
    
    return {
        'scenario': scenario_type,
        'region': region,
        'climate_shock': {
            'temperature': temp_shock,
            'precipitation': precip_shock,
            'soil_moisture': soil_shock
        },
        'estimated_return_impact': return_shock,
        'portfolio_return_impact': portfolio_return_impact,
        'affected_holdings': regional_holdings[['ticker', 'quantity']].to_dict('records'),
        'recommendation': recommendation
    }


# ============================================================================
# 7. MAIN ORCHESTRATION
# ============================================================================

def analyze_portfolio_climate_risk(portfolio_data: str,
                                 manual_locations: Dict[str, Tuple[float, float]] = None,
                                 scenario: Dict = None) -> Dict:
    """
    Main entry point: End-to-end portfolio climate risk analysis.
    
    Steps:
    1. Parse & geocode portfolio
    2. Fetch satellite NDVI + climate data for each region
    3. Fit GWR models linking climate → returns
    4. Score each holding's climate risk
    5. Optionally: Run scenario analysis
    
    Returns comprehensive risk dashboard.
    """
    
    try:
        # Step 1: Parse portfolio
        portfolio = parse_portfolio_csv(portfolio_data)
        portfolio = geocode_portfolio(portfolio, manual_locations)
        
        # Step 2: Fetch data by region
        regions = portfolio['region_name'].unique()
        ndvi_data = {}
        climate_data = {}
        
        for region in regions:
            if region == 'Unknown':
                continue
            
            # Get representative location for region
            region_holdings = portfolio[portfolio['region_name'] == region]
            lat = region_holdings['latitude'].iloc[0]
            lon = region_holdings['longitude'].iloc[0]
            
            ndvi_data[region] = fetch_ndvi_timeseries(lat, lon)
            ndvi_data[region] = calculate_ndvi_anomalies(ndvi_data[region])
            
            climate_data[region] = fetch_climate_data(lat, lon)
        
        # Step 3: Fit GWR models
        locations_dict = {}
        for region in regions:
            if region != 'Unknown':
                region_holdings = portfolio[portfolio['region_name'] == region]
                locations_dict[region] = (
                    region_holdings['latitude'].iloc[0],
                    region_holdings['longitude'].iloc[0]
                )
        
        # Combine climate data for GWR fitting
        combined_climate = pd.concat(
            [climate_data[r].assign(region=r) for r in climate_data.keys()],
            ignore_index=True
        )
        
        # Fetch returns
        all_tickers = portfolio['ticker'].unique().tolist()
        returns = fetch_historical_returns(all_tickers)
        
        gwr_results = fit_gwr_model(combined_climate, returns, locations_dict)
        
        # Step 4: Calculate risk scores
        risk_portfolio = calculate_climate_risk_score(
            portfolio, ndvi_data, climate_data, gwr_results
        )
        
        # Step 5: Optional scenario
        scenario_result = None
        if scenario:
            scenario_result = generate_stress_scenario(
                risk_portfolio, gwr_results, scenario
            )
        
        return {
            'status': 'success',
            'portfolio': risk_portfolio.to_dict('records'),
            'gwr_models': gwr_results,
            'ndvi_summary': {
                region: {
                    'latest_ndvi': ndvi_data[region]['ndvi'].iloc[-1],
                    'latest_anomaly': ndvi_data[region]['ndvi_anomaly'].iloc[-1],
                    'stress_score': ndvi_data[region]['stress_score'].iloc[-1]
                }
                for region in ndvi_data.keys()
            },
            'scenario': scenario_result,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        return {
            'status': 'error',
            'message': str(e),
            'timestamp': datetime.now().isoformat()
        }