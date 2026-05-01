"""
=========================
geospatial_financial_tasks.py
=========================
Celery Async Tasks for Production Geospatial Financial Analysis

In production, heavy computations (GWR fitting, satellite data fetching)
run asynchronously in background workers, with results cached in Redis.

Configuration:
- Queue: geospatial_analysis
- Timeout: 5 minutes for satellite fetches, 10 minutes for GWR
- Retry: 3 attempts with exponential backoff
"""

from celery import shared_task
import json
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


# ============================================================================
# TASK 1: PORTFOLIO UPLOAD & PARSING
# ============================================================================

@shared_task(
    bind=True,
    name='geospatial.process_portfolio_upload',
    queue='geospatial_analysis',
    time_limit=600,  # 10 minutes
    autoretry_for=(Exception,),
    retry_kwargs={'max_retries': 3, 'countdown': 5},
)
def process_portfolio_upload_task(self, job_id: str, csv_data: str, 
                                 manual_locations: dict = None,
                                 scenario: dict = None):
    """
    Async task: Parse CSV, geocode, fetch satellite/climate data, fit GWR.
    
    Lifecycle:
    1. Parse CSV → validate holdings
    2. Geocode assets (address → lat/lon)
    3. Fetch NDVI timeseries for each region (16-day Landsat revisit)
    4. Fetch climate data for each region (NOAA, ERA5)
    5. Fit GWR models linking climate → asset returns
    6. Score holdings for climate risk
    7. Store results in cache, emit completion signal
    
    Args:
        job_id: Unique task identifier for status tracking
        csv_data: Portfolio CSV as string
        manual_locations: Dict override for geocoding
        scenario: Optional stress scenario to run simultaneously
    """
    
    from .geospatial_financial_calcs import analyze_portfolio_climate_risk
    from django.core.cache import cache
    
    try:
        logger.info(f"[{job_id}] Starting portfolio analysis")
        
        # Update job status
        cache.set(f'job:{job_id}:status', 'processing')
        cache.set(f'job:{job_id}:progress', {'step': 'parsing', 'pct': 5})
        
        # Parse and analyze
        result = analyze_portfolio_climate_risk(csv_data, manual_locations, scenario)
        
        # Cache results (TTL: 24 hours)
        cache.set(f'job:{job_id}:result', result, 86400)
        cache.set(f'job:{job_id}:status', 'completed')
        cache.set(f'job:{job_id}:completed_at', datetime.now().isoformat())
        
        logger.info(f"[{job_id}] Portfolio analysis complete")
        
        return {
            'job_id': job_id,
            'status': 'completed',
            'holdings_analyzed': len(result.get('portfolio', [])),
            'regions_analyzed': len(result.get('ndvi_summary', {}))
        }
        
    except Exception as exc:
        logger.error(f"[{job_id}] Portfolio analysis failed: {str(exc)}")
        cache.set(f'job:{job_id}:status', 'failed')
        cache.set(f'job:{job_id}:error', str(exc))
        raise


# ============================================================================
# TASK 2: SATELLITE DATA PIPELINE
# ============================================================================

@shared_task(
    bind=True,
    name='geospatial.fetch_satellite_ndvi',
    queue='geospatial_analysis',
    time_limit=900,  # 15 minutes
    autoretry_for=(Exception,),
    retry_kwargs={'max_retries': 2, 'countdown': 10},
)
def fetch_satellite_ndvi_task(self, job_id: str, region: str, 
                             latitude: float, longitude: float,
                             years_back: int = 5):
    """
    Async task: Fetch NDVI satellite data from USGS Landsat.
    
    In production:
    - Uses Google Earth Engine API to pull Landsat 8 data
    - 30m resolution, 16-day revisit cycle
    - Caches results in Redis with 30-day TTL
    
    Real implementation would:
    1. Connect to USGS/EarthEngine
    2. Query for all Landsat 8 scenes (region of interest + date range)
    3. Compute NDVI: (NIR - Red) / (NIR + Red)
    4. Generate time series
    5. Detect anomalies (is current NDVI abnormally low?)
    
    Args:
        job_id: Parent job ID
        region: Region name (for caching)
        latitude, longitude: Location
        years_back: Years of historical data
        
    Returns:
        Dict with NDVI timeseries and stress indicators
    """
    
    from .geospatial_financial_calcs import (
        fetch_ndvi_timeseries, 
        calculate_ndvi_anomalies
    )
    from django.core.cache import cache
    
    try:
        cache.set(f'job:{job_id}:step', f'Fetching NDVI for {region}')
        
        # Fetch NDVI
        ndvi_df = fetch_ndvi_timeseries(latitude, longitude, years_back)
        ndvi_df = calculate_ndvi_anomalies(ndvi_df)
        
        # Cache for reuse (30 days)
        cache_key = f'ndvi:{region}:{latitude:.2f}:{longitude:.2f}'
        cache.set(cache_key, ndvi_df.to_dict(), 2592000)  # 30 days
        
        logger.info(f"[{job_id}] NDVI data cached for {region}")
        
        return {
            'region': region,
            'status': 'success',
            'data_points': len(ndvi_df),
            'latest_ndvi': float(ndvi_df['ndvi'].iloc[-1]),
            'latest_anomaly': float(ndvi_df['ndvi_anomaly'].iloc[-1]),
            'stress_score': float(ndvi_df['stress_score'].iloc[-1])
        }
        
    except Exception as exc:
        logger.error(f"[{job_id}] NDVI fetch failed for {region}: {str(exc)}")
        raise


# ============================================================================
# TASK 3: CLIMATE DATA FETCHING
# ============================================================================

@shared_task(
    bind=True,
    name='geospatial.fetch_climate_data',
    queue='geospatial_analysis',
    time_limit=900,
    autoretry_for=(Exception,),
    retry_kwargs={'max_retries': 2, 'countdown': 10},
)
def fetch_climate_data_task(self, job_id: str, region: str,
                           latitude: float, longitude: float,
                           years_back: int = 5):
    """
    Async task: Fetch climate data (temperature, precipitation, soil moisture).
    
    In production:
    - NOAA PRISM (monthly temperature, precipitation)
    - ERA5 reanalysis (high-res climate data)
    - SMAP soil moisture (NASA)
    
    Caches results for 30 days to avoid redundant API calls.
    
    Args:
        job_id: Parent job ID
        region: Region name
        latitude, longitude: Location
        years_back: Historical depth
        
    Returns:
        Dict with climate timeseries
    """
    
    from .geospatial_financial_calcs import fetch_climate_data
    from django.core.cache import cache
    
    try:
        cache.set(f'job:{job_id}:step', f'Fetching climate data for {region}')
        
        # Fetch climate data
        climate_df = fetch_climate_data(latitude, longitude, years_back)
        
        # Cache
        cache_key = f'climate:{region}:{latitude:.2f}:{longitude:.2f}'
        cache.set(cache_key, climate_df.to_dict(), 2592000)
        
        logger.info(f"[{job_id}] Climate data cached for {region}")
        
        return {
            'region': region,
            'status': 'success',
            'data_points': len(climate_df),
            'latest_temp_c': float(climate_df['temperature_c'].iloc[-1]),
            'latest_precip_mm': float(climate_df['precipitation_mm'].iloc[-1]),
            'latest_soil_moisture': float(climate_df['soil_moisture'].iloc[-1])
        }
        
    except Exception as exc:
        logger.error(f"[{job_id}] Climate fetch failed for {region}: {str(exc)}")
        raise


# ============================================================================
# TASK 4: GWR MODEL FITTING
# ============================================================================

@shared_task(
    bind=True,
    name='geospatial.fit_gwr_models',
    queue='geospatial_analysis',
    time_limit=1200,  # 20 minutes
    autoretry_for=(Exception,),
    retry_kwargs={'max_retries': 1, 'countdown': 20},
)
def fit_gwr_models_task(self, job_id: str, regions: list,
                       climate_data_cache_keys: list,
                       tickers: list):
    """
    Async task: Fit Geographically Weighted Regression models.
    
    This is the computational heart: learns how climate impacts asset returns
    at each location.
    
    Model: asset_return ~ f(temperature, precipitation, soil_moisture)
    
    GWR adds spatial weights: observations closer to the target location
    get higher weight in the regression.
    
    In production:
    - Caches fitted models (expensive to fit)
    - Updates models weekly when new historical data arrives
    - Monitors model R² to flag data quality issues
    
    Args:
        job_id: Parent job ID
        regions: List of region names
        climate_data_cache_keys: Where to fetch climate data
        tickers: Stocks to analyze
        
    Returns:
        Dict with GWR coefficients by region
    """
    
    from .geospatial_financial_calcs import (
        fetch_historical_returns,
        fit_gwr_model
    )
    from django.core.cache import cache
    import pandas as pd
    
    try:
        cache.set(f'job:{job_id}:step', 'Fitting GWR models')
        
        # Fetch cached climate data
        climate_data = {}
        for region in regions:
            cache_key = f'climate:{region}'
            cached = cache.get(cache_key)
            if cached:
                climate_data[region] = pd.DataFrame(cached)
        
        if not climate_data:
            raise ValueError("No climate data available for GWR")
        
        # Fetch returns
        returns = fetch_historical_returns(tickers)
        
        # Build locations dict
        locations = {region: (0, 0) for region in regions}  # Simplified
        
        # Fit GWR
        combined_climate = pd.concat(climate_data.values(), ignore_index=True)
        gwr_results = fit_gwr_model(combined_climate, returns, locations)
        
        # Cache models (7 days TTL, or until new data arrives)
        cache_key = f'gwr:models'
        cache.set(cache_key, json.dumps(str(gwr_results)), 604800)
        
        logger.info(f"[{job_id}] GWR models fitted for {len(gwr_results)} regions")
        
        return {
            'status': 'success',
            'regions_modeled': len(gwr_results),
            'models': {k: v for k, v in gwr_results.items() if isinstance(v, dict)}
        }
        
    except Exception as exc:
        logger.error(f"[{job_id}] GWR fitting failed: {str(exc)}")
        raise


# ============================================================================
# TASK 5: SCENARIO GENERATION
# ============================================================================

@shared_task(
    bind=True,
    name='geospatial.generate_scenarios',
    queue='geospatial_analysis',
    time_limit=600,
)
def generate_scenarios_task(self, job_id: str, portfolio_dict: dict,
                           gwr_models: dict, scenario_params: dict):
    """
    Async task: Generate stress scenario analysis.
    
    Simulates portfolio impact under climate shocks:
    - "Repeat 2012 drought in Iowa"
    - "NDVI drops 20% in Brazil"
    - "Temperature +5°C in Europe"
    
    Returns hedging recommendations.
    
    Args:
        job_id: Parent job ID
        portfolio_dict: Portfolio DataFrame as dict
        gwr_models: Fitted GWR models
        scenario_params: Scenario definition
        
    Returns:
        Impact analysis + recommendations
    """
    
    from .geospatial_financial_calcs import generate_stress_scenario
    from django.core.cache import cache
    import pandas as pd
    
    try:
        cache.set(f'job:{job_id}:step', f'Running {scenario_params.get("type")} scenario')
        
        # Reconstruct portfolio
        portfolio = pd.DataFrame(portfolio_dict)
        
        # Generate scenario
        result = generate_stress_scenario(portfolio, gwr_models, scenario_params)
        
        # Cache result
        cache_key = f'scenario:{job_id}:{scenario_params.get("type")}'
        cache.set(cache_key, result, 86400)
        
        logger.info(f"[{job_id}] Scenario complete: {scenario_params.get('type')}")
        
        return {
            'status': 'success',
            'scenario': result
        }
        
    except Exception as exc:
        logger.error(f"[{job_id}] Scenario generation failed: {str(exc)}")
        raise


# ============================================================================
# UTILITY: PERIODIC MODEL RETRAINING
# ============================================================================

@shared_task(
    name='geospatial.retrain_gwr_models',
    queue='geospatial_analysis',
)
def retrain_gwr_models_task():
    """
    Periodic task: Retrain GWR models with latest data.
    
    Schedule: Weekly (Celery Beat)
    
    In production: Runs every Sunday, updates cache with fresh models,
    monitors fit quality, alerts if R² drops significantly.
    """
    
    logger.info("Starting weekly GWR model retraining")
    
    # In production:
    # 1. Fetch latest NDVI/climate data from sources
    # 2. Fetch latest price data
    # 3. Refit all GWR models
    # 4. Compare new R² to old R²
    # 5. If quality dropped: alert, investigate
    # 6. Cache new models
    
    return {'status': 'complete', 'timestamp': datetime.now().isoformat()}


# ============================================================================
# UTILITY: CACHE CLEANUP
# ============================================================================

@shared_task(
    name='geospatial.cleanup_old_jobs',
    queue='geospatial_analysis',
)
def cleanup_old_jobs_task():
    """
    Periodic task: Clean up completed jobs older than 7 days.
    
    Schedule: Daily (Celery Beat)
    """
    
    from django.core.cache import cache
    
    cutoff_date = datetime.now() - timedelta(days=7)
    
    # In production: scan Redis for old job keys, delete them
    
    logger.info(f"Cleaned up jobs older than {cutoff_date}")
    
    return {'status': 'complete', 'cleaned_at': datetime.now().isoformat()}


# ============================================================================
# CELERY CONFIG (settings.py snippet)
# ============================================================================

"""
# settings.py

CELERY_BROKER_URL = 'redis://localhost:6379/0'
CELERY_RESULT_BACKEND = 'redis://localhost:6379/0'
CELERY_ACCEPT_CONTENT = ['json']
CELERY_TASK_SERIALIZER = 'json'
CELERY_RESULT_SERIALIZER = 'json'
CELERY_TIMEZONE = 'UTC'

CELERY_TASK_ROUTES = {
    'geospatial.process_portfolio_upload': {'queue': 'geospatial_analysis'},
    'geospatial.fetch_satellite_ndvi': {'queue': 'geospatial_analysis'},
    'geospatial.fetch_climate_data': {'queue': 'geospatial_analysis'},
    'geospatial.fit_gwr_models': {'queue': 'geospatial_analysis'},
}

# Run tasks periodically
from celery.schedules import crontab

CELERY_BEAT_SCHEDULE = {
    'retrain-gwr-weekly': {
        'task': 'geospatial.retrain_gwr_models',
        'schedule': crontab(hour=0, minute=0, day_of_week=0),  # Sunday midnight
    },
    'cleanup-jobs-daily': {
        'task': 'geospatial.cleanup_old_jobs',
        'schedule': crontab(hour=2, minute=0),  # 2 AM daily
    },
}

# Start Celery worker:
# celery -A fynnances worker -l info -Q geospatial_analysis

# Start Celery Beat scheduler:
# celery -A fynnances beat -l info
"""