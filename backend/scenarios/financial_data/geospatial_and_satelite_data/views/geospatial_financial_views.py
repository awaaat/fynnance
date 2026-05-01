"""
=========================
geospatial_financial_views.py
=========================
Django REST API Views for Geospatial Financial Risk Module
Lesson 2 & 3: Satellite Imagery, Climate Data, & Geographically Weighted Regression
"""

import json
import uuid
from io import StringIO
from datetime import datetime

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.core.cache import cache
from django.http import JsonResponse

from .geospatial_financial_calcs import (
    parse_portfolio_csv,
    geocode_portfolio,
    fetch_ndvi_timeseries,
    calculate_ndvi_anomalies,
    fetch_climate_data,
    fit_gwr_model,
    calculate_climate_risk_score,
    generate_stress_scenario,
    analyze_portfolio_climate_risk,
)

from .geospatial_financial_tasks import (
    process_portfolio_upload_task,
    fetch_satellite_ndvi_task,
    fetch_climate_data_task,
    fit_gwr_models_task,
    generate_scenarios_task,
)


# ============================================================================
# LESSON 2: SATELLITE IMAGERY & PORTFOLIO PROCESSING
# ============================================================================

class UploadPortfolioView(APIView):
    """
    POST /calc/upload-portfolio/
    
    Accept CSV file upload with portfolio holdings.
    
    Expected CSV columns:
    - ticker: Stock symbol (AAPL, DE, ADM)
    - quantity: Number of shares
    - location: Address or region (optional)
    - region_name: Geographic region (Iowa, Brazil, Kenya, etc.)
    - latitude: Manual lat (optional)
    - longitude: Manual lon (optional)
    - asset_class: Stock/ETF/REIT/Commodity (optional)
    
    Response:
    - job_id: Unique identifier for tracking async progress
    - status: 'submitted' | 'processing'
    - message: Human-readable status
    
    Example:
    POST /calc/upload-portfolio/
    Content-Type: multipart/form-data
    
    ticker,quantity,region_name
    DE,100,Iowa
    ADM,200,Iowa
    BRL,50,Brazil
    """
    
    def post(self, request):
        try:
            # Validate file upload
            if 'portfolio_file' not in request.FILES:
                return Response(
                    {'error': 'No portfolio_file provided'},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            file = request.FILES['portfolio_file']
            if not file.name.endswith('.csv'):
                return Response(
                    {'error': 'File must be CSV format'},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            # Read CSV
            csv_data = file.read().decode('utf-8')
            
            # Parse & validate
            portfolio = parse_portfolio_csv(csv_data)
            if portfolio.empty:
                return Response(
                    {'error': 'CSV is empty or invalid'},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            # Generate job ID
            job_id = str(uuid.uuid4())
            
            # Optional: manual location overrides
            manual_locations = {}
            if 'manual_locations' in request.data:
                try:
                    manual_locations = json.loads(request.data['manual_locations'])
                except:
                    pass
            
            # Optional: stress scenario to run simultaneously
            scenario = None
            if 'scenario' in request.data:
                try:
                    scenario = json.loads(request.data['scenario'])
                except:
                    pass
            
            # Dispatch async task
            task = process_portfolio_upload_task.delay(
                job_id=job_id,
                csv_data=csv_data,
                manual_locations=manual_locations,
                scenario=scenario
            )
            
            # Return job reference
            return Response(
                {
                    'status': 'submitted',
                    'job_id': job_id,
                    'message': f'Portfolio analysis job submitted. Poll /calc/job-status/{job_id}/ for results.',
                    'holdings_count': len(portfolio),
                    'regions': portfolio['region_name'].unique().tolist()
                },
                status=status.HTTP_202_ACCEPTED
            )
        
        except Exception as e:
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class ManualPortfolioView(APIView):
    """
    POST /calc/manual-portfolio/
    
    Manual portfolio entry without file upload.
    
    Request body (JSON):
    {
        "holdings": [
            {"ticker": "DE", "quantity": 100, "region_name": "Iowa"},
            {"ticker": "ADM", "quantity": 200, "region_name": "Iowa"},
            {"ticker": "BRL", "quantity": 50, "region_name": "Brazil"}
        ],
        "manual_locations": {
            "Iowa": [42.0115, -93.2105],
            "Brazil": [-14.2350, -51.9253]
        },
        "scenario": {
            "type": "drought",
            "region": "Iowa",
            "severity": "severe"
        }
    }
    
    Response:
    - job_id: Tracking identifier
    - status: 'submitted'
    """
    
    def post(self, request):
        try:
            # Parse request
            data = request.data
            
            if 'holdings' not in data:
                return Response(
                    {'error': 'holdings array is required'},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            # Convert holdings to CSV format (for compatibility)
            holdings = data['holdings']
            csv_lines = ['ticker,quantity,region_name']
            
            for holding in holdings:
                csv_lines.append(
                    f"{holding.get('ticker', '')},{holding.get('quantity', 1)},{holding.get('region_name', 'Unknown')}"
                )
            
            csv_data = '\n'.join(csv_lines)
            
            # Parse & validate
            portfolio = parse_portfolio_csv(csv_data)
            if portfolio.empty:
                return Response(
                    {'error': 'Invalid holdings data'},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            # Generate job ID
            job_id = str(uuid.uuid4())
            
            # Manual locations (convert from [[lat,lon]] to {region: (lat,lon)})
            manual_locations = {}
            if 'manual_locations' in data:
                for region, coords in data['manual_locations'].items():
                    manual_locations[region] = tuple(coords)
            
            # Scenario
            scenario = data.get('scenario')
            
            # Dispatch async task
            task = process_portfolio_upload_task.delay(
                job_id=job_id,
                csv_data=csv_data,
                manual_locations=manual_locations,
                scenario=scenario
            )
            
            return Response(
                {
                    'status': 'submitted',
                    'job_id': job_id,
                    'message': f'Portfolio analysis submitted. Poll /calc/job-status/{job_id}/ for results.',
                    'holdings_count': len(holdings),
                    'regions': [h.get('region_name', 'Unknown') for h in holdings]
                },
                status=status.HTTP_202_ACCEPTED
            )
        
        except Exception as e:
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class JobStatusView(APIView):
    """
    GET /calc/job-status/<job_id>/
    
    Poll for async job completion.
    
    Response when processing:
    {
        "status": "processing",
        "progress": {
            "step": "Fitting GWR models",
            "pct": 75
        }
    }
    
    Response when complete:
    {
        "status": "completed",
        "completed_at": "2025-04-29T14:23:45.123456",
        "portfolio": [...],
        "gwr_models": {...},
        "ndvi_summary": {...}
    }
    
    Response on error:
    {
        "status": "failed",
        "error": "Error message"
    }
    """
    
    def get(self, request, job_id):
        try:
            # Check cache for job status
            status_key = f'job:{job_id}:status'
            job_status = cache.get(status_key)
            
            if job_status is None:
                return Response(
                    {'error': f'Job {job_id} not found'},
                    status=status.HTTP_404_NOT_FOUND
                )
            
            # Status: processing
            if job_status == 'processing':
                progress = cache.get(f'job:{job_id}:progress', {})
                return Response({
                    'status': 'processing',
                    'progress': progress,
                    'job_id': job_id
                })
            
            # Status: completed
            elif job_status == 'completed':
                result = cache.get(f'job:{job_id}:result', {})
                completed_at = cache.get(f'job:{job_id}:completed_at')
                return Response({
                    'status': 'completed',
                    'job_id': job_id,
                    'completed_at': completed_at,
                    'result': result
                })
            
            # Status: failed
            elif job_status == 'failed':
                error = cache.get(f'job:{job_id}:error', 'Unknown error')
                return Response({
                    'status': 'failed',
                    'job_id': job_id,
                    'error': error
                }, status=status.HTTP_400_BAD_REQUEST)
            
            else:
                return Response({
                    'status': job_status,
                    'job_id': job_id
                })
        
        except Exception as e:
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


# ============================================================================
# LESSON 3: CLIMATE DATA & GEOGRAPHICALLY WEIGHTED REGRESSION
# ============================================================================

class PortfolioRiskDashboardView(APIView):
    """
    GET /calc/portfolio-risk-dashboard/<job_id>/
    
    Retrieve full climate risk dashboard for completed portfolio analysis.
    
    Response:
    {
        "status": "success",
        "portfolio": [
            {
                "ticker": "DE",
                "quantity": 100,
                "region_name": "Iowa",
                "latitude": 42.0115,
                "longitude": -93.2105,
                "climate_risk_score": 65,
                "risk_drivers": "precipitation, temperature",
                "recommendation": "HIGH RISK: Reduce DE exposure in Iowa..."
            },
            ...
        ],
        "gwr_models": {
            "Iowa": {
                "intercept": 0.02,
                "coefficients": {
                    "temperature": -0.001,
                    "precipitation": 0.0005,
                    "soil_moisture": 0.15
                },
                "r2": 0.45,
                "dominant_climate_driver": "precipitation"
            },
            ...
        },
        "ndvi_summary": {
            "Iowa": {
                "latest_ndvi": 0.55,
                "latest_anomaly": -0.08,
                "stress_score": 72
            },
            ...
        },
        "portfolio_summary": {
            "total_holdings": 5,
            "average_risk_score": 58,
            "high_risk_holdings": 2,
            "moderate_risk_holdings": 2,
            "low_risk_holdings": 1
        }
    }
    """
    
    def get(self, request, job_id):
        try:
            # Retrieve completed job result
            result = cache.get(f'job:{job_id}:result')
            
            if result is None:
                return Response(
                    {'error': f'Job {job_id} not found or not completed'},
                    status=status.HTTP_404_NOT_FOUND
                )
            
            if result.get('status') == 'error':
                return Response(result, status=status.HTTP_400_BAD_REQUEST)
            
            # Enhance with dashboard summary
            portfolio = result.get('portfolio', [])
            
            high_risk = sum(1 for h in portfolio if h.get('climate_risk_score', 0) > 70)
            moderate_risk = sum(1 for h in portfolio if 40 <= h.get('climate_risk_score', 0) <= 70)
            low_risk = sum(1 for h in portfolio if h.get('climate_risk_score', 0) < 40)
            
            avg_risk = sum(h.get('climate_risk_score', 0) for h in portfolio) / len(portfolio) if portfolio else 0
            
            return Response({
                'status': 'success',
                'job_id': job_id,
                'portfolio': portfolio,
                'gwr_models': result.get('gwr_models', {}),
                'ndvi_summary': result.get('ndvi_summary', {}),
                'portfolio_summary': {
                    'total_holdings': len(portfolio),
                    'average_risk_score': round(avg_risk, 2),
                    'high_risk_holdings': high_risk,
                    'moderate_risk_holdings': moderate_risk,
                    'low_risk_holdings': low_risk
                }
            })
        
        except Exception as e:
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class GWRCorrelationMapView(APIView):
    """
    POST /calc/gwr-correlation-map/
    
    Generate heatmap of regional climate sensitivities via GWR coefficients.
    
    Request body:
    {
        "job_id": "...",
        "coefficient": "precipitation" | "temperature" | "soil_moisture"
    }
    
    Response:
    {
        "status": "success",
        "coefficient": "precipitation",
        "regions": [
            {
                "name": "Iowa",
                "latitude": 42.0115,
                "longitude": -93.2105,
                "coefficient_value": 0.0005,
                "r2": 0.45,
                "interpretation": "Strong positive relationship: more rain → higher returns"
            },
            ...
        ],
        "global_stats": {
            "mean": 0.0003,
            "std": 0.0002,
            "min": -0.0001,
            "max": 0.0008
        }
    }
    """
    
    def post(self, request):
        try:
            data = request.data
            job_id = data.get('job_id')
            coefficient = data.get('coefficient', 'precipitation')
            
            if not job_id:
                return Response(
                    {'error': 'job_id required'},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            # Retrieve result
            result = cache.get(f'job:{job_id}:result')
            if not result:
                return Response(
                    {'error': f'Job {job_id} not found'},
                    status=status.HTTP_404_NOT_FOUND
                )
            
            gwr_models = result.get('gwr_models', {})
            
            if not gwr_models:
                return Response(
                    {'error': 'No GWR models available'},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            # Extract regional sensitivity data
            regions_data = []
            coef_values = []
            
            for region, model in gwr_models.items():
                if isinstance(model, dict) and 'coefficients' in model:
                    coef_value = model['coefficients'].get(coefficient, 0)
                    coef_values.append(coef_value)
                    
                    # Interpret coefficient
                    if coef_value > 0.01:
                        interpretation = f"Strong positive: ↑ {coefficient} → ↑ returns"
                    elif coef_value > 0:
                        interpretation = f"Weak positive: ↑ {coefficient} slightly → ↑ returns"
                    elif coef_value < -0.01:
                        interpretation = f"Strong negative: ↑ {coefficient} → ↓ returns"
                    else:
                        interpretation = f"Weak/no relationship with {coefficient}"
                    
                    regions_data.append({
                        'name': region,
                        'latitude': model.get('latitude', 0),
                        'longitude': model.get('longitude', 0),
                        'coefficient_value': round(coef_value, 6),
                        'r2': round(model.get('r2', 0), 3),
                        'interpretation': interpretation
                    })
            
            # Global statistics
            if coef_values:
                import numpy as np
                coef_array = np.array(coef_values)
                global_stats = {
                    'mean': round(float(coef_array.mean()), 6),
                    'std': round(float(coef_array.std()), 6),
                    'min': round(float(coef_array.min()), 6),
                    'max': round(float(coef_array.max()), 6)
                }
            else:
                global_stats = {}
            
            return Response({
                'status': 'success',
                'job_id': job_id,
                'coefficient': coefficient,
                'regions': regions_data,
                'global_stats': global_stats
            })
        
        except Exception as e:
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class StressScenarioView(APIView):
    """
    POST /calc/stress-scenario/
    
    Run what-if climate stress scenario on completed portfolio.
    
    Request body:
    {
        "job_id": "...",
        "scenario": {
            "type": "drought" | "flood" | "ndvi_drop" | "custom",
            "region": "Iowa",
            "severity": "mild" | "moderate" | "severe",  # For drought/flood
            "magnitude": -0.15,  # For ndvi_drop
            "temp_shock": 5,  # For custom
            "precip_shock": -100,
            "soil_shock": -0.2
        }
    }
    
    Response:
    {
        "status": "success",
        "scenario": {
            "scenario": "drought",
            "region": "Iowa",
            "climate_shock": {
                "temperature": -15,
                "precipitation": -45,
                "soil_moisture": -0.15
            },
            "estimated_return_impact": -0.032,
            "portfolio_return_impact": -0.0089,
            "affected_holdings": [
                {"ticker": "DE", "quantity": 100},
                {"ticker": "ADM", "quantity": 200}
            ],
            "recommendation": "SCENARIO: DROUGHT in Iowa\nEstimated return impact: -3.2%\n..."
        }
    }
    """
    
    def post(self, request):
        try:
            data = request.data
            job_id = data.get('job_id')
            scenario_params = data.get('scenario', {})
            
            if not job_id or not scenario_params:
                return Response(
                    {'error': 'job_id and scenario parameters required'},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            # Retrieve result
            result = cache.get(f'job:{job_id}:result')
            if not result:
                return Response(
                    {'error': f'Job {job_id} not found'},
                    status=status.HTTP_404_NOT_FOUND
                )
            
            portfolio = result.get('portfolio', [])
            gwr_models = result.get('gwr_models', {})
            
            if not gwr_models:
                return Response(
                    {'error': 'No GWR models available for scenario'},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            # Convert portfolio list to DataFrame (if needed by generate_stress_scenario)
            import pandas as pd
            portfolio_df = pd.DataFrame(portfolio)
            
            # Run scenario
            scenario_result = generate_stress_scenario(
                portfolio_df,
                gwr_models,
                scenario_params
            )
            
            if 'error' in scenario_result:
                return Response(
                    scenario_result,
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            return Response({
                'status': 'success',
                'job_id': job_id,
                'scenario': scenario_result
            })
        
        except Exception as e:
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )