"""
calc_views.py ─ Correlation Module REST Endpoints
===================================================
REST API for all correlation and portfolio analysis calculations.
All endpoints: POST with JSON → JSON response with insights.

No authentication required (AllowAny) for demo purposes.
Covers WQU Financial Markets M3, Lessons 1-4.
"""

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.permissions import AllowAny
import numpy as np
import json
from typing import Dict, Any, List

from .correlation_calcs import (
    Security,
    Portfolio,
    PortfolioReturnCalculator,
    PortfolioVarianceCalculator,
    PortfolioSharpeRatio,
    PearsonCorrelation,
    SpearmanCorrelation,
    KendallCorrelation,
    CorrelationComparison,
    ETFAnalysis,
    MarketStressAnalysis,
    CorrelationMatrix,
    RealWorldExample
)


class TwoSecurityPortfolioAnalysisView(APIView):
    """
    Analyze a simple 2-security portfolio with custom correlation.
    
    POST /correlation/two-security-portfolio/
    {
        "security_a": {
            "name": "Stock A",
            "expected_return": 0.05,
            "volatility": 0.03,
            "ticker": "AAPL"
        },
        "security_b": {
            "name": "Stock B",
            "expected_return": 0.11,
            "volatility": 0.08,
            "ticker": "NVDA"
        },
        "weight_a": 0.6,
        "weight_b": 0.4,
        "correlation": 0.7,
        "risk_free_rate": 0.01
    }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            data = request.data
            
            # Parse securities
            sec_a_data = data.get("security_a")
            sec_b_data = data.get("security_b")
            
            security_a = Security(
                name=sec_a_data["name"],
                expected_return=float(sec_a_data["expected_return"]),
                volatility=float(sec_a_data["volatility"]),
                ticker=sec_a_data.get("ticker", "")
            )
            
            security_b = Security(
                name=sec_b_data["name"],
                expected_return=float(sec_b_data["expected_return"]),
                volatility=float(sec_b_data["volatility"]),
                ticker=sec_b_data.get("ticker", "")
            )
            
            weight_a = float(data.get("weight_a", 0.5))
            weight_b = float(data.get("weight_b", 0.5))
            correlation = float(data.get("correlation", 0.5))
            risk_free_rate = float(data.get("risk_free_rate", 0.01))
            
            # Create portfolio
            portfolio = Portfolio(
                securities=[security_a, security_b],
                weights=[weight_a, weight_b],
                portfolio_name="Two-Security Portfolio"
            )
            
            # Validate
            is_valid, message = portfolio.validate()
            if not is_valid:
                return Response({
                    "error": message
                }, status=status.HTTP_400_BAD_REQUEST)
            
            # Build correlation matrix
            correlation_matrix = np.array([
                [1.0, correlation],
                [correlation, 1.0]
            ])
            
            # Calculate everything
            portfolio_return = PortfolioReturnCalculator.calculate_expected_return(portfolio)
            return_contribution = PortfolioReturnCalculator.analyze_return_contribution(portfolio)
            
            portfolio_vol = PortfolioVarianceCalculator.calculate_std_dev(
                portfolio, correlation_matrix
            )
            
            diversification_benefit = PortfolioVarianceCalculator.diversification_benefit_analysis(
                portfolio, correlation_matrix
            )
            
            sharpe_ratio = PortfolioSharpeRatio.calculate(
                portfolio, correlation_matrix, risk_free_rate
            )
            
            return Response({
                "status": "success",
                "portfolio": {
                    "name": portfolio.portfolio_name,
                    "security_a": {
                        "name": security_a.name,
                        "weight": f"{weight_a * 100:.1f}%",
                        "expected_return": f"{security_a.expected_return * 100:.2f}%",
                        "volatility": f"{security_a.volatility * 100:.2f}%"
                    },
                    "security_b": {
                        "name": security_b.name,
                        "weight": f"{weight_b * 100:.1f}%",
                        "expected_return": f"{security_b.expected_return * 100:.2f}%",
                        "volatility": f"{security_b.volatility * 100:.2f}%"
                    }
                },
                "correlation": {
                    "coefficient": f"{correlation:.3f}",
                    "interpretation": PearsonCorrelation.interpret(correlation)
                },
                "portfolio_metrics": {
                    "expected_return": f"{portfolio_return * 100:.2f}%",
                    "volatility_std_dev": f"{portfolio_vol * 100:.2f}%",
                    "sharpe_ratio": f"{sharpe_ratio:.3f}",
                    "return_per_unit_risk": f"{sharpe_ratio:.4f}"
                },
                "return_contribution": return_contribution,
                "diversification_analysis": diversification_benefit,
                "plain_english_summary": {
                    "portfolio_return": (
                        f"Your portfolio is expected to return {portfolio_return * 100:.1f}% annually. "
                        f"This is {('higher' if portfolio_return > (security_a.expected_return + security_b.expected_return) / 2 else 'lower')} "
                        f"than the simple average ({(security_a.expected_return + security_b.expected_return) / 2 * 100:.1f}%) "
                        f"because you have {f'{weight_a * 100:.0f}%' if weight_a > 0.5 else f'{weight_b * 100:.0f}%'} in the "
                        f"{'higher' if (security_a.expected_return if weight_a > 0.5 else security_b.expected_return) > (security_b.expected_return if weight_a > 0.5 else security_a.expected_return) else 'lower'}-returning asset."
                    ),
                    "volatility_risk": (
                        f"Your portfolio has {portfolio_vol * 100:.1f}% volatility (ups and downs). "
                        f"This is {('less than' if portfolio_vol < (weight_a * security_a.volatility + weight_b * security_b.volatility) else 'more than')} "
                        f"the weighted average of {(weight_a * security_a.volatility + weight_b * security_b.volatility) * 100:.1f}% "
                        f"thanks to the correlation of {correlation:.2f}. "
                        f"{'Lower correlation = lower portfolio risk' if correlation < 1 else 'Same direction movement = no risk reduction.'}"
                    ),
                    "diversification_benefit_plain": diversification_benefit["diversification_insight"],
                    "risk_adjusted_returns": (
                        f"For every 1% of risk you take, you earn {sharpe_ratio:.3f}% of excess return. "
                        f"{'A good Sharpe ratio is above 0.5' if sharpe_ratio > 0.5 else 'This Sharpe ratio suggests limited reward for risk taken'} "
                        f"(after accounting for {risk_free_rate * 100:.1f}% risk-free rate)."
                    )
                }
            }, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response({
                "error": str(e),
                "status": "error"
            }, status=status.HTTP_400_BAD_REQUEST)


class PortfolioReturnBreakdownView(APIView):
    """
    Detailed breakdown of how each security contributes to portfolio return.
    Shows investor exactly which holdings are driving their returns.
    
    POST /correlation/return-breakdown/
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            data = request.data
            
            # Build securities from array
            securities_data = data.get("securities", [])
            weights = data.get("weights", [])
            
            securities = [
                Security(
                    name=s.get("name"),
                    expected_return=float(s.get("expected_return")),
                    volatility=float(s.get("volatility")),
                    ticker=s.get("ticker", "")
                )
                for s in securities_data
            ]
            
            weights = [float(w) for w in weights]
            
            portfolio = Portfolio(
                securities=securities,
                weights=weights,
                portfolio_name=data.get("portfolio_name", "Custom Portfolio")
            )
            
            is_valid, message = portfolio.validate()
            if not is_valid:
                return Response({"error": message}, status=status.HTTP_400_BAD_REQUEST)
            
            breakdown = PortfolioReturnCalculator.analyze_return_contribution(portfolio)
            
            # Sort by contribution to return
            sorted_contributions = sorted(
                breakdown["security_contributions"].items(),
                key=lambda x: x[1]["contribution_to_return"],
                reverse=True
            )
            
            return Response({
                "status": "success",
                "portfolio_name": portfolio.portfolio_name,
                "total_portfolio_return": f"{breakdown['portfolio_return']:.2f}%",
                "security_contributions": dict(sorted_contributions),
                "insights": {
                    "highest_contributor": sorted_contributions[0][0] if sorted_contributions else "N/A",
                    "highest_contribution_percent": f"{sorted_contributions[0][1]['percent_of_total_return']:.1f}%" if sorted_contributions else "N/A",
                    "portfolio_concentration": (
                        f"Your top position ({sorted_contributions[0][0] if sorted_contributions else 'N/A'}) "
                        f"drives {sorted_contributions[0][1]['percent_of_total_return']:.1f}% of your returns. "
                        f"{'Well-diversified' if sorted_contributions[0][1]['percent_of_total_return'] < 40 else 'Very concentrated - consider rebalancing'}"
                    ),
                    "lowest_contributor": sorted_contributions[-1][0] if sorted_contributions else "N/A",
                    "why_diversify": (
                        "By holding multiple securities with different returns, you can achieve "
                        "a blended return without putting all eggs in one basket. "
                        "If your highest-return stock crashes, others may hold steady."
                    )
                }
            }, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response({
                "error": str(e),
                "status": "error"
            }, status=status.HTTP_400_BAD_REQUEST)


class PearsonCorrelationAnalysisView(APIView):
    """
    Calculate and interpret Pearson correlation from historical return data.
    
    POST /correlation/pearson-analysis/
    {
        "security_a_name": "Apple",
        "security_a_returns": [0.02, -0.01, 0.03, 0.005, -0.002],
        "security_b_name": "Microsoft",
        "security_b_returns": [0.025, -0.008, 0.032, 0.004, -0.001]
    }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            data = request.data
            
            sec_a_name = data.get("security_a_name")
            sec_a_returns = [float(x) for x in data.get("security_a_returns", [])]
            sec_b_name = data.get("security_b_name")
            sec_b_returns = [float(x) for x in data.get("security_b_returns", [])]
            
            if not sec_a_returns or not sec_b_returns:
                return Response({
                    "error": "Both securities must have return data"
                }, status=status.HTTP_400_BAD_REQUEST)
            
            # Calculate
            pearson_corr = PearsonCorrelation.calculate(sec_a_returns, sec_b_returns)
            covariance = PearsonCorrelation.covariance(sec_a_returns, sec_b_returns)
            interpretation = PearsonCorrelation.interpret(pearson_corr)
            
            # Volatilities for covariance explanation
            vol_a = np.std(sec_a_returns)
            vol_b = np.std(sec_b_returns)
            
            return Response({
                "status": "success",
                "analysis": {
                    "security_a": {
                        "name": sec_a_name,
                        "n_observations": len(sec_a_returns),
                        "average_return": f"{np.mean(sec_a_returns) * 100:.3f}%",
                        "volatility_std_dev": f"{vol_a * 100:.3f}%"
                    },
                    "security_b": {
                        "name": sec_b_name,
                        "n_observations": len(sec_b_returns),
                        "average_return": f"{np.mean(sec_b_returns) * 100:.3f}%",
                        "volatility_std_dev": f"{vol_b * 100:.3f}%"
                    }
                },
                "pearson_correlation": f"{pearson_corr:.4f}",
                "covariance": f"{covariance:.6f}",
                "interpretation": interpretation,
                "detailed_insight": {
                    "meaning": (
                        f"Pearson correlation of {pearson_corr:.3f} means: "
                        f"When {sec_a_name} goes up 1 standard deviation, {sec_b_name} tends to move "
                        f"{('in the same direction' if pearson_corr > 0 else 'in the opposite direction')} "
                        f"by {abs(pearson_corr):.3f} standard deviations. "
                        f"A correlation of 1.0 = perfect positive, -1.0 = perfect negative, 0 = independent."
                    ),
                    "diversification_benefit": (
                        f"{'Excellent diversification' if abs(pearson_corr) < 0.3 else 'Good diversification' if abs(pearson_corr) < 0.5 else 'Limited diversification'}: "
                        f"These assets {'move independently' if abs(pearson_corr) < 0.3 else 'sometimes move together' if abs(pearson_corr) < 0.7 else 'strongly move together'}. "
                        f"{'Consider adding them to a portfolio for downside protection' if pearson_corr < 0 else 'Be careful - both may fall together in a downturn'}"
                    ),
                    "when_to_use": (
                        "Use Pearson when: Your return data is normally distributed (bell curve), "
                        "you expect a linear relationship, and there are no extreme outliers. "
                        "If you have non-normal distributions, use Spearman instead."
                    )
                },
                "formula": "ρ = Cov(X,Y) / (σ_X × σ_Y)"
            }, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response({
                "error": str(e),
                "status": "error"
            }, status=status.HTTP_400_BAD_REQUEST)


class SpearmanCorrelationAnalysisView(APIView):
    """
    Calculate Spearman rank correlation - better for non-normal data.
    More robust to outliers than Pearson.
    
    POST /correlation/spearman-analysis/
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            data = request.data
            
            sec_a_name = data.get("security_a_name")
            sec_a_returns = [float(x) for x in data.get("security_a_returns", [])]
            sec_b_name = data.get("security_b_name")
            sec_b_returns = [float(x) for x in data.get("security_b_returns", [])]
            
            if not sec_a_returns or not sec_b_returns:
                return Response({
                    "error": "Both securities must have return data"
                }, status=status.HTTP_400_BAD_REQUEST)
            
            # Calculate Spearman with detailed breakdown
            detailed = SpearmanCorrelation.detailed_calculation(sec_a_returns, sec_b_returns)
            interpretation = PearsonCorrelation.interpret(detailed["spearman_correlation"])
            
            return Response({
                "status": "success",
                "calculation_details": {
                    "n_observations": detailed["n_observations"],
                    "formula": detailed["formula_used"],
                    "sum_of_squared_rank_differences": detailed["sum_d_squared"]
                },
                "spearman_correlation": f"{detailed['spearman_correlation']:.4f}",
                "interpretation": interpretation,
                "plain_english": {
                    "meaning": (
                        f"Spearman correlation of {detailed['spearman_correlation']:.3f} means: "
                        f"When {sec_a_name} ranks go up, {sec_b_name} ranks tend to "
                        f"{'go up too' if detailed['spearman_correlation'] > 0 else 'go down'}. "
                        f"Spearman focuses on ORDER of movements, not exact values."
                    ),
                    "vs_pearson": (
                        "Unlike Pearson, Spearman doesn't care about exact return values - "
                        "it only cares if one consistently goes up when the other goes up. "
                        "This makes it great for non-linear relationships and data with outliers."
                    ),
                    "when_to_use": (
                        "Use Spearman when: Your data has outliers, the relationship isn't linear, "
                        "or you're looking at ordinal rankings (1st place, 2nd place, etc.). "
                        "For typical stock returns, Pearson is more common."
                    ),
                    "robustness": (
                        "A one-day market crash won't distort Spearman as much as Pearson. "
                        "The rank stays the same even if magnitude changes."
                    )
                },
                "rank_data_summary": {
                    "n_observations": detailed["n_observations"],
                    "rank_concordance": (
                        f"How well do the ranks match? "
                        f"Σd² = {detailed['sum_d_squared']:.0f} - "
                        f"{'Small differences in rank ordering' if detailed['sum_d_squared'] < 100 else 'Large differences'}"
                    )
                }
            }, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response({
                "error": str(e),
                "status": "error"
            }, status=status.HTTP_400_BAD_REQUEST)


class KendallCorrelationAnalysisView(APIView):
    """
    Calculate Kendall's Tau - most robust rank correlation.
    Preferred for ordinal data and tied observations.
    
    POST /correlation/kendall-analysis/
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            data = request.data
            
            sec_a_name = data.get("security_a_name")
            sec_a_returns = [float(x) for x in data.get("security_a_returns", [])]
            sec_b_name = data.get("security_b_name")
            sec_b_returns = [float(x) for x in data.get("security_b_returns", [])]
            
            if not sec_a_returns or not sec_b_returns:
                return Response({
                    "error": "Both securities must have return data"
                }, status=status.HTTP_400_BAD_REQUEST)
            
            detailed = KendallCorrelation.detailed_calculation(sec_a_returns, sec_b_returns)
            interpretation = PearsonCorrelation.interpret(detailed["kendall_tau"])
            
            return Response({
                "status": "success",
                "calculation_details": {
                    "n_observations": detailed["n_observations"],
                    "total_pairs": detailed["total_pairs"],
                    "concordant_pairs": detailed["concordant_pairs"],
                    "discordant_pairs": detailed["discordant_pairs"],
                    "formula": detailed["formula"]
                },
                "kendall_tau": f"{detailed['kendall_tau']:.4f}",
                "interpretation": interpretation,
                "plain_english": {
                    "meaning": (
                        f"Kendall's Tau of {detailed['kendall_tau']:.3f} means: "
                        f"Of all possible pairs, {detailed['concordant_pairs']} move together (concordant) "
                        f"and {detailed['discordant_pairs']} move opposite (discordant). "
                        f"Tau = (C - D) / Total = {detailed['kendall_tau']:.3f}"
                    ),
                    "concordant_vs_discordant": (
                        f"Concordant pairs: {detailed['concordant_pairs']} "
                        f"({detailed['concordant_pairs']/detailed['total_pairs']*100:.1f}% of all pairs) - "
                        f"when {sec_a_name} goes up, {sec_b_name} goes up. "
                        f"Discordant pairs: {detailed['discordant_pairs']} "
                        f"({detailed['discordant_pairs']/detailed['total_pairs']*100:.1f}%) - "
                        f"opposite movements."
                    ),
                    "vs_spearman": (
                        "Kendall Tau is usually more conservative (smaller absolute value) than Spearman. "
                        "Kendall is more robust when there are ties (e.g., multiple days with same return). "
                        "Financial analysts often prefer Kendall for this reason."
                    ),
                    "when_to_use": (
                        "Use Kendall when: Dealing with ranked data (1st, 2nd, 3rd...), "
                        "multiple observations with identical values (ties), "
                        "or you want the most mathematically robust measure."
                    )
                }
            }, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response({
                "error": str(e),
                "status": "error"
            }, status=status.HTTP_400_BAD_REQUEST)


class CorrelationMethodComparisonView(APIView):
    """
    Compare all three correlation methods side-by-side.
    Shows investor which method is best for their situation.
    
    POST /correlation/method-comparison/
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            data = request.data
            
            sec_a_name = data.get("security_a_name")
            sec_a_returns = [float(x) for x in data.get("security_a_returns", [])]
            sec_b_name = data.get("security_b_name")
            sec_b_returns = [float(x) for x in data.get("security_b_returns", [])]
            
            comparison = CorrelationComparison.compare_all(sec_a_returns, sec_b_returns)
            
            return Response({
                "status": "success",
                "securities": {
                    "a": sec_a_name,
                    "b": sec_b_name,
                    "n_observations": len(sec_a_returns)
                },
                "correlation_methods": {
                    "pearson": {
                        "value": f"{comparison['pearson_correlation']:.4f}" if comparison['pearson_correlation'] is not None else "N/A",
                        "interpretation": comparison['interpretation']['pearson']
                    },
                    "spearman": {
                        "value": f"{comparison['spearman_correlation']:.4f}" if comparison['spearman_correlation'] is not None else "N/A",
                        "interpretation": comparison['interpretation']['spearman']
                    },
                    "kendall": {
                        "value": f"{comparison['kendall_tau']:.4f}" if comparison['kendall_tau'] is not None else "N/A",
                        "interpretation": comparison['interpretation']['kendall']
                    }
                },
                "which_to_use": comparison['guidance'],
                "note": comparison['note'],
                "plain_english_comparison": {
                    "quick_rules": [
                        "Pearson: Best for normally distributed, linear relationships",
                        "Spearman: Best when data has outliers or non-linear movements",
                        "Kendall: Most robust, especially when you have tied values"
                    ],
                    "usually_true": "Spearman > Kendall in absolute value, both more robust than Pearson",
                    "practical_advice": (
                        "For investment analysis with daily returns: Use Pearson for speed and tradition, "
                        "but verify with Spearman if you see extreme outliers (crashed stocks). "
                        "Use Kendall if you're ranking securities (1st pick, 2nd pick, etc.)"
                    )
                }
            }, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response({
                "error": str(e),
                "status": "error"
            }, status=status.HTTP_400_BAD_REQUEST)


class DiversificationBenefitAnalysisView(APIView):
    """
    Quantify how much risk reduction comes from diversification.
    Shows investor exactly why diversification matters.
    
    POST /correlation/diversification-benefit/
    {
        "securities": [...],
        "weights": [...],
        "correlation_matrix": [[1.0, 0.5], [0.5, 1.0]]
    }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            data = request.data
            
            securities_data = data.get("securities", [])
            weights = [float(w) for w in data.get("weights", [])]
            corr_matrix_data = data.get("correlation_matrix", [])
            
            securities = [
                Security(
                    name=s.get("name"),
                    expected_return=float(s.get("expected_return")),
                    volatility=float(s.get("volatility")),
                    ticker=s.get("ticker", "")
                )
                for s in securities_data
            ]
            
            portfolio = Portfolio(
                securities=securities,
                weights=weights,
                portfolio_name=data.get("portfolio_name", "Diversified Portfolio")
            )
            
            is_valid, message = portfolio.validate()
            if not is_valid:
                return Response({"error": message}, status=status.HTTP_400_BAD_REQUEST)
            
            correlation_matrix = np.array(corr_matrix_data)
            
            benefit = PortfolioVarianceCalculator.diversification_benefit_analysis(
                portfolio, correlation_matrix
            )
            
            # Individual volatilities
            individual_vols = [s.volatility * 100 for s in securities]
            min_vol = min(individual_vols)
            max_vol = max(individual_vols)
            
            return Response({
                "status": "success",
                "portfolio": portfolio.portfolio_name,
                "diversification_metrics": {
                    "portfolio_volatility": f"{benefit['portfolio_volatility']:.2f}%",
                    "weighted_average_volatility": f"{benefit['weighted_avg_volatility']:.2f}%",
                    "variance_reduction": f"{benefit['variance_reduction_percent']:.2f}%",
                    "individual_volatilities": [f"{vol:.2f}%" for vol in individual_vols],
                    "range_of_volatilities": f"{min_vol:.2f}% to {max_vol:.2f}%"
                },
                "correlation_profile": {
                    "average_correlation": f"{benefit['average_correlation']:.3f}",
                    "assessment": (
                        "Low correlations are better - they reduce portfolio risk. "
                        "Negative correlations provide the best hedging."
                    )
                },
                "diversification_benefit_plain_language": {
                    "headline": benefit["diversification_insight"],
                    "math_explanation": (
                        f"Without diversification, your portfolio volatility would be "
                        f"{benefit['weighted_avg_volatility']:.2f}% (weighted average). "
                        f"With diversification, it's only {benefit['portfolio_volatility']:.2f}%. "
                        f"That's a {benefit['variance_reduction_percent']:.2f}% reduction in risk!"
                    ),
                    "real_example": (
                        f"If you had $100,000 invested: "
                        f"Without diversification, a 1 standard deviation move = ${100000 * benefit['weighted_avg_volatility']/100:.0f} swing. "
                        f"With diversification, same move = ${100000 * benefit['portfolio_volatility']/100:.0f} swing. "
                        f"You reduced your risk by ${100000 * (benefit['weighted_avg_volatility'] - benefit['portfolio_volatility'])/100:.0f}."
                    ),
                    "why_it_works": (
                        "When correlation < 1.0, assets don't all crash at the same time. "
                        "Some may be down while others are up. This cancels out losses. "
                        "The lower the correlation, the better the protection."
                    )
                }
            }, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response({
                "error": str(e),
                "status": "error"
            }, status=status.HTTP_400_BAD_REQUEST)


class MarketStressScenarioView(APIView):
    """
    Analyze portfolio behavior in normal vs. stressed market conditions.
    Shows investor that diversification can fail when needed most!
    
    POST /correlation/market-stress/
    {
        "securities": [...],
        "weights": [...],
        "normal_correlations": [[1.0, 0.5], [0.5, 1.0]],
        "stressed_correlations": [[1.0, 0.9], [0.9, 1.0]],
        "volatility_multiple": 2.5
    }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            data = request.data
            
            securities_data = data.get("securities", [])
            weights = [float(w) for w in data.get("weights", [])]
            normal_corr_data = data.get("normal_correlations", [])
            stressed_corr_data = data.get("stressed_correlations", [])
            volatility_multiple = float(data.get("volatility_multiple", 2.0))
            
            securities = [
                Security(
                    name=s.get("name"),
                    expected_return=float(s.get("expected_return")),
                    volatility=float(s.get("volatility")),
                    ticker=s.get("ticker", "")
                )
                for s in securities_data
            ]
            
            portfolio = Portfolio(
                securities=securities,
                weights=weights,
                portfolio_name=data.get("portfolio_name", "Portfolio")
            )
            
            is_valid, message = portfolio.validate()
            if not is_valid:
                return Response({"error": message}, status=status.HTTP_400_BAD_REQUEST)
            
            normal_corr_matrix = np.array(normal_corr_data)
            stressed_corr_matrix = np.array(stressed_corr_data)
            
            scenario = MarketStressAnalysis.analyze_scenario(
                portfolio, normal_corr_matrix, stressed_corr_matrix, volatility_multiple
            )
            
            return Response({
                "status": "success",
                "portfolio_name": portfolio.portfolio_name,
                "normal_market_conditions": scenario["normal_conditions"],
                "stressed_market_conditions": scenario["stressed_conditions"],
                "stress_impact_analysis": {
                    "volatility_increase_percent": f"{scenario['stress_impact']['volatility_increase_percent']:.1f}%",
                    "correlation_increase": f"{scenario['stress_impact']['correlation_increase']:.3f}",
                    "sharpe_ratio_decline": f"{scenario['stress_impact']['sharpe_ratio_decline']:.3f}",
                    "risk_adjusted_return_decline": f"{scenario['stress_impact']['risk_adjusted_return_decline_percent']:.1f}%"
                },
                "real_world_consequences": scenario["real_world_insight"],
                "historical_examples": {
                    "feb_2022": {
                        "what_happened": "Tech stocks & utilities fell together despite low normal correlation",
                        "correlation_change": "From ~0.5 to ~0.85",
                        "investor_impact": "Diversification benefit disappeared"
                    },
                    "covid_march_2020": {
                        "what_happened": "Stocks, bonds, commodities all crashed together",
                        "correlation_change": "All correlations spiked to near +0.9",
                        "investor_impact": "No safe assets - hedges failed"
                    },
                    "lesson": "Your diversification is weakest when you need it most"
                },
                "recommendations": {
                    "defense": "Keep 5-10% in cash - it's a position, not dead money",
                    "hedging": "Consider adding assets with NEGATIVE correlations",
                    "rebalancing": "Buy dips with your cash reserves, not margin",
                    "humility": "All models assume historical patterns repeat. They don't."
                }
            }, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response({
                "error": str(e),
                "status": "error"
            }, status=status.HTTP_400_BAD_REQUEST)


class RealWorldScenariosView(APIView):
    """
    Pre-built scenarios showing different correlation impacts.
    Helps investors understand diversification in real terms.
    
    GET /correlation/real-world-scenarios/
    """
    permission_classes = [AllowAny]

    def get(self, request):
        try:
            scenarios = RealWorldExample.two_asset_portfolio_scenarios()
            
            formatted_scenarios = []
            for scenario in scenarios:
                portfolio = Portfolio(
                    securities=[scenario["security_a"], scenario["security_b"]],
                    weights=scenario["weights"],
                    portfolio_name=scenario["name"]
                )
                
                corr_matrix = np.array([
                    [1.0, scenario["correlation"]],
                    [scenario["correlation"], 1.0]
                ])
                
                portfolio_return = PortfolioReturnCalculator.calculate_expected_return(portfolio)
                portfolio_vol = PortfolioVarianceCalculator.calculate_std_dev(
                    portfolio, corr_matrix
                )
                
                formatted_scenarios.append({
                    "name": scenario["name"],
                    "correlation": scenario["correlation"],
                    "correlation_interpretation": PearsonCorrelation.interpret(scenario["correlation"]),
                    "securities": {
                        "a": {
                            "name": scenario["security_a"].name,
                            "return": f"{scenario['security_a'].expected_return * 100:.1f}%",
                            "volatility": f"{scenario['security_a'].volatility * 100:.1f}%",
                            "weight": f"{scenario['weights'][0] * 100:.0f}%"
                        },
                        "b": {
                            "name": scenario["security_b"].name,
                            "return": f"{scenario['security_b'].expected_return * 100:.1f}%",
                            "volatility": f"{scenario['security_b'].volatility * 100:.1f}%",
                            "weight": f"{scenario['weights'][1] * 100:.0f}%"
                        }
                    },
                    "portfolio_metrics": {
                        "expected_return": f"{portfolio_return * 100:.2f}%",
                        "volatility": f"{portfolio_vol * 100:.2f}%",
                        "weighted_avg_vol": f"{scenario['weights'][0] * scenario['security_a'].volatility * 100 + scenario['weights'][1] * scenario['security_b'].volatility * 100:.2f}%"
                    },
                    "key_insight": scenario["insight"],
                    "real_world_case": scenario["real_case"]
                })
            
            market_crash = RealWorldExample.market_crash_scenario()
            
            return Response({
                "status": "success",
                "portfolio_scenarios": formatted_scenarios,
                "market_crash_case_study": market_crash,
                "overall_learning": {
                    "diversification_works_when": [
                        "Markets are calm (volatility low)",
                        "Correlations are stable and low",
                        "You have long investment horizon",
                        "You don't panic sell"
                    ],
                    "diversification_fails_when": [
                        "Markets crash (volatility spikes)",
                        "All correlations jump to +0.9 or higher",
                        "You need liquidity (forced selling)",
                        "You panic and sell everything"
                    ],
                    "key_takeaway": (
                        "Diversification reduces risk under normal conditions but doesn't eliminate tail risk. "
                        "The best protection is cash reserves, rebalancing discipline, and psychological strength."
                    )
                }
            }, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response({
                "error": str(e),
                "status": "error"
            }, status=status.HTTP_400_BAD_REQUEST)


class ETFCorrelationAnalysisView(APIView):
    """
    Analyze an ETF's composition and how it affects portfolio risk.
    
    POST /correlation/etf-analysis/
    {
        "etf_name": "XLK",
        "sector": "Technology",
        "top_holdings": [
            {"ticker": "MSFT", "weight": 0.2258},
            {"ticker": "AAPL", "weight": 0.2105},
            ...
        ],
        "benchmark_return": 0.12,
        "expense_ratio": 0.0003
    }
    """
    permission_classes = [AllowAny]

    def post(self, request):
        try:
            data = request.data
            
            etf_name = data.get("etf_name", "Unknown ETF")
            sector = data.get("sector", "Unknown Sector")
            top_holdings = data.get("top_holdings", [])
            benchmark_return = float(data.get("benchmark_return", 0.12))
            expense_ratio = float(data.get("expense_ratio", 0.001))
            
            analysis = ETFAnalysis.analyze_etf(
                etf_name, top_holdings, sector, benchmark_return, expense_ratio
            )
            
            return Response({
                "status": "success",
                "etf": analysis,
                "concentration_risk": {
                    "top_10_weight": f"{analysis['top_10_concentration']:.1f}%",
                    "assessment": analysis["concentration_insight"],
                    "recommendation": (
                        "If top 10 > 50%: Consider diversifying with other ETFs. "
                        "If top 10 < 30%: You have good diversification within the ETF."
                    )
                },
                "cost_analysis": {
                    "annual_percentage": f"{analysis['expense_ratio_annual']:.3f}%",
                    "on_10k_annual": f"${analysis['annual_cost_on_10k']:.2f}",
                    "over_30_years_on_10k": f"${analysis['annual_cost_on_10k'] * 30:.0f}",
                    "cost_insight": analysis["expense_ratio_insight"]
                },
                "expected_outcome": {
                    "gross_return": f"{analysis['benchmark_return']:.2f}%",
                    "annual_fees": f"{analysis['expense_ratio_annual']:.3f}%",
                    "net_return": f"{analysis['net_return_estimate']:.2f}%",
                    "implication": (
                        f"After fees, you'll net {analysis['net_return_estimate']:.2f}% annually. "
                        f"Over 10 years, on $100k, that's about ${100000 * (1 + analysis['net_return_estimate']/100) ** 10:.0f} (vs ${100000 * (1 + analysis['benchmark_return']/100) ** 10:.0f} without fees)"
                    )
                }
            }, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response({
                "error": str(e),
                "status": "error"
            }, status=status.HTTP_400_BAD_REQUEST)