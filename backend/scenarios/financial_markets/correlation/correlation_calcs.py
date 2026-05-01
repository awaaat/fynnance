"""
correlation_calcs.py ─ Correlation & Portfolio Diversification Formula Engine
================================================================================
Comprehensive implementation covering ALL formulas from WQU Financial Markets M3,
Lessons 1, 2, 3 & 4:
  - Lesson 1: Portfolio Returns and Standard Deviations
  - Lesson 2: Correlation (Pearson, Spearman, Kendall)
  - Lesson 3: Exchange-Traded Funds (ETFs)
  - Lesson 4: Volatility and Correlations in Market Stress

This module translates complex financial theory into actionable insights for
non-technical investors to understand their portfolio risk and diversification
benefits in plain language.
"""

import numpy as np
import math
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
from scipy import stats
from collections import OrderedDict


# ============================================================================
# DATA MODELS & VALIDATION
# ============================================================================

@dataclass
class Security:
    """Represents a single security (stock, bond, crypto, ETF)"""
    name: str
    expected_return: float  # decimal: 0.05 = 5%
    volatility: float  # decimal: 0.03 = 3%
    ticker: str = ""
    asset_class: str = "equity"  # equity, fixed_income, crypto, etf


@dataclass
class Portfolio:
    """Represents a collection of securities with weights"""
    securities: List[Security]
    weights: List[float]
    portfolio_name: str = "Portfolio"

    def validate(self) -> Tuple[bool, str]:
        """Validate portfolio construction"""
        if len(self.securities) != len(self.weights):
            return False, "Number of securities must match number of weights"
        
        if not np.isclose(sum(self.weights), 1.0, atol=1e-6):
            return False, f"Weights must sum to 1.0, got {sum(self.weights)}"
        
        if any(w < -1 or w > 1 for w in self.weights):
            return False, "Weights must be between -1 and 1"
        
        if len(self.securities) < 2:
            return False, "Portfolio must have at least 2 securities"
        
        return True, "Valid portfolio"


# ============================================================================
# LESSON 1: PORTFOLIO RETURNS AND STANDARD DEVIATIONS
# ============================================================================

class PortfolioReturnCalculator:
    """
    Calculates portfolio-level expected returns.
    Linear property: Portfolio return is always between individual security returns
    """

    @staticmethod
    def calculate_expected_return(portfolio: Portfolio) -> float:
        """
        Portfolio Expected Return = w_A × r_A + w_B × r_B + ... + w_N × r_N
        
        Simple average weighted by allocation percentage.
        This is a LINEAR function - return falls between component returns.
        
        Args:
            portfolio: Portfolio object with securities and weights
            
        Returns:
            float: Expected portfolio return (0.08 = 8%)
            
        Example:
            Stock A (5% return): 60% allocation
            Stock B (11% return): 40% allocation
            Portfolio return = 0.60 × 5% + 0.40 × 11% = 7.4%
        """
        if not portfolio.validate()[0]:
            raise ValueError(portfolio.validate()[1])
        
        portfolio_return = sum(
            weight * security.expected_return
            for weight, security in zip(portfolio.weights, portfolio.securities)
        )
        return portfolio_return

    @staticmethod
    def analyze_return_contribution(portfolio: Portfolio) -> Dict[str, Dict[str, float]]:
        """
        Detailed breakdown of how each security contributes to portfolio return.
        Helps investors understand which holdings drive their returns.
        """
        portfolio_return = PortfolioReturnCalculator.calculate_expected_return(portfolio)
        
        contribution = {}
        for security, weight in zip(portfolio.securities, portfolio.weights):
            individual_return = security.expected_return
            contribution_amount = weight * individual_return
            contribution_pct = (contribution_amount / portfolio_return * 100) if portfolio_return > 0 else 0
            
            contribution[security.name] = {
                "allocation_percent": weight * 100,
                "security_return": individual_return * 100,
                "contribution_to_return": contribution_amount * 100,
                "percent_of_total_return": contribution_pct,
            }
        
        return {
            "portfolio_return": portfolio_return * 100,
            "security_contributions": contribution
        }


class PortfolioVarianceCalculator:
    """
    Calculates portfolio-level volatility (standard deviation).
    NON-LINEAR property: Depends on correlation between securities.
    This is where diversification magic happens!
    """

    @staticmethod
    def calculate_variance(
        portfolio: Portfolio,
        correlation_matrix: np.ndarray
    ) -> float:
        """
        Portfolio Variance Formula:
        σ²_p = w_A² × σ²_A + w_B² × σ²_B + 2 × ρ_AB × w_A × w_B × σ_A × σ_B
        
        Three components:
        1. Individual variances (weighted squared): Always positive
        2. Interaction term (correlation): Can be positive or negative
        
        When correlation < 1, variance reduces. This is DIVERSIFICATION BENEFIT!
        When correlation = -1 (perfect hedge), variance minimized.
        
        Args:
            portfolio: Portfolio with securities and weights
            correlation_matrix: n×n correlation matrix (values -1 to 1)
            
        Returns:
            float: Portfolio variance
        """
        if not portfolio.validate()[0]:
            raise ValueError(portfolio.validate()[1])
        
        n = len(portfolio.securities)
        weights = np.array(portfolio.weights)
        volatilities = np.array([s.volatility for s in portfolio.securities])
        
        # Variance calculation using matrix form: w' × Cov × w
        # Where Cov = D × Corr × D (D is diagonal matrix of volatilities)
        cov_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                cov_matrix[i, j] = (
                    correlation_matrix[i, j] * volatilities[i] * volatilities[j]
                )
        
        variance = weights @ cov_matrix @ weights.T
        return variance

    @staticmethod
    def calculate_std_dev(
        portfolio: Portfolio,
        correlation_matrix: np.ndarray
    ) -> float:
        """Portfolio standard deviation (volatility)"""
        variance = PortfolioVarianceCalculator.calculate_variance(
            portfolio, correlation_matrix
        )
        return math.sqrt(variance)

    @staticmethod
    def diversification_benefit_analysis(
        portfolio: Portfolio,
        correlation_matrix: np.ndarray
    ) -> Dict[str, Any]:
        """
        Quantifies how much risk reduction comes from diversification.
        
        Perfect correlation (ρ=1): No diversification benefit
        Zero correlation (ρ=0): Moderate benefit
        Negative correlation (ρ=-1): Maximum benefit (perfect hedge)
        
        Returns detailed breakdown showing investor why diversification matters.
        """
        n = len(portfolio.securities)
        weights = np.array(portfolio.weights)
        volatilities = np.array([s.volatility for s in portfolio.securities])
        
        # Calculate portfolio vol
        portfolio_vol = PortfolioVarianceCalculator.calculate_std_dev(
            portfolio, correlation_matrix
        )
        
        # Calculate weighted average vol (what it would be with perfect correlation)
        weighted_avg_vol = sum(w * v for w, v in zip(weights, volatilities))
        
        # Calculate variance reduction
        variance_reduction = (weighted_avg_vol - portfolio_vol) / weighted_avg_vol * 100
        
        # Analyze correlation effect
        avg_correlation = (
            np.sum(np.triu(correlation_matrix, k=1)) / 
            (n * (n - 1) / 2) if n > 1 else 0
        )
        
        return {
            "portfolio_volatility": portfolio_vol * 100,
            "weighted_avg_volatility": weighted_avg_vol * 100,
            "variance_reduction_percent": variance_reduction,
            "average_correlation": avg_correlation,
            "diversification_insight": (
                f"Your portfolio reduces risk by {variance_reduction:.1f}% "
                f"compared to simply holding each security proportionally. "
                f"Average correlation: {avg_correlation:.2f}. "
                f"{'Lower correlations = better diversification' if avg_correlation < 0.5 else 'Higher correlations = less diversification'}"
            )
        }


class PortfolioSharpeRatio:
    """
    Sharpe Ratio = (Portfolio Return - Risk-Free Rate) / Portfolio Volatility
    
    Answers: "How much return am I earning per unit of risk?"
    Higher = Better. Compare portfolios with this metric.
    """

    @staticmethod
    def calculate(
        portfolio: Portfolio,
        correlation_matrix: np.ndarray,
        risk_free_rate: float = 0.01  # 1% default
    ) -> float:
        """
        Calculate Sharpe Ratio for portfolio.
        
        Args:
            portfolio: Portfolio object
            correlation_matrix: Correlation between securities
            risk_free_rate: Risk-free rate (typically 1-3%)
            
        Returns:
            float: Sharpe ratio (higher is better)
        """
        portfolio_return = PortfolioReturnCalculator.calculate_expected_return(portfolio)
        portfolio_vol = PortfolioVarianceCalculator.calculate_std_dev(
            portfolio, correlation_matrix
        )
        
        if portfolio_vol == 0:
            return float('inf')
        
        sharpe = (portfolio_return - risk_free_rate) / portfolio_vol
        return sharpe

    @staticmethod
    def compare_portfolios(
        portfolios: List[Portfolio],
        correlation_matrices: List[np.ndarray],
        risk_free_rate: float = 0.01
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare multiple portfolios using Sharpe Ratio.
        Helps investor choose best risk-adjusted returns.
        """
        comparison = {}
        for portfolio, corr_matrix in zip(portfolios, correlation_matrices):
            sharpe = PortfolioSharpeRatio.calculate(
                portfolio, corr_matrix, risk_free_rate
            )
            port_return = PortfolioReturnCalculator.calculate_expected_return(portfolio)
            port_vol = PortfolioVarianceCalculator.calculate_std_dev(
                portfolio, corr_matrix
            )
            
            comparison[portfolio.portfolio_name] = {
                "expected_return": port_return * 100,
                "volatility": port_vol * 100,
                "sharpe_ratio": sharpe,
                "return_per_unit_risk": f"{sharpe:.3f}"
            }
        
        # Rank by Sharpe
        ranked = sorted(
            comparison.items(),
            key=lambda x: x[1]["sharpe_ratio"],
            reverse=True
        )
        
        return {
            "comparison": comparison,
            "ranking": [item[0] for item in ranked]
        }


# ============================================================================
# LESSON 2: CORRELATION ANALYSIS
# ============================================================================

class PearsonCorrelation:
    """
    Pearson Correlation Coefficient
    ρ = Cov(X,Y) / (σ_X × σ_Y)
    
    Measures LINEAR association between two variables.
    Range: -1 (perfect negative) to +1 (perfect positive)
    Requires: Normal distribution, no outliers
    """

    @staticmethod
    def calculate(x_returns: List[float], y_returns: List[float]) -> float:
        """
        Calculate Pearson correlation from two return series.
        
        Args:
            x_returns: Historical returns of security X
            y_returns: Historical returns of security Y
            
        Returns:
            float: Correlation coefficient (-1 to 1)
        """
        if len(x_returns) != len(y_returns):
            raise ValueError("Return series must have same length")
        
        x = np.array(x_returns)
        y = np.array(y_returns)
        
        correlation = np.corrcoef(x, y)[0, 1]
        return correlation

    @staticmethod
    def covariance(x_returns: List[float], y_returns: List[float]) -> float:
        """
        Calculate covariance between two security returns.
        Covariance = ρ × σ_X × σ_Y
        """
        x = np.array(x_returns)
        y = np.array(y_returns)
        return np.cov(x, y)[0, 1]

    @staticmethod
    def interpret(correlation: float) -> str:
        """
        Plain language interpretation of correlation value.
        """
        if correlation >= 0.9:
            return "Very strong positive: Assets move together almost perfectly"
        elif correlation >= 0.7:
            return "Strong positive: Assets tend to move in same direction"
        elif correlation >= 0.3:
            return "Moderate positive: Some tendency to move together"
        elif correlation >= -0.3:
            return "Weak/near zero: Assets move independently"
        elif correlation >= -0.7:
            return "Moderate negative: Some tendency to move opposite"
        elif correlation >= -0.9:
            return "Strong negative: Assets strongly hedge each other"
        else:
            return "Very strong negative: Perfect or near-perfect hedge"


class SpearmanCorrelation:
    """
    Spearman's Rank Correlation Coefficient
    ρ_s = 1 - (6 × Σd²) / (n(n²-1))
    
    Measures MONOTONIC association (not just linear).
    Uses ranks instead of actual values.
    Does NOT require normality.
    Better for non-linear relationships and data with outliers.
    
    Advantage over Pearson: More robust to outliers, captures non-linear
    relationships where variables move together but not in linear fashion.
    """

    @staticmethod
    def calculate(x_returns: List[float], y_returns: List[float]) -> float:
        """
        Calculate Spearman rank correlation.
        
        Procedure:
        1. Rank each series (1 = smallest, n = largest)
        2. Calculate differences in ranks
        3. Apply Spearman formula
        
        Args:
            x_returns: Historical returns of security X
            y_returns: Historical returns of security Y
            
        Returns:
            float: Spearman correlation coefficient (-1 to 1)
        """
        if len(x_returns) != len(y_returns):
            raise ValueError("Return series must have same length")
        
        x = np.array(x_returns)
        y = np.array(y_returns)
        
        spearman_corr = stats.spearmanr(x, y)[0]
        return spearman_corr

    @staticmethod
    def detailed_calculation(x_returns: List[float], y_returns: List[float]) -> Dict[str, Any]:
        """
        Step-by-step Spearman calculation for educational purposes.
        Shows how ranks are computed and differences calculated.
        """
        x = np.array(x_returns)
        y = np.array(y_returns)
        
        # Rank the data
        x_ranks = stats.rankdata(x)
        y_ranks = stats.rankdata(y)
        
        # Calculate rank differences
        d = x_ranks - y_ranks
        d_squared = d ** 2
        sum_d_squared = np.sum(d_squared)
        
        n = len(x)
        denominator = n * (n**2 - 1)
        spearman = 1 - (6 * sum_d_squared) / denominator
        
        return {
            "n_observations": n,
            "x_ranks": list(x_ranks),
            "y_ranks": list(y_ranks),
            "rank_differences": list(d),
            "sum_d_squared": sum_d_squared,
            "spearman_correlation": spearman,
            "formula_used": "ρ_s = 1 - (6 × Σd²) / (n(n²-1))"
        }


class KendallCorrelation:
    """
    Kendall's Tau Correlation Coefficient
    τ = (C - D) / (C + D)
    
    Where:
    C = Number of concordant pairs (move in same direction)
    D = Number of discordant pairs (move in opposite direction)
    
    Measures rank-based association.
    More robust than Spearman in presence of tied ranks.
    Preferred for ordinal data and tied observations.
    
    Interpretation: Proportion of pairs that agree on ordering.
    """

    @staticmethod
    def calculate(x_returns: List[float], y_returns: List[float]) -> float:
        """
        Calculate Kendall's Tau correlation.
        
        Args:
            x_returns: Historical returns of security X
            y_returns: Historical returns of security Y
            
        Returns:
            float: Kendall Tau coefficient (-1 to 1)
        """
        if len(x_returns) != len(y_returns):
            raise ValueError("Return series must have same length")
        
        x = np.array(x_returns)
        y = np.array(y_returns)
        
        tau, _ = stats.kendalltau(x, y)
        return tau

    @staticmethod
    def detailed_calculation(x_returns: List[float], y_returns: List[float]) -> Dict[str, Any]:
        """
        Detailed Kendall Tau calculation showing concordant/discordant pairs.
        """
        x = np.array(x_returns)
        y = np.array(y_returns)
        
        # Rank the data
        x_ranks = stats.rankdata(x)
        y_ranks = stats.rankdata(y)
        
        # Count concordant and discordant pairs
        n = len(x)
        concordant = 0
        discordant = 0
        
        for i in range(n):
            for j in range(i + 1, n):
                x_order = (x_ranks[i] - x_ranks[j]) > 0
                y_order = (y_ranks[i] - y_ranks[j]) > 0
                
                if x_order == y_order:
                    concordant += 1
                else:
                    discordant += 1
        
        tau = (concordant - discordant) / (concordant + discordant) if (concordant + discordant) > 0 else 0
        
        return {
            "n_observations": n,
            "total_pairs": (n * (n - 1)) // 2,
            "concordant_pairs": concordant,
            "discordant_pairs": discordant,
            "kendall_tau": tau,
            "formula": "τ = (C - D) / (C + D)"
        }


class CorrelationComparison:
    """
    Compares three correlation methods to show their strengths/weaknesses.
    """

    @staticmethod
    def compare_all(x_returns: List[float], y_returns: List[float]) -> Dict[str, Any]:
        """
        Calculate all three correlation types and provide interpretation guide.
        """
        pearson = PearsonCorrelation.calculate(x_returns, y_returns)
        spearman = SpearmanCorrelation.calculate(x_returns, y_returns)
        kendall = KendallCorrelation.calculate(x_returns, y_returns)
        
        pearson_norm = isinstance(pearson, (int, float)) and not np.isnan(pearson)
        spearman_norm = isinstance(spearman, (int, float)) and not np.isnan(spearman)
        kendall_norm = isinstance(kendall, (int, float)) and not np.isnan(kendall)
        
        return {
            "pearson_correlation": pearson if pearson_norm else None,
            "spearman_correlation": spearman if spearman_norm else None,
            "kendall_tau": kendall if kendall_norm else None,
            "interpretation": {
                "pearson": f"Linear association: {PearsonCorrelation.interpret(pearson) if pearson_norm else 'N/A'}",
                "spearman": f"Monotonic association: {PearsonCorrelation.interpret(spearman) if spearman_norm else 'N/A'}",
                "kendall": f"Ordinal association: {PearsonCorrelation.interpret(kendall) if kendall_norm else 'N/A'}"
            },
            "guidance": {
                "use_pearson_when": "Data is normally distributed and relationship appears linear",
                "use_spearman_when": "Non-linear monotonic relationships or small outliers present",
                "use_kendall_when": "Dealing with ordinal data or many tied values"
            },
            "note": "Spearman is usually larger than Kendall; both more robust than Pearson"
        }


# ============================================================================
# LESSON 3: EXCHANGE-TRADED FUNDS (ETFs)
# ============================================================================

class ETFAnalysis:
    """
    ETFs are securities that contain portfolios of other securities.
    Think of them as "fund of securities" - instant diversification.
    """

    @staticmethod
    def analyze_etf(
        etf_name: str,
        top_holdings: List[Dict[str, Any]],  # [{"ticker": "MSFT", "weight": 0.2258, ...}]
        sector: str = "Technology",
        benchmark_return: float = 0.12,
        expense_ratio: float = 0.0003
    ) -> Dict[str, Any]:
        """
        Analyze an ETF and explain its composition and costs to non-technical investor.
        
        Args:
            etf_name: Name of ETF (e.g., "XLK - Technology Select SPDR")
            top_holdings: List of top 10 holdings with weights
            sector: What sector does it focus on
            benchmark_return: Expected return of the index it tracks
            expense_ratio: Annual fee (0.0003 = 0.03%)
        """
        total_weight = sum(h.get("weight", 0) for h in top_holdings)
        top_10_concentration = min(total_weight, 1.0) * 100
        
        return {
            "etf_name": etf_name,
            "sector": sector,
            "holdings_count": len(top_holdings),
            "top_10_concentration": top_10_concentration,
            "concentration_insight": (
                f"Your top 10 holdings account for {top_10_concentration:.1f}% of the fund. "
                f"{'This is well-diversified.' if top_10_concentration < 50 else 'This is concentrated - higher risk if these companies stumble.'}"
            ),
            "top_holdings": top_holdings[:10],
            "expense_ratio_annual": expense_ratio * 100,
            "annual_cost_on_10k": expense_ratio * 10000,
            "expense_ratio_insight": (
                f"You pay ${expense_ratio * 10000:.2f} per year on a $10,000 investment. "
                f"{'Passive ETFs are very cost-efficient.' if expense_ratio < 0.001 else 'This is higher - check for active vs passive.'}"
            ),
            "benchmark_return": benchmark_return * 100,
            "net_return_estimate": (benchmark_return - expense_ratio) * 100
        }


# ============================================================================
# LESSON 4: VOLATILITY AND CORRELATIONS IN MARKET STRESS
# ============================================================================

class MarketStressAnalysis:
    """
    Real-world insight: Correlations INCREASE when volatility INCREASES!
    
    This is crucial: Your diversification benefit DISAPPEARS when you need it most.
    
    Historical examples:
    - 2022 Market Crash: Bonds (usually negative corr to stocks) fell too
    - Bitcoin collapse: Crypto, stocks, bonds all fell together
    - COVID Crash 2020: Diversification failed initially
    """

    @staticmethod
    def analyze_scenario(
        portfolio: Portfolio,
        normal_correlations: np.ndarray,
        stressed_correlations: np.ndarray,
        volatility_multiple: float = 2.0  # Volatility 2x higher
    ) -> Dict[str, Any]:
        """
        Compare portfolio behavior in normal vs stressed market conditions.
        
        Shows investor that diversification benefit can evaporate.
        """
        # Normal conditions
        normal_vol = PortfolioVarianceCalculator.calculate_std_dev(
            portfolio, normal_correlations
        )
        normal_return = PortfolioReturnCalculator.calculate_expected_return(portfolio)
        normal_sharpe = PortfolioSharpeRatio.calculate(
            portfolio, normal_correlations
        )
        
        # Stressed conditions: correlations increase, volatility increases
        stressed_vol = PortfolioVarianceCalculator.calculate_std_dev(
            portfolio, stressed_correlations
        ) * volatility_multiple
        stressed_return = normal_return  # Return expectations don't change
        stressed_sharpe = (stressed_return - 0.01) / stressed_vol if stressed_vol > 0 else 0
        
        # Analyze correlation change
        avg_normal_corr = np.mean(np.triu(normal_correlations, k=1))
        avg_stressed_corr = np.mean(np.triu(stressed_correlations, k=1))
        
        return {
            "normal_conditions": {
                "portfolio_volatility": normal_vol * 100,
                "expected_return": normal_return * 100,
                "sharpe_ratio": normal_sharpe,
                "average_correlation": avg_normal_corr
            },
            "stressed_conditions": {
                "portfolio_volatility": stressed_vol * 100,
                "expected_return": stressed_return * 100,
                "sharpe_ratio": stressed_sharpe,
                "average_correlation": avg_stressed_corr
            },
            "stress_impact": {
                "volatility_increase_percent": (
                    (stressed_vol - normal_vol) / normal_vol * 100
                ),
                "correlation_increase": avg_stressed_corr - avg_normal_corr,
                "sharpe_ratio_decline": normal_sharpe - stressed_sharpe,
                "risk_adjusted_return_decline_percent": (
                    (stressed_sharpe - normal_sharpe) / normal_sharpe * 100 
                    if normal_sharpe > 0 else 0
                )
            },
            "real_world_insight": (
                f"In market stress:\n"
                f"1. Your portfolio volatility INCREASES {(stressed_vol/normal_vol - 1)*100:.1f}%\n"
                f"2. Correlations RISE from {avg_normal_corr:.2f} to {avg_stressed_corr:.2f}\n"
                f"3. Your diversification benefit SHRINKS by {(1 - stressed_sharpe/normal_sharpe)*100:.1f}%\n"
                f"4. This is when losses hurt most - your hedges fail you.\n"
                f"\nAction: Hold some highly-liquid assets. Accept lower returns for safety."
            )
        }


class CorrelationMatrix:
    """
    Helper class for constructing and analyzing correlation matrices.
    """

    @staticmethod
    def from_returns(returns_data: Dict[str, List[float]]) -> Tuple[np.ndarray, Dict]:
        """
        Build correlation matrix from historical returns data.
        
        Args:
            returns_data: Dict mapping security names to list of returns
                         {"AAPL": [0.02, -0.01, 0.03, ...], ...}
        """
        securities = list(returns_data.keys())
        returns_matrix = np.array(list(returns_data.values()))
        
        corr_matrix = np.corrcoef(returns_matrix)
        
        # Create interpretable matrix with labels
        labeled_matrix = {}
        for i, sec1 in enumerate(securities):
            labeled_matrix[sec1] = {}
            for j, sec2 in enumerate(securities):
                labeled_matrix[sec1][sec2] = corr_matrix[i, j]
        
        return corr_matrix, labeled_matrix

    @staticmethod
    def interpret_matrix(corr_matrix: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        """
        Provide human-readable interpretation of correlation matrix.
        """
        securities = list(corr_matrix.keys())
        
        # Find correlations
        positive_correlations = []
        negative_correlations = []
        
        for i, sec1 in enumerate(securities):
            for j, sec2 in enumerate(securities):
                if i < j:  # Avoid duplicates and diagonal
                    corr_value = corr_matrix[sec1][sec2]
                    
                    if corr_value >= 0.3:
                        positive_correlations.append({
                            "pair": f"{sec1} ↔ {sec2}",
                            "correlation": corr_value,
                            "implication": "Move together - limited diversification benefit"
                        })
                    elif corr_value <= -0.3:
                        negative_correlations.append({
                            "pair": f"{sec1} ↔ {sec2}",
                            "correlation": corr_value,
                            "implication": "Move opposite - excellent diversification benefit"
                        })
        
        return {
            "positive_correlations": sorted(
                positive_correlations,
                key=lambda x: x["correlation"],
                reverse=True
            )[:5],  # Top 5
            "negative_correlations": sorted(
                negative_correlations,
                key=lambda x: x["correlation"]
            )[:5],  # Bottom 5
            "key_insight": (
                "Look for negative correlations in your portfolio - "
                "they provide the best downside protection."
            )
        }


# ============================================================================
# PRACTICAL HELPER: REAL MARKET DATA ANALYSIS
# ============================================================================

class RealWorldExample:
    """
    Demonstrates concepts with actual market scenarios from lesson materials.
    """

    @staticmethod
    def two_asset_portfolio_scenarios() -> List[Dict[str, Any]]:
        """
        Returns 5 real-world scenarios with different correlations.
        Helps investor understand diversification impact.
        """
        scenarios = [
            {
                "name": "Perfect Positive Correlation (ρ=1.0)",
                "security_a": Security("Tech Stock A", 0.05, 0.03, "AAPL", "equity"),
                "security_b": Security("Tech Stock B", 0.11, 0.08, "NVDA", "equity"),
                "correlation": 1.0,
                "weights": [0.5, 0.5],
                "insight": "No diversification benefit - portfolio vol = weighted avg. Pick the better stock.",
                "real_case": "Two competing semiconductor companies often move together"
            },
            {
                "name": "Strong Positive Correlation (ρ=0.7)",
                "security_a": Security("US Stock", 0.05, 0.03, "VOO", "equity"),
                "security_b": Security("European Stock", 0.06, 0.04, "EWU", "equity"),
                "correlation": 0.7,
                "weights": [0.6, 0.4],
                "insight": "Some diversification benefit - but limited. Global stocks tend to rise/fall together.",
                "real_case": "Global markets are increasingly correlated due to interconnected economies"
            },
            {
                "name": "Zero Correlation (ρ=0)",
                "security_a": Security("Stocks", 0.08, 0.15, "SPY", "equity"),
                "security_b": Security("Bonds", 0.03, 0.05, "BND", "fixed_income"),
                "correlation": 0.0,
                "weights": [0.6, 0.4],
                "insight": "Good diversification benefit - portfolio vol is less than weighted average.",
                "real_case": "Stocks and bonds have near-zero correlation in normal times"
            },
            {
                "name": "Strong Negative Correlation (ρ=-0.77)",
                "security_a": Security("Stocks", 0.08, 0.15, "SPY", "equity"),
                "security_b": Security("Utilities", 0.04, 0.05, "XLU", "equity"),
                "correlation": -0.77,
                "weights": [0.5, 0.5],
                "insight": "Excellent diversification! One tends to rise when other falls. Maximum protection.",
                "real_case": "Utilities are regulated - less affected by market swings than growth stocks"
            },
            {
                "name": "Perfect Negative Correlation (ρ=-1.0)",
                "security_a": Security("Long Stock", 0.06, 0.08, "LONG", "equity"),
                "security_b": Security("Short Position", 0.06, 0.08, "SHORT", "equity"),
                "correlation": -1.0,
                "weights": [0.5, 0.5],
                "insight": "Perfect hedge! Portfolio vol = 0 (theoretically). Risk eliminated but so is return.",
                "real_case": "Buying and shorting same stock creates a risk-free position (arbitrage)"
            }
        ]
        
        return scenarios

    @staticmethod
    def market_crash_scenario() -> Dict[str, Any]:
        """
        February 2022 market stress example from lesson materials.
        Shows how diversification fails in crashes.
        """
        return {
            "date": "February 3, 2022",
            "events": [
                {
                    "name": "Technology ETF Crash",
                    "ticker": "XLK, ARKW, SMH",
                    "daily_loss": -2.4,
                    "cause": "NASDAQ down 3% - sector rotation"
                },
                {
                    "name": "Meta Catastrophic Drop",
                    "ticker": "META",
                    "daily_loss": -26,
                    "cause": "Worse-than-expected user growth and higher costs",
                    "value_destroyed_usd_billions": 251,
                    "context": "~Annual GDP of Finland (5.5M people)"
                }
            ],
            "portfolio_impact": {
                "normal_times_assumed_vol": "8-12%",
                "crash_day_actual_loss": "15-20%+",
                "what_happened": [
                    "Your diversification disappeared",
                    "Correlations spiked to near-perfect positive",
                    "Bonds were down too (not the hedge you expected)",
                    "Bitcoin was down 17% in 4 days",
                    "All asset classes moving together"
                ]
            },
            "lesson": (
                "1. Diversification is USELESS in crashes - all correlations go to 1\n"
                "2. Keep cash reserves for opportunities\n"
                "3. Understand your actual risk - it's higher than models suggest\n"
                "4. Volatility changes → Correlations change → Your hedge fails you\n"
                "5. This is why portfolio allocation matters: CASH IS A POSITION"
            )
        }