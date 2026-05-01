"""
liquidity_calcs.py  -  Liquidity & Regulation Formula Engine
================================================================================
Full implementation of WQU Financial Markets M5, Lessons 1-4:

  Lesson 1: Securitization  -  mortgages, 5 Cs of credit, MBS, tranches,
                                payment waterfall, prepayment risk
  Lesson 2: Valuation Challenges  -  PD, LGD, EAD, RR, model risk,
                                     moral hazard, liar loans, Dodd-Frank
  Lesson 3: Liquidity and Credit Market  -  credit spreads, CDS pricing,
                                            ratings, bid-ask spread, fungibility
  Lesson 4: Leverage and Crisis  -  wealth effect, credit-price effect,
                                    stock-real estate correlation, DTI risk

Every function returns plain-language insights the end user can act on.
No jargon left unexplained. This is a real financial application.
"""

import numpy as np
import math
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field


# ============================================================================
# SHARED DATA MODELS
# ============================================================================

@dataclass
class MortgageApplication:
    """
    Represents a mortgage application with the 5 Cs of credit.
    Used to decide whether a borrower should be approved.
    """
    applicant_name: str
    # Capacity
    monthly_income: float
    monthly_debt_payments: float       # existing debt obligations
    # Capital
    total_assets: float
    total_liabilities: float
    # Character
    credit_score: float                # FICO: 300-850
    previous_defaults: int             # number of prior defaults
    # Collateral
    property_value: float
    loan_amount: float
    # Conditions
    loan_purpose: str                  # 'purchase', 'refinance', 'cash_out_refinance'
    loan_term_years: int               # 15 or 30 typically
    interest_rate: float               # annual rate, e.g. 0.065


@dataclass
class MBSTranche:
    """Represents a single tranche in a CDO/MBS structure."""
    name: str                          # 'Senior A', 'Mezzanine B', 'Equity C'
    par_value: float                   # face value of the tranche
    tranche_type: str                  # 'senior', 'mezzanine', 'equity'
    promised_return: float             # annual return promised to investors


# ============================================================================
# LESSON 1: SECURITIZATION
# ============================================================================

class MortgageCalculator:
    """
    A mortgage is a loan used to buy property. The bank lends you the money,
    and the property itself is the collateral. You pay it back monthly over
    15 to 30 years. Each payment contains a mix of principal (loan repayment)
    and interest (the bank's fee for lending you the money).
    """

    @staticmethod
    def monthly_payment(
        loan_amount: float,
        annual_rate: float,
        term_years: int
    ) -> float:
        """
        Monthly Mortgage Payment Formula:
        M = P × [r(1+r)^n] / [(1+r)^n - 1]

        P = loan principal
        r = monthly interest rate (annual / 12)
        n = number of monthly payments (years × 12)

        This is a fully amortizing mortgage: same payment every month,
        but the split between interest and principal changes over time.
        Early payments are mostly interest. Later payments are mostly principal.
        """
        if annual_rate == 0:
            return loan_amount / (term_years * 12)
        r = annual_rate / 12
        n = term_years * 12
        payment = loan_amount * (r * (1 + r) ** n) / ((1 + r) ** n - 1)
        return payment

    @staticmethod
    def full_amortization_schedule(
        loan_amount: float,
        annual_rate: float,
        term_years: int
    ) -> Dict[str, Any]:
        """
        Full amortization table showing every monthly payment.
        Shows exactly how the bank gets its money back, and how much
        of your early payments go to interest rather than paying down the loan.
        """
        r = annual_rate / 12
        n = term_years * 12
        payment = MortgageCalculator.monthly_payment(loan_amount, annual_rate, term_years)

        schedule = []
        balance = loan_amount
        total_interest = 0.0
        total_principal = 0.0

        for month in range(1, n + 1):
            interest_portion = balance * r
            principal_portion = payment - interest_portion
            balance -= principal_portion
            total_interest += interest_portion
            total_principal += principal_portion

            schedule.append({
                "month": month,
                "payment": round(payment, 2),
                "principal_portion": round(principal_portion, 2),
                "interest_portion": round(interest_portion, 2),
                "remaining_balance": round(max(balance, 0), 2)
            })

        first_payment = schedule[0]
        halfway = schedule[n // 2]

        return {
            "loan_amount": loan_amount,
            "annual_rate_pct": annual_rate * 100,
            "term_years": term_years,
            "monthly_payment": round(payment, 2),
            "total_paid": round(payment * n, 2),
            "total_interest_paid": round(total_interest, 2),
            "total_principal_paid": round(loan_amount, 2),
            "interest_as_pct_of_total": round(total_interest / (payment * n) * 100, 1),
            "first_payment_breakdown": first_payment,
            "halfway_payment_breakdown": halfway,
            "schedule": schedule,
            "plain_english": (
                f"You borrow ${loan_amount:,.0f} at {annual_rate*100:.2f}% for {term_years} years. "
                f"Your monthly payment is ${payment:,.2f}. "
                f"Over {term_years} years you pay a total of ${payment*n:,.2f}. "
                f"That means you pay ${total_interest:,.2f} in pure interest on top of your ${loan_amount:,.0f} loan. "
                f"In your first payment, ${first_payment['interest_portion']:,.2f} goes to the bank as interest "
                f"and only ${first_payment['principal_portion']:,.2f} actually reduces what you owe."
            )
        }

    @staticmethod
    def underwater_analysis(
        original_loan: float,
        current_balance: float,
        current_property_value: float
    ) -> Dict[str, Any]:
        """
        An 'underwater' mortgage is when you owe MORE than the house is worth.
        This is when many borrowers walk away, because why keep paying a
        $400,000 loan when the house is only worth $280,000?

        This is the exact dynamic that triggered the 2008 financial crisis.
        """
        equity = current_property_value - current_balance
        ltv_current = current_balance / current_property_value
        is_underwater = equity < 0

        walk_away_temptation = is_underwater and ltv_current > 1.10

        return {
            "original_loan": original_loan,
            "current_balance": current_balance,
            "current_property_value": current_property_value,
            "equity": round(equity, 2),
            "current_ltv_pct": round(ltv_current * 100, 2),
            "is_underwater": is_underwater,
            "walk_away_risk": walk_away_temptation,
            "plain_english": (
                f"Your home is worth ${current_property_value:,.0f} and you still owe ${current_balance:,.0f}. "
                f"Your equity (what you actually own) is ${equity:,.2f}. "
                + (
                    f"Your mortgage is UNDERWATER. You owe more than the house is worth. "
                    f"This is exactly when borrowers face the temptation to stop paying and walk away, "
                    f"because continuing to pay a ${current_balance:,.0f} loan on a ${current_property_value:,.0f} "
                    f"home makes no financial sense. The bank then has to take the house and sell it at a loss."
                    if is_underwater else
                    f"Your mortgage is healthy. You have positive equity. "
                    f"Your LTV is {ltv_current*100:.1f}% - for every $1 of house, you owe {ltv_current:.2f} cents."
                )
            )
        }


class FiveCsOfCredit:
    """
    The 5 Cs of Credit Analysis: the framework every bank uses to decide
    whether to approve a loan. Banks look at ALL five before deciding.

    Capacity  : Can the borrower actually afford the payments?
    Capital   : Does the borrower have assets and net worth as a buffer?
    Character : Has the borrower paid their debts reliably in the past?
    Collateral: What can the bank take if the borrower stops paying?
    Conditions: Is the loan purpose sensible and are economic conditions right?
    """

    @staticmethod
    def analyse_application(application: MortgageApplication) -> Dict[str, Any]:
        """
        Full 5 Cs analysis of a mortgage application.
        Returns a score and plain-language verdict on each C.
        """
        results = {}

        # ── CAPACITY ──────────────────────────────────────────────────────
        monthly_payment = MortgageCalculator.monthly_payment(
            application.loan_amount,
            application.interest_rate,
            application.loan_term_years
        )
        total_debt_payment = application.monthly_debt_payments + monthly_payment
        dti = total_debt_payment / application.monthly_income

        if dti < 0.28:
            capacity_score = "STRONG"
            capacity_note = f"DTI of {dti*100:.1f}% is well within safe limits. You have plenty of income to cover this mortgage."
        elif dti < 0.43:
            capacity_score = "ACCEPTABLE"
            capacity_note = f"DTI of {dti*100:.1f}% is manageable but leaves little financial cushion."
        else:
            capacity_score = "WEAK"
            capacity_note = f"DTI of {dti*100:.1f}% is dangerously high. Most lenders want DTI below 43%."

        results["capacity"] = {
            "monthly_income": application.monthly_income,
            "monthly_debt_payments": application.monthly_debt_payments,
            "new_mortgage_payment": round(monthly_payment, 2),
            "total_monthly_debt": round(total_debt_payment, 2),
            "dti_ratio_pct": round(dti * 100, 2),
            "score": capacity_score,
            "insight": capacity_note
        }

        # ── CAPITAL ───────────────────────────────────────────────────────
        net_worth = application.total_assets - application.total_liabilities
        down_payment = application.property_value - application.loan_amount
        down_payment_pct = down_payment / application.property_value

        if net_worth > application.loan_amount * 0.5 and down_payment_pct >= 0.20:
            capital_score = "STRONG"
            capital_note = f"Net worth of ${net_worth:,.0f} and {down_payment_pct*100:.0f}% down payment shows solid financial standing."
        elif down_payment_pct >= 0.10:
            capital_score = "ACCEPTABLE"
            capital_note = f"{down_payment_pct*100:.0f}% down payment is below the ideal 20% but workable."
        else:
            capital_score = "WEAK"
            capital_note = f"Only {down_payment_pct*100:.0f}% down. Lender has almost all the risk if property values fall."

        results["capital"] = {
            "total_assets": application.total_assets,
            "total_liabilities": application.total_liabilities,
            "net_worth": net_worth,
            "down_payment": down_payment,
            "down_payment_pct": round(down_payment_pct * 100, 1),
            "score": capital_score,
            "insight": capital_note
        }

        # ── CHARACTER ─────────────────────────────────────────────────────
        if application.credit_score >= 740 and application.previous_defaults == 0:
            character_score = "STRONG"
            character_note = f"Credit score {application.credit_score:.0f} and zero prior defaults. This borrower takes their obligations seriously."
        elif application.credit_score >= 660 and application.previous_defaults <= 1:
            character_score = "ACCEPTABLE"
            character_note = f"Credit score {application.credit_score:.0f} is in the subprime zone. History suggests some repayment issues."
        else:
            character_score = "WEAK"
            character_note = f"Credit score {application.credit_score:.0f} with {application.previous_defaults} prior default(s). High risk of repeat behaviour."

        results["character"] = {
            "credit_score": application.credit_score,
            "previous_defaults": application.previous_defaults,
            "score": character_score,
            "insight": character_note
        }

        # ── COLLATERAL ────────────────────────────────────────────────────
        ltv = application.loan_amount / application.property_value

        if ltv <= 0.80:
            collateral_score = "STRONG"
            collateral_note = f"LTV of {ltv*100:.1f}%. If you default, the bank can sell the house and recover the full loan."
        elif ltv <= 0.95:
            collateral_score = "ACCEPTABLE"
            collateral_note = f"LTV of {ltv*100:.1f}%. Moderate buffer. A 5-15% property price drop puts the bank at risk."
        else:
            collateral_score = "WEAK"
            collateral_note = f"LTV of {ltv*100:.1f}%. Almost no buffer. Any property price decline exposes the bank to losses."

        results["collateral"] = {
            "property_value": application.property_value,
            "loan_amount": application.loan_amount,
            "ltv_ratio_pct": round(ltv * 100, 2),
            "score": collateral_score,
            "insight": collateral_note
        }

        # ── CONDITIONS ────────────────────────────────────────────────────
        risky_purposes = ['cash_out_refinance']
        is_risky_purpose = application.loan_purpose in risky_purposes

        if not is_risky_purpose and application.loan_term_years <= 20:
            conditions_score = "STRONG"
            conditions_note = f"Loan purpose '{application.loan_purpose}' is sensible. Shorter term means lower total risk."
        elif not is_risky_purpose:
            conditions_score = "ACCEPTABLE"
            conditions_note = f"30-year term means the bank carries risk for a long time. A lot can go wrong in 30 years."
        else:
            conditions_score = "WEAK"
            conditions_note = f"Cash-out refinance means the borrower is pulling equity to spend. Risk is higher than a purchase loan."

        results["conditions"] = {
            "loan_purpose": application.loan_purpose,
            "loan_term_years": application.loan_term_years,
            "interest_rate_pct": application.interest_rate * 100,
            "score": conditions_score,
            "insight": conditions_note
        }

        # ── OVERALL VERDICT ───────────────────────────────────────────────
        scores = [
            results["capacity"]["score"],
            results["capital"]["score"],
            results["character"]["score"],
            results["collateral"]["score"],
            results["conditions"]["score"]
        ]
        weak_count = scores.count("WEAK")
        strong_count = scores.count("STRONG")

        if weak_count == 0 and strong_count >= 3:
            verdict = "APPROVE"
            verdict_note = "Strong application across the board. This is a creditworthy borrower."
        elif weak_count >= 2:
            verdict = "DECLINE"
            verdict_note = "Too many weak signals. This borrower is unlikely to sustain payments through economic stress."
        else:
            verdict = "CONDITIONAL"
            verdict_note = "Borderline. Lender may approve with higher rate, lower loan amount, or additional conditions."

        return {
            "applicant": application.applicant_name,
            "five_cs_analysis": results,
            "overall_verdict": verdict,
            "verdict_explanation": verdict_note
        }

    @staticmethod
    def compare_mbs_pools(
        pool_a: Dict[str, float],
        pool_b: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Compare two MBS pools using the 5 Cs framework.
        This is exactly what an analyst does before buying mortgage-backed securities.

        pool inputs: avg_dti, avg_ltv, avg_fico, pct_purchase_loans,
                     avg_term_years, avg_rate, pct_primary_residence
        """
        def score_pool(pool: Dict) -> Dict:
            scores = {}

            # Capacity: lower DTI is better
            if pool["avg_dti"] < 0.36:
                scores["capacity"] = ("STRONG", f"Average DTI {pool['avg_dti']*100:.1f}% - borrowers can afford payments")
            elif pool["avg_dti"] < 0.45:
                scores["capacity"] = ("MODERATE", f"Average DTI {pool['avg_dti']*100:.1f}% - some stress risk")
            else:
                scores["capacity"] = ("WEAK", f"Average DTI {pool['avg_dti']*100:.1f}% - borrowers stretched thin")

            # Character: higher FICO is better
            if pool["avg_fico"] >= 720:
                scores["character"] = ("STRONG", f"Average FICO {pool['avg_fico']:.0f} - reliable payment history")
            elif pool["avg_fico"] >= 660:
                scores["character"] = ("MODERATE", f"Average FICO {pool['avg_fico']:.0f} - subprime territory, higher default risk")
            else:
                scores["character"] = ("WEAK", f"Average FICO {pool['avg_fico']:.0f} - very high default probability")

            # Collateral: lower LTV means more borrower skin in the game
            if pool["avg_ltv"] <= 0.80:
                scores["collateral"] = ("STRONG", f"Average LTV {pool['avg_ltv']*100:.1f}% - good cushion before losses")
            elif pool["avg_ltv"] <= 0.90:
                scores["collateral"] = ("MODERATE", f"Average LTV {pool['avg_ltv']*100:.1f}% - thin cushion")
            else:
                scores["collateral"] = ("WEAK", f"Average LTV {pool['avg_ltv']*100:.1f}% - almost no down payment buffer")

            # Conditions: purchase loans on primary residences are safer
            if pool["pct_purchase_loans"] >= 0.70 and pool.get("pct_primary_residence", 0.9) >= 0.85:
                scores["conditions"] = ("STRONG", "Mostly purchase loans on primary residences - strong payment motivation")
            elif pool["pct_purchase_loans"] >= 0.40:
                scores["conditions"] = ("MODERATE", "Mixed purposes - some investor/speculator loans increase default risk")
            else:
                scores["conditions"] = ("WEAK", "Dominated by refinances and investor loans - higher walk-away risk")

            return scores

        scores_a = score_pool(pool_a)
        scores_b = score_pool(pool_b)

        def count_strong(scores):
            return sum(1 for v in scores.values() if v[0] == "STRONG")

        winner = "Pool A" if count_strong(scores_a) >= count_strong(scores_b) else "Pool B"

        return {
            "pool_a_scores": scores_a,
            "pool_b_scores": scores_b,
            "preferred_pool": winner,
            "plain_english": (
                f"When comparing MBS pools, you prefer lower DTI (borrowers can afford payments), "
                f"higher FICO (borrowers pay back reliably), lower LTV (more down payment buffer), "
                f"and more purchase loans on primary residences (borrowers have strong reason not to walk away). "
                f"Based on these factors, {winner} is the stronger investment."
            )
        }


class SecuritizationEngine:
    """
    Securitization turns thousands of individual mortgages (each illiquid and
    concentrated) into tradeable bonds (liquid and diversified).

    The investment bank buys mortgages from retail banks, bundles them into
    a Special Purpose Vehicle (SPV), then sells bonds backed by those
    mortgage payments to investors around the world.

    The SPV is a separate legal entity so that if the bank goes bankrupt,
    the mortgage bonds are not affected.
    """

    @staticmethod
    def mbs_pool_analysis(
        mortgages: List[Dict[str, float]]
    ) -> Dict[str, Any]:
        """
        Analyse a pool of mortgages that would back an MBS.
        Each mortgage dict has: loan_amount, rate, term_years, ltv, dti, fico
        """
        total_pool = sum(m["loan_amount"] for m in mortgages)
        avg_rate = np.mean([m["rate"] for m in mortgages])
        avg_ltv = np.mean([m["ltv"] for m in mortgages])
        avg_dti = np.mean([m["dti"] for m in mortgages])
        avg_fico = np.mean([m["fico"] for m in mortgages])

        monthly_cashflow = sum(
            MortgageCalculator.monthly_payment(m["loan_amount"], m["rate"], m["term_years"])
            for m in mortgages
        )

        concentration_risk_single = (max(m["loan_amount"] for m in mortgages) / total_pool) * 100

        return {
            "pool_size_usd": round(total_pool, 2),
            "number_of_mortgages": len(mortgages),
            "monthly_cashflow": round(monthly_cashflow, 2),
            "weighted_avg_rate_pct": round(avg_rate * 100, 3),
            "average_ltv_pct": round(avg_ltv * 100, 2),
            "average_dti_pct": round(avg_dti * 100, 2),
            "average_fico": round(avg_fico, 0),
            "largest_single_loan_pct": round(concentration_risk_single, 2),
            "concentration_risk_eliminated": concentration_risk_single < 5,
            "plain_english": (
                f"This pool contains {len(mortgages)} mortgages worth ${total_pool:,.0f} in total. "
                f"The pool generates ${monthly_cashflow:,.2f}/month in cash payments. "
                f"The largest single mortgage is {concentration_risk_single:.1f}% of the pool. "
                f"{'Concentration risk is well diversified.' if concentration_risk_single < 5 else 'The pool is concentrated in a few large loans - higher risk.'} "
                f"Average FICO of {avg_fico:.0f} and average LTV of {avg_ltv*100:.1f}% "
                f"{'indicate a quality pool.' if avg_fico > 700 and avg_ltv < 0.85 else 'suggest elevated credit risk.'}"
            )
        }

    @staticmethod
    def tranche_waterfall(
        tranches: List[MBSTranche],
        default_amount: float
    ) -> Dict[str, Any]:
        """
        Payment Waterfall: When borrowers default, losses hit tranches
        from the bottom up. Equity tranche absorbs losses first, then
        mezzanine, then senior. This protects the senior investors.

        Think of it like a building: the ground floor floods first.
        Senior investors are on the top floor.
        """
        total_pool = sum(t.par_value for t in tranches)

        # Sort by risk (equity first, mezzanine second, senior last)
        risk_order = {"equity": 0, "mezzanine": 1, "senior": 2}
        sorted_tranches = sorted(tranches, key=lambda t: risk_order.get(t.tranche_type, 1))

        remaining_loss = default_amount
        results = []

        for tranche in sorted_tranches:
            loss_absorbed = min(remaining_loss, tranche.par_value)
            remaining_loss = max(0, remaining_loss - loss_absorbed)
            loss_pct = (loss_absorbed / tranche.par_value * 100) if tranche.par_value > 0 else 0
            surviving_value = tranche.par_value - loss_absorbed
            wiped_out = surviving_value <= 0

            results.append({
                "tranche_name": tranche.name,
                "tranche_type": tranche.tranche_type,
                "par_value": tranche.par_value,
                "loss_absorbed": round(loss_absorbed, 2),
                "loss_pct_of_tranche": round(loss_pct, 2),
                "surviving_value": round(surviving_value, 2),
                "wiped_out": wiped_out,
                "promised_return_pct": tranche.promised_return * 100,
                "status": "WIPED OUT" if wiped_out else (
                    "PARTIALLY HIT" if loss_absorbed > 0 else "FULLY PROTECTED"
                )
            })

        default_rate = default_amount / total_pool * 100

        return {
            "total_pool_value": total_pool,
            "total_defaults": default_amount,
            "default_rate_pct": round(default_rate, 2),
            "tranche_outcomes": results,
            "plain_english": (
                f"The pool suffered ${default_amount:,.0f} in defaults ({default_rate:.1f}% of the total pool). "
                f"Losses hit the riskiest tranches first. "
                f"{'The senior tranche was fully protected.' if results[-1]['status'] == 'FULLY PROTECTED' else 'Losses were so severe that even the senior tranche was hit.'} "
                f"Equity investors accept the highest risk in exchange for the highest return. "
                f"Senior investors get the lowest return but are last in line to suffer losses."
            )
        }

    @staticmethod
    def prepayment_risk_analysis(
        loan_amount: float,
        original_rate: float,
        current_market_rate: float,
        remaining_term_years: int
    ) -> Dict[str, Any]:
        """
        Prepayment Risk: When interest rates fall, borrowers refinance their
        mortgages. They pay back the old loan early. Investors get their
        money back sooner than expected, but now they must reinvest at
        lower rates. Getting your money back early sounds good - but
        if rates have fallen, you cannot earn the same return again.
        """
        original_payment = MortgageCalculator.monthly_payment(
            loan_amount, original_rate, remaining_term_years
        )
        new_payment = MortgageCalculator.monthly_payment(
            loan_amount, current_market_rate, remaining_term_years
        )

        borrower_monthly_saving = original_payment - new_payment
        rate_drop = original_rate - current_market_rate
        refinance_incentive = rate_drop > 0.005  # More than 0.5% drop makes refinancing worthwhile

        # Reinvestment risk for MBS investor
        investor_income_loss_monthly = original_payment - new_payment
        investor_income_loss_annual = investor_income_loss_monthly * 12

        return {
            "original_rate_pct": original_rate * 100,
            "current_market_rate_pct": current_market_rate * 100,
            "rate_drop_bps": round(rate_drop * 10000, 0),
            "original_monthly_payment": round(original_payment, 2),
            "new_monthly_payment_if_refinanced": round(new_payment, 2),
            "borrower_monthly_saving": round(borrower_monthly_saving, 2),
            "refinance_incentive": refinance_incentive,
            "investor_monthly_income_loss": round(investor_income_loss_monthly, 2),
            "investor_annual_income_loss": round(investor_income_loss_annual, 2),
            "plain_english": (
                f"Rates have dropped from {original_rate*100:.2f}% to {current_market_rate*100:.2f}%. "
                f"The borrower saves ${borrower_monthly_saving:,.2f}/month by refinancing. "
                f"{'The rate drop is large enough that most borrowers WILL refinance.' if refinance_incentive else 'The rate drop is too small to trigger mass refinancing.'} "
                f"If they do refinance, the MBS investor loses ${investor_income_loss_monthly:,.2f}/month in income "
                f"and must reinvest the returned principal at the lower rate of {current_market_rate*100:.2f}%. "
                f"This is prepayment risk: getting your money back early when you do not want it back."
            )
        }


# ============================================================================
# LESSON 2: VALUATION CHALLENGES - PD, LGD, EAD, RR, MODEL RISK
# ============================================================================

class CreditRiskMetrics:
    """
    The toolkit for measuring exactly HOW MUCH you might lose on a loan.

    PD  (Probability of Default) : What is the chance the borrower stops paying?
    EAD (Exposure at Default)    : How much is still owed when they stop paying?
    LGD (Loss Given Default)     : Of the amount owed, how much is actually lost?
    RR  (Recovery Rate)          : Of the amount owed, how much is recovered?
    EL  (Expected Loss)          : PD x EAD x LGD - the average loss you should budget for
    """

    @staticmethod
    def calculate_lgd(
        ead: float,
        recovery_rate: float,
        collateral_value: Optional[float] = None,
        outstanding_debt: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Loss Given Default: how much of the loan you actually lose when a borrower defaults.

        Formula 1 (using Recovery Rate):
            LGD = EAD × (1 - RR)

        Formula 2 (using collateral sale proceeds):
            LGD (as %) = 1 - (Potential Sale Proceeds / Outstanding Debt)

        A $400,000 loan with 50% recovery rate = $200,000 loss.
        With collateral sold for $190,000 on $320,000 outstanding = 40.6% LGD.
        """
        lgd_dollar = ead * (1 - recovery_rate)

        lgd_collateral_pct = None
        lgd_collateral_note = ""
        if collateral_value is not None and outstanding_debt is not None:
            lgd_collateral_pct = 1 - (collateral_value / outstanding_debt)
            lgd_collateral_note = (
                f"With collateral: LGD = 1 - ({collateral_value:,.0f}/{outstanding_debt:,.0f}) "
                f"= {lgd_collateral_pct*100:.2f}%"
            )

        return {
            "exposure_at_default": ead,
            "recovery_rate_pct": recovery_rate * 100,
            "lgd_dollar_amount": round(lgd_dollar, 2),
            "lgd_pct_of_ead": round((1 - recovery_rate) * 100, 2),
            "lgd_with_collateral_pct": round(lgd_collateral_pct * 100, 2) if lgd_collateral_pct is not None else None,
            "collateral_note": lgd_collateral_note,
            "plain_english": (
                f"The borrower still owes ${ead:,.0f}. "
                f"Based on historical data, you can recover {recovery_rate*100:.0f}% of what is owed. "
                f"So you will lose ${lgd_dollar:,.2f} - that is your Loss Given Default. "
                + (lgd_collateral_note if lgd_collateral_note else "")
            )
        }

    @staticmethod
    def calculate_expected_loss(
        pd: float,
        ead: float,
        lgd_pct: float
    ) -> Dict[str, Any]:
        """
        Expected Loss: the statistically average loss you should set aside
        as a reserve for this loan. Banks use this to set their loan loss provisions.

        Expected Loss = PD × EAD × LGD

        This is not the worst case. It is the long-run average.
        Think of it as the cost of lending, built into the interest rate.
        """
        el = pd * ead * lgd_pct
        lgd_dollar = ead * lgd_pct

        return {
            "probability_of_default_pct": pd * 100,
            "exposure_at_default": ead,
            "lgd_pct": lgd_pct * 100,
            "lgd_dollar": round(lgd_dollar, 2),
            "expected_loss": round(el, 2),
            "expected_loss_as_pct_of_ead": round((el / ead) * 100, 4),
            "plain_english": (
                f"PD × EAD × LGD = {pd*100:.1f}% × ${ead:,.0f} × {lgd_pct*100:.1f}% = ${el:,.2f}. "
                f"On average, for every loan like this, you expect to lose ${el:,.2f}. "
                f"This is not a prediction - it is the long-run average. "
                f"A bank with 10,000 such loans should budget ${el*10000:,.0f} in losses per year."
            )
        }

    @staticmethod
    def subprime_risk_flags(
        fico_score: float,
        dti_ratio: float,
        loan_doc_type: str,  # 'full_doc', 'stated_income', 'no_doc', 'ninja'
        is_primary_residence: bool,
        days_late_12_months: int
    ) -> Dict[str, Any]:
        """
        Identifies the specific risk signals that defined subprime borrowers
        before the 2008 crisis. These are the exact characteristics from the
        Ashcraft & Schuermann research on what made those mortgages toxic.

        NINJA = No Income, No Job, No Assets - the riskiest category.
        These were the 'liar loans' that contributed to the financial crisis.
        """
        flags = []
        risk_score = 0

        if fico_score <= 660:
            flags.append(f"Low FICO score ({fico_score:.0f}) - subprime borrower. High default probability.")
            risk_score += 3
        elif fico_score <= 720:
            flags.append(f"Below-average FICO score ({fico_score:.0f}) - moderate default risk.")
            risk_score += 1

        if dti_ratio >= 0.50:
            flags.append(f"DTI of {dti_ratio*100:.0f}% exceeds 50% - borrower has limited capacity to absorb income shocks.")
            risk_score += 3
        elif dti_ratio >= 0.43:
            flags.append(f"DTI of {dti_ratio*100:.0f}% is above conventional safe limit of 43%.")
            risk_score += 2

        doc_risk = {
            'full_doc': (0, "Full documentation provided. Lender can verify income and assets."),
            'stated_income': (1, "Stated income only (SIVA). Borrower's income is not verified - 'liar loan' risk."),
            'no_doc': (2, "No documentation (NINA). No income or asset verification. Extremely high fraud risk."),
            'ninja': (3, "NINJA loan: No Income, No Job, No Assets. Maximum moral hazard. Lender is flying blind.")
        }
        doc_risk_score, doc_note = doc_risk.get(loan_doc_type, (1, "Unknown documentation type."))
        flags.append(doc_note)
        risk_score += doc_risk_score

        if not is_primary_residence:
            flags.append("Investment or second home. Borrower is more likely to walk away if prices fall.")
            risk_score += 2

        if days_late_12_months >= 60:
            flags.append(f"{days_late_12_months} days late in last 12 months. Pattern of not paying on time.")
            risk_score += 3
        elif days_late_12_months >= 30:
            flags.append(f"{days_late_12_months} days late in last 12 months. Some payment discipline concerns.")
            risk_score += 1

        if risk_score >= 8:
            overall = "TOXIC - This is a subprime loan with multiple crisis-era red flags."
        elif risk_score >= 5:
            overall = "HIGH RISK - Multiple warning signs. Higher interest rate required to compensate."
        elif risk_score >= 3:
            overall = "MODERATE RISK - Some concerns. Monitor closely."
        else:
            overall = "STANDARD RISK - No major red flags."

        return {
            "fico_score": fico_score,
            "dti_ratio_pct": dti_ratio * 100,
            "documentation_type": loan_doc_type,
            "primary_residence": is_primary_residence,
            "risk_flags": flags,
            "risk_score": risk_score,
            "overall_risk": overall,
            "moral_hazard_present": loan_doc_type in ['no_doc', 'ninja'],
            "plain_english": (
                f"Risk score: {risk_score}/11. Overall assessment: {overall} "
                f"The 2008 crisis was built on thousands of loans exactly like this one. "
                f"When FICO scores are low, DTI is high, and income is not verified, "
                f"the borrower has both low capacity to pay AND low motivation to pay (moral hazard)."
            )
        }


# ============================================================================
# LESSON 3: CREDIT MARKET - CREDIT SPREADS, CDS, LIQUIDITY
# ============================================================================

class CreditSpreadCalculator:
    """
    The credit spread is the extra interest rate a risky bond must pay
    above the risk-free rate to attract investors.

    A US Treasury bond is risk-free. If it yields 4%, a corporate bond
    from a shaky company might yield 7%. The credit spread is 3%.
    That 3% is the market's price for taking on the default risk.

    Formula relationships:
        CS = Bond Yield - Risk-Free Rate
        PD = CS / (1 - RR)
        CS = PD × (1 - RR)
    """

    @staticmethod
    def calculate_credit_spread(
        bond_yield: float,
        risk_free_rate: float
    ) -> Dict[str, Any]:
        """
        Credit Spread = Bond Yield - Risk-Free Rate

        If the bond yields 7% and risk-free is 4%, the spread is 3% (300 basis points).
        The higher the spread, the riskier the market thinks the bond is.
        """
        cs = bond_yield - risk_free_rate
        cs_bps = cs * 10000

        if cs_bps < 50:
            risk_label = "Near risk-free. Investment grade, very low default risk."
        elif cs_bps < 150:
            risk_label = "Investment grade. Low but non-zero default risk."
        elif cs_bps < 350:
            risk_label = "High yield / junk bond territory. Meaningful default risk."
        elif cs_bps < 700:
            risk_label = "Distressed bond. Market expects significant chance of default."
        else:
            risk_label = "Deep distress. Market is pricing in likely default."

        return {
            "bond_yield_pct": bond_yield * 100,
            "risk_free_rate_pct": risk_free_rate * 100,
            "credit_spread_pct": round(cs * 100, 4),
            "credit_spread_bps": round(cs_bps, 1),
            "risk_interpretation": risk_label,
            "plain_english": (
                f"The bond yields {bond_yield*100:.2f}% and the safe government bond yields {risk_free_rate*100:.2f}%. "
                f"The credit spread is {cs*100:.2f}% ({cs_bps:.0f} basis points). "
                f"That extra yield is what investors demand for taking on default risk. "
                f"Assessment: {risk_label}"
            )
        }

    @staticmethod
    def implied_probability_of_default(
        credit_spread: float,
        recovery_rate: float
    ) -> Dict[str, Any]:
        """
        Implied PD = Credit Spread / (1 - Recovery Rate)

        The market is implying a probability of default based on the spread it demands.
        If the spread is 4% and the recovery rate is 75%, implied PD = 16%.

        WARNING: This formula breaks down when RR approaches 1 (100%).
        It only works 'locally' - do not extrapolate to extreme values.
        """
        if recovery_rate >= 1.0:
            raise ValueError("Recovery rate must be less than 100%")

        pd = credit_spread / (1 - recovery_rate)

        if pd > 1.0:
            return {
                "error": (
                    f"Calculated PD = {pd:.2f} = {pd*100:.0f}%, which exceeds 100%. "
                    f"This means your inputs are inconsistent. "
                    f"With a recovery rate of {recovery_rate*100:.0f}% and a spread of {credit_spread*100:.2f}%, "
                    f"the formula breaks down. In reality, a very high recovery rate means the credit spread "
                    f"should also be very low. You cannot have a large spread and near-perfect recovery simultaneously."
                )
            }

        return {
            "credit_spread_pct": credit_spread * 100,
            "recovery_rate_pct": recovery_rate * 100,
            "implied_pd_pct": round(pd * 100, 4),
            "plain_english": (
                f"With a credit spread of {credit_spread*100:.2f}% and expected recovery of {recovery_rate*100:.0f}%, "
                f"the market is implying a {pd*100:.2f}% probability of default. "
                f"This means: for every 100 bonds like this, the market expects about {pd*100:.1f} to default. "
                f"If YOU think the true default probability is lower, this bond is undervalued - it could be a buy."
            )
        }

    @staticmethod
    def required_credit_spread(
        probability_of_default: float,
        recovery_rate: float
    ) -> Dict[str, Any]:
        """
        If you believe the PD is X and recovery is Y, what credit spread
        should you demand before lending money?

        CS = PD × (1 - RR)

        Used when you are the lender setting the interest rate.
        """
        cs = probability_of_default * (1 - recovery_rate)
        required_yield_example = cs + 0.04  # assuming 4% risk-free rate

        return {
            "your_assumed_pd_pct": probability_of_default * 100,
            "your_assumed_rr_pct": recovery_rate * 100,
            "required_credit_spread_pct": round(cs * 100, 4),
            "required_credit_spread_bps": round(cs * 10000, 1),
            "example_required_yield_at_4pct_rfr": round(required_yield_example * 100, 4),
            "plain_english": (
                f"If you believe the borrower has a {probability_of_default*100:.1f}% chance of default "
                f"and you can recover {recovery_rate*100:.0f}% if they do, "
                f"you must demand a credit spread of at least {cs*100:.2f}% ({cs*10000:.0f} basis points) "
                f"above the risk-free rate. At a 4% risk-free rate, you need a yield of at least "
                f"{required_yield_example*100:.2f}% to be fairly compensated for the risk."
            )
        }

    @staticmethod
    def rating_to_pd_and_spread(rating: str) -> Dict[str, Any]:
        """
        Maps credit ratings to their approximate probability of default
        and typical credit spread. Based on academic and market data.

        AAA = almost no risk. D = already in default.
        Investment grade = BBB and above.
        High yield / junk = BB and below (but higher returns to compensate).
        """
        rating_table = {
            "AAA": {"pd": 0.0007, "typical_spread_bps": 10, "grade": "Investment Grade"},
            "AA":  {"pd": 0.0051, "typical_spread_bps": 20, "grade": "Investment Grade"},
            "A+":  {"pd": 0.0060, "typical_spread_bps": 35, "grade": "Investment Grade"},
            "A":   {"pd": 0.0066, "typical_spread_bps": 50, "grade": "Investment Grade"},
            "A-":  {"pd": 0.0250, "typical_spread_bps": 70, "grade": "Investment Grade"},
            "BBB": {"pd": 0.0754, "typical_spread_bps": 100, "grade": "Investment Grade"},
            "BB+": {"pd": 0.1663, "typical_spread_bps": 150, "grade": "High Yield"},
            "BB":  {"pd": 0.1663, "typical_spread_bps": 185, "grade": "High Yield"},
            "BB-": {"pd": 0.1663, "typical_spread_bps": 200, "grade": "High Yield"},
            "B+":  {"pd": 0.2500, "typical_spread_bps": 280, "grade": "High Yield"},
            "B":   {"pd": 0.3680, "typical_spread_bps": 350, "grade": "High Yield"},
            "B-":  {"pd": 0.4500, "typical_spread_bps": 420, "grade": "High Yield"},
            "CCC": {"pd": 0.5901, "typical_spread_bps": 700, "grade": "Distressed"},
            "CC":  {"pd": 0.7000, "typical_spread_bps": 1000, "grade": "Distressed"},
            "C":   {"pd": 0.8000, "typical_spread_bps": 1500, "grade": "Distressed"},
            "D":   {"pd": 1.0000, "typical_spread_bps": 3000, "grade": "Default"}
        }

        rating_upper = rating.upper()
        if rating_upper not in rating_table:
            return {"error": f"Unknown rating '{rating}'. Use AAA, AA, A, BBB, BB, B, CCC, CC, C, or D."}

        data = rating_table[rating_upper]

        return {
            "rating": rating_upper,
            "grade": data["grade"],
            "probability_of_default_pct": data["pd"] * 100,
            "typical_credit_spread_bps": data["typical_spread_bps"],
            "typical_credit_spread_pct": data["typical_spread_bps"] / 100,
            "plain_english": (
                f"A {rating_upper} rated bond ({data['grade']}) has a {data['pd']*100:.2f}% probability of default. "
                f"Investors typically demand a credit spread of {data['typical_spread_bps']} basis points "
                f"({data['typical_spread_bps']/100:.2f}%) above the risk-free rate. "
                + ("This is considered a safe, investment-grade bond." if data["grade"] == "Investment Grade"
                   else "This is a junk bond. Higher risk but higher return to compensate."
                   if data["grade"] == "High Yield" else "This bond is in severe distress or already defaulted.")
            )
        }


class CDSPricer:
    """
    A Credit Default Swap (CDS) is like insurance on a bond.

    You pay a regular premium (the CDS spread). If the bond defaults,
    the CDS seller pays you the full face value. This transfers the
    credit risk from you to the CDS seller.

    KEY DIFFERENCE FROM INSURANCE: You do NOT need to own the bond
    to buy CDS protection on it. You can use CDS to speculate on
    whether a company will default - even if you have no exposure to it.
    This is like buying fire insurance on your neighbour's house.
    """

    @staticmethod
    def cds_breakeven_analysis(
        notional: float,
        cds_spread_bps: float,
        probability_of_default: float,
        recovery_rate: float,
        years: int = 5
    ) -> Dict[str, Any]:
        """
        Is the CDS fairly priced? Compare the premium you pay to
        the expected payout you receive.

        Fair CDS spread ≈ PD × (1 - RR) per year
        If market spread > fair spread, protection is expensive.
        If market spread < fair spread, protection is cheap (potential trade).
        """
        annual_premium = notional * (cds_spread_bps / 10000)
        total_premium_paid = annual_premium * years

        fair_spread_bps = probability_of_default * (1 - recovery_rate) * 10000
        expected_payout = notional * probability_of_default * (1 - recovery_rate)

        is_overpriced = cds_spread_bps > fair_spread_bps * 1.1
        is_underpriced = cds_spread_bps < fair_spread_bps * 0.9

        return {
            "notional": notional,
            "market_cds_spread_bps": cds_spread_bps,
            "annual_premium_paid": round(annual_premium, 2),
            "total_premium_over_term": round(total_premium_paid, 2),
            "fair_spread_bps": round(fair_spread_bps, 1),
            "expected_payout_if_default": round(expected_payout, 2),
            "payout_if_default_occurs": round(notional * (1 - recovery_rate), 2),
            "pricing_assessment": (
                "EXPENSIVE: Market is pricing in more risk than your model suggests. "
                "You may be overpaying for protection." if is_overpriced
                else "CHEAP: Market spread is below your estimated fair value. "
                "This is a potential opportunity to buy protection cheaply." if is_underpriced
                else "FAIRLY PRICED: Market spread aligns with your PD estimate."
            ),
            "plain_english": (
                f"You pay ${annual_premium:,.2f}/year for ${notional:,.0f} of CDS protection. "
                f"Over {years} years, that is ${total_premium_paid:,.2f} in premiums. "
                f"If the company defaults, you receive ${notional*(1-recovery_rate):,.2f}. "
                f"Based on your PD estimate of {probability_of_default*100:.1f}%, "
                f"the fair spread should be {fair_spread_bps:.0f} bps. "
                f"The market charges {cds_spread_bps:.0f} bps. "
                f"That means the protection is "
                f"{'overpriced' if is_overpriced else ('underpriced - potential buy' if is_underpriced else 'fairly priced')}."
            )
        }


class LiquidityMetrics:
    """
    Liquidity measures how quickly and cheaply you can sell an asset.

    A liquid asset: you can sell it immediately at close to its real value.
    An illiquid asset: you either cannot sell it quickly, or you must
    accept a large discount to do so.

    Liquidity is not binary. It is a spectrum that changes over time,
    with market conditions, with position size, and with how much
    time you have to sell.
    """

    @staticmethod
    def bid_ask_spread_analysis(
        asset_name: str,
        ask_price: float,
        bid_price: float,
        position_size: float
    ) -> Dict[str, Any]:
        """
        Bid-Ask Spread: the difference between what you can sell at (bid)
        and what you can buy at (ask). The wider the spread, the more
        illiquid the asset.

        Immediate cost of selling = (Ask - Bid) / 2 × number of units
        """
        spread = ask_price - bid_price
        mid_price = (ask_price + bid_price) / 2
        spread_pct = spread / mid_price * 100
        units = position_size / ask_price
        immediate_liquidity_cost = spread / 2 * units

        if spread_pct < 0.1:
            liquidity_label = "HIGHLY LIQUID - Blue-chip stock or major government bond"
        elif spread_pct < 1.0:
            liquidity_label = "LIQUID - Normal corporate bond or exchange-traded security"
        elif spread_pct < 5.0:
            liquidity_label = "MODERATELY ILLIQUID - Less-traded security or small-cap stock"
        elif spread_pct < 20.0:
            liquidity_label = "ILLIQUID - Physical asset like a collectible or private loan"
        else:
            liquidity_label = "HIGHLY ILLIQUID - Real estate or unique asset"

        return {
            "asset": asset_name,
            "ask_price": ask_price,
            "bid_price": bid_price,
            "mid_price": round(mid_price, 4),
            "bid_ask_spread": round(spread, 4),
            "bid_ask_spread_pct": round(spread_pct, 4),
            "position_value": round(position_size, 2),
            "immediate_selling_cost": round(immediate_liquidity_cost, 2),
            "liquidity_classification": liquidity_label,
            "plain_english": (
                f"{asset_name}: Ask = ${ask_price:.4f}, Bid = ${bid_price:.4f}. "
                f"The spread is {spread_pct:.2f}% of the mid price. "
                f"If you sell your ${position_size:,.2f} position right now, "
                f"you immediately lose ${immediate_liquidity_cost:,.2f} to the spread. "
                f"Classification: {liquidity_label}."
            )
        }

    @staticmethod
    def amihud_illiquidity_ratio(
        daily_returns: List[float],
        daily_volumes_usd: List[float]
    ) -> Dict[str, Any]:
        """
        Amihud Illiquidity Ratio: measures how much the price moves
        per dollar of trading volume. Higher ratio = more illiquid.

        Amihud = Average(|Daily Return| / Daily Volume in $)

        A liquid stock barely moves per dollar traded.
        An illiquid stock moves a lot even on small trades.
        """
        if len(daily_returns) != len(daily_volumes_usd):
            raise ValueError("Returns and volumes must have the same length")

        ratios = [abs(r) / v for r, v in zip(daily_returns, daily_volumes_usd) if v > 0]
        amihud = np.mean(ratios)
        amihud_scaled = amihud * 1e6  # Scale for readability

        return {
            "observations": len(daily_returns),
            "amihud_ratio": amihud,
            "amihud_scaled_per_million": round(amihud_scaled, 6),
            "avg_daily_volume_usd": round(np.mean(daily_volumes_usd), 2),
            "avg_abs_daily_return_pct": round(np.mean([abs(r) for r in daily_returns]) * 100, 4),
            "plain_english": (
                f"Over {len(daily_returns)} trading days, the asset moved an average of "
                f"{np.mean([abs(r) for r in daily_returns])*100:.2f}% per day. "
                f"Average daily volume was ${np.mean(daily_volumes_usd):,.0f}. "
                f"Amihud ratio: {amihud_scaled:.4f} (per $1M traded). "
                f"{'Low: Asset is liquid - trades happen without moving the price much.' if amihud_scaled < 1 else 'High: Asset is illiquid - even moderate trading moves the price significantly.'}"
            )
        }

    @staticmethod
    def fungibility_assessment(asset_type: str) -> Dict[str, Any]:
        """
        Fungibility: whether one unit of an asset is interchangeable
        with another unit of the same type.

        Stocks are fungible: one Apple share is identical to any other Apple share.
        Houses are NOT fungible: no two houses are exactly the same.
        This matters for liquidity - non-fungible assets are harder to trade.
        """
        assessments = {
            "stock": {
                "fungible": True,
                "liquidity": "HIGH",
                "note": "One share is identical to every other share of the same class. Easy to trade."
            },
            "government_bond": {
                "fungible": True,
                "liquidity": "HIGH",
                "note": "Standardised instrument. A $1,000 Treasury bond is the same as any other of the same series."
            },
            "corporate_bond": {
                "fungible": True,
                "liquidity": "MODERATE",
                "note": "Standardised but fewer buyers. Spread can widen significantly in stress."
            },
            "mbs": {
                "fungible": False,
                "liquidity": "MODERATE",
                "note": "Each MBS pool has different underlying mortgages. Requires analysis before trading."
            },
            "house": {
                "fungible": False,
                "liquidity": "LOW",
                "note": "No two houses are identical. Location, condition, views - all unique. Slow to sell."
            },
            "watch": {
                "fungible": False,
                "liquidity": "LOW",
                "note": "Even same make/model watches differ in condition, service history, scratches."
            },
            "gold": {
                "fungible": True,
                "liquidity": "HIGH",
                "note": "One troy ounce of gold is exactly the same as another troy ounce. Globally tradeable."
            },
            "private_equity": {
                "fungible": False,
                "liquidity": "VERY LOW",
                "note": "Unique stakes in private companies. No public market. Can take years to exit."
            }
        }

        asset_lower = asset_type.lower().replace(" ", "_")
        data = assessments.get(asset_lower, {
            "fungible": None,
            "liquidity": "UNKNOWN",
            "note": f"Asset type '{asset_type}' not in database. Generally, standardised instruments are more liquid."
        })

        return {
            "asset_type": asset_type,
            "is_fungible": data["fungible"],
            "liquidity_level": data["liquidity"],
            "explanation": data["note"],
            "plain_english": (
                f"{asset_type}: {'Fungible' if data['fungible'] else 'Not fungible'}. "
                f"Liquidity: {data['liquidity']}. {data['note']}"
            )
        }


# ============================================================================
# LESSON 4: LEVERAGE AND CRISIS - WEALTH EFFECT, CREDIT-PRICE EFFECT
# ============================================================================

class WealthEffectAnalyser:
    """
    The Wealth Effect: when people feel richer (because their house or
    stock portfolio went up), they spend more. This creates a link
    between the stock market and the real estate market.

    When stocks rise, people feel wealthier and buy more real estate.
    When real estate rises, people feel wealthier and invest more in stocks.
    This feedback loop can create bubbles - and their eventual collapse.

    The Credit-Price Effect: rising asset prices let companies use those
    assets as collateral to borrow more money. More borrowing drives more
    investment, which boosts stock prices further.
    """

    @staticmethod
    def wealth_effect_analysis(
        initial_home_value: float,
        new_home_value: float,
        initial_stock_portfolio: float,
        new_stock_portfolio: float,
        owns_multiple_properties: bool = False
    ) -> Dict[str, Any]:
        """
        Calculates the perceived vs actual wealth change from rising asset prices.
        Shows the psychological vs real component of wealth effects.
        """
        home_gain = new_home_value - initial_home_value
        stock_gain = new_stock_portfolio - initial_stock_portfolio
        total_perceived_gain = home_gain + stock_gain

        # If you only own one home, rising home prices do not make you richer
        # because you still need somewhere to live
        actual_home_gain = home_gain if owns_multiple_properties else 0
        actual_total_gain = actual_home_gain + stock_gain

        perceived_wealth_effect = total_perceived_gain > 0
        actual_wealth_effect = actual_total_gain > 0

        return {
            "home_value_change": round(home_gain, 2),
            "stock_portfolio_change": round(stock_gain, 2),
            "total_perceived_gain": round(total_perceived_gain, 2),
            "actual_gain_if_primary_residence": round(actual_total_gain, 2),
            "psychological_wealth_effect": perceived_wealth_effect,
            "actual_wealth_effect": actual_wealth_effect,
            "illusion_gap": round(total_perceived_gain - actual_total_gain, 2),
            "plain_english": (
                f"Your home went up ${home_gain:,.0f} and your stocks went up ${stock_gain:,.0f}. "
                f"You feel ${total_perceived_gain:,.0f} richer. "
                + (
                    "But your home is your only home. If you sell it, you must buy another that "
                    "has also risen in price. The ${home_gain:,.0f} gain is largely an illusion. "
                    f"Your actual new wealth is ${actual_total_gain:,.0f} (stocks only). "
                    if not owns_multiple_properties else
                    f"Since you own multiple properties, the home gain of ${home_gain:,.0f} is real - "
                    f"you could sell investment properties and cash out. Total real wealth gain: ${actual_total_gain:,.0f}."
                ) +
                f" The 2008 crisis was partly caused by homeowners spending based on paper wealth "
                f"that disappeared when prices fell."
            )
        }

    @staticmethod
    def credit_price_effect(
        company_a_real_estate_value: float,
        company_b_real_estate_value: float,
        interest_rate: float,
        property_value_change_pct: float,
        borrowing_multiple: float = 0.70
    ) -> Dict[str, Any]:
        """
        Credit-Price Effect: Companies with real estate assets can borrow
        more when property values rise, because lenders accept that
        collateral at a higher value.

        This is one mechanism linking real estate and stock markets:
        real estate-rich companies benefit more from rising property prices
        because they can borrow more cheaply to fund growth.
        """
        new_property_a = company_a_real_estate_value * (1 + property_value_change_pct)
        new_property_b = company_b_real_estate_value * (1 + property_value_change_pct)

        old_borrow_a = company_a_real_estate_value * borrowing_multiple
        old_borrow_b = company_b_real_estate_value * borrowing_multiple
        new_borrow_a = new_property_a * borrowing_multiple
        new_borrow_b = new_property_b * borrowing_multiple

        additional_capacity_a = new_borrow_a - old_borrow_a
        additional_capacity_b = new_borrow_b - old_borrow_b

        return {
            "property_value_change_pct": property_value_change_pct * 100,
            "company_a": {
                "old_property_value": company_a_real_estate_value,
                "new_property_value": round(new_property_a, 2),
                "additional_borrowing_capacity": round(additional_capacity_a, 2)
            },
            "company_b": {
                "old_property_value": company_b_real_estate_value,
                "new_property_value": round(new_property_b, 2),
                "additional_borrowing_capacity": round(additional_capacity_b, 2)
            },
            "borrowing_advantage_a_over_b": round(additional_capacity_a - additional_capacity_b, 2),
            "plain_english": (
                f"Property values rose {property_value_change_pct*100:.1f}%. "
                f"Company A (large real estate holdings) gains ${additional_capacity_a:,.0f} in new borrowing capacity. "
                f"Company B (no real estate) gains nothing. "
                f"Company A can now borrow ${additional_capacity_a:,.0f} more to invest in its operations. "
                f"This is the credit-price effect: real estate on your balance sheet acts as a lever "
                f"that amplifies your access to credit when property prices rise - "
                f"and shrinks that access when prices fall."
            )
        }

    @staticmethod
    def dti_crisis_simulation(
        initial_household_dti: float,
        home_value: float,
        mortgage_balance: float,
        household_income: float,
        rate_shock: float,
        income_shock_pct: float,
        property_decline_pct: float
    ) -> Dict[str, Any]:
        """
        Simulates the cascade that turned high DTI ratios into the 2008 crisis.

        Shows what happens when three bad things happen simultaneously:
        1. Interest rates rise (ARM mortgages reset higher)
        2. Income falls (job loss or wage cuts)
        3. Property prices fall (underwater mortgage trap)

        This is the exact pattern that caused mass defaults in 2006-2008.
        """
        original_monthly_payment = mortgage_balance * (0.065 / 12)
        original_dti = original_monthly_payment / (household_income / 12)

        new_rate = 0.065 + rate_shock
        new_monthly_payment = mortgage_balance * (new_rate / 12)
        new_income = household_income * (1 - income_shock_pct)
        new_monthly_income = new_income / 12
        new_dti = new_monthly_payment / new_monthly_income

        new_home_value = home_value * (1 - property_decline_pct)
        new_equity = new_home_value - mortgage_balance
        is_underwater = new_equity < 0

        payment_affordable = new_dti < 0.50
        walk_away_rational = is_underwater and new_dti > 0.55

        return {
            "before_shock": {
                "monthly_payment": round(original_monthly_payment, 2),
                "monthly_income": round(household_income / 12, 2),
                "dti_ratio_pct": round(original_dti * 100, 2),
                "home_equity": round(home_value - mortgage_balance, 2)
            },
            "after_shock": {
                "rate_increased_to_pct": round(new_rate * 100, 2),
                "new_monthly_payment": round(new_monthly_payment, 2),
                "new_monthly_income": round(new_monthly_income, 2),
                "new_dti_ratio_pct": round(new_dti * 100, 2),
                "new_home_value": round(new_home_value, 2),
                "new_home_equity": round(new_equity, 2),
                "is_underwater": is_underwater
            },
            "risk_assessment": {
                "payment_still_affordable": payment_affordable,
                "walk_away_rational": walk_away_rational,
                "outcome": (
                    "DEFAULT LIKELY. Payment became unaffordable AND the home is underwater. "
                    "The rational choice is to stop paying and walk away. "
                    "This is exactly what millions of homeowners did in 2007-2009."
                    if walk_away_rational else
                    "STRESSED BUT SURVIVING. Higher payments and lower income create hardship "
                    "but the borrower has reason to keep paying."
                    if not payment_affordable else
                    "MANAGEABLE. Shocks are real but the borrower can still meet payments."
                )
            },
            "plain_english": (
                f"Before the shock: DTI was {original_dti*100:.1f}% - manageable. "
                f"After the rate hike, income drop, and price fall: DTI is {new_dti*100:.1f}%. "
                f"{'The home is now underwater by ${abs(new_equity):,.0f}.' if is_underwater else f'Home still has ${new_equity:,.0f} equity.'} "
                f"{'At this point, walking away is financially rational. The borrower loses less by defaulting than by continuing to pay.' if walk_away_rational else 'The borrower still has reason to keep paying.'}"
            )
        }