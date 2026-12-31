"""Tests for core investment constraint schemas and beginner explanations."""

from pydantic import ValidationError
import pytest

from alphasense.core.schemas import (
    InvestmentConstraints,
    InvestmentHorizon,
    LossLimitType,
    RiskPreference,
)


def test_percentage_loss_mode_computes_inr_accurately() -> None:
    constraints = InvestmentConstraints(
        capital_inr=250_000.0,
        loss_limit_type=LossLimitType.PERCENTAGE,
        max_loss_value=4.0,
        horizon=InvestmentHorizon.THREE_MONTHS,
    )
    assert constraints.max_loss_inr == 10_000.0
    assert constraints.max_loss_pct == 4.0
    assert constraints.horizon.trading_days == 63


def test_inr_loss_mode_computes_percentage_accurately() -> None:
    constraints = InvestmentConstraints(
        capital_inr=200_000.0,
        loss_limit_type=LossLimitType.INR,
        max_loss_value=15_000.0,
    )
    assert constraints.max_loss_inr == 15_000.0
    assert constraints.max_loss_pct == 7.5


def test_loss_exceeding_or_equal_to_capital_is_rejected() -> None:
    with pytest.raises(ValidationError):
        InvestmentConstraints(
            capital_inr=50_000.0,
            loss_limit_type=LossLimitType.INR,
            max_loss_value=50_000.0,
        )

    with pytest.raises(ValidationError):
        InvestmentConstraints(
            capital_inr=50_000.0,
            loss_limit_type=LossLimitType.PERCENTAGE,
            max_loss_value=100.0,
        )


def test_sector_preferences_are_deduplicated_and_implications_include_disclosure() -> None:
    constraints = InvestmentConstraints(
        capital_inr=100_000.0,
        loss_limit_type=LossLimitType.PERCENTAGE,
        max_loss_value=1.5,
        risk_preference=RiskPreference.AGGRESSIVE,
        sector_preferences=[" IT ", "Banking", "it", ""],
    )
    assert constraints.sector_preferences == ["IT", "Banking"]
    implications = constraints.explain_implications()
    joined = " ".join(implications)
    assert "₹1,500.00" in joined
    assert "stop-loss" in joined.lower()
    assert "tight for an aggressive profile" in joined.lower()
