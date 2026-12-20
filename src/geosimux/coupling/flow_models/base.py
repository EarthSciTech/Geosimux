"""Interface of a flow model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from geosimux.coupling.thm_problem import THMProblem


class FlowModel(ABC):
    """Fluid-mass and energy balances of a coupled problem.

    The problem builds the momentum residual (including the pore-pressure coupling term) and
    then calls :meth:`residuals`, which adds the residuals of the flow and heat fields.
    """

    name: str = "flow model"

    @abstractmethod
    def residuals(self, prob: THMProblem, forms: dict[Any, Any]) -> None:
        """Add the residual forms of the flow and heat fields to ``forms`` (in place)."""
