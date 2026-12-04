"""
properties.py -- Working-fluid property model.

Assumption: air behaves as an ideal gas with constant specific heats
(evaluated near 300 K). Valid for the pressures (<= ~15 bar) and
temperatures (~250-700 K) this simulator covers.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class IdealGas:
    name: str = "Air"
    R: float = 287.0      # gas constant [J/(kg K)]
    cp: float = 1005.0    # constant-pressure specific heat [J/(kg K)]

    @property
    def cv(self) -> float:
        """Constant-volume specific heat [J/(kg K)]."""
        return self.cp - self.R

    @property
    def k(self) -> float:
        """Specific heat ratio [-]."""
        return self.cp / self.cv

    def h(self, T):
        """Specific enthalpy relative to 0 K [J/kg]."""
        return self.cp * T

    def u(self, T):
        """Specific internal energy relative to 0 K [J/kg]."""
        return self.cv * T


AIR = IdealGas()
