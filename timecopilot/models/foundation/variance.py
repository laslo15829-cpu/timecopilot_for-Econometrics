"""Variance versions (`…Vol`) of the foundation models: each one on log(r**2).

This module belongs to the fork. The classes live here, and not next to their
models, so that `__init__.py` and the model files stay close to TimeCopilot's and
a new upstream model merges without conflict. A new model `X` gets its `XVol`
here, under the same Python version guard as in `__init__.py`.
"""

import sys

from ..utils.forecaster import LogVarianceForecaster
from .chronos import Chronos
from .ciproto import CIProto
from .kumo import Kumo
from .moirai import Moirai
from .simons import Simons
from .tabby import Tabby
from .tafsut import Tafsut
from .timesfm import TimesFM
from .timestral import Timestral
from .toto import Toto

__all__ = [
    "ChronosVol",
    "CIProtoVol",
    "KumoVol",
    "MoiraiVol",
    "SimonsVol",
    "TabbyVol",
    "TafsutVol",
    "TimesFMVol",
    "TimestralVol",
    "TotoVol",
]


class ChronosVol(LogVarianceForecaster):
    """Chronos on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "ChronosVol", context: int = 1024, **kwargs):
        super().__init__(Chronos(**kwargs), alias, context)


class CIProtoVol(LogVarianceForecaster):
    """CIProto on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "CIProtoVol", context: int = 1024, **kwargs):
        super().__init__(CIProto(**kwargs), alias, context)


class KumoVol(LogVarianceForecaster):
    """Kumo on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "KumoVol", context: int = 1024, **kwargs):
        super().__init__(Kumo(**kwargs), alias, context)


class MoiraiVol(LogVarianceForecaster):
    """Moirai on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "MoiraiVol", context: int = 1024, **kwargs):
        super().__init__(Moirai(**kwargs), alias, context)


class SimonsVol(LogVarianceForecaster):
    """Simons on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "SimonsVol", context: int = 1024, **kwargs):
        super().__init__(Simons(**kwargs), alias, context)


class TabbyVol(LogVarianceForecaster):
    """Tabby on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "TabbyVol", context: int = 1024, **kwargs):
        super().__init__(Tabby(**kwargs), alias, context)


class TafsutVol(LogVarianceForecaster):
    """Tafsut on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "TafsutVol", context: int = 1024, **kwargs):
        super().__init__(Tafsut(**kwargs), alias, context)


class TimesFMVol(LogVarianceForecaster):
    """TimesFM on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "TimesFMVol", context: int = 1024, **kwargs):
        super().__init__(TimesFM(**kwargs), alias, context)


class TimestralVol(LogVarianceForecaster):
    """Timestral on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "TimestralVol", context: int = 1024, **kwargs):
        super().__init__(Timestral(**kwargs), alias, context)


class TotoVol(LogVarianceForecaster):
    """Toto on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "TotoVol", context: int = 1024, **kwargs):
        super().__init__(Toto(**kwargs), alias, context)


if sys.version_info >= (3, 11):
    from .tirex import TiRex

    class TiRexVol(LogVarianceForecaster):
        """TiRex on log(r**2), for the variance target."""

        supported_targets = frozenset({"variance"})

        def __init__(self, alias: str = "TiRexVol", context: int = 1024, **kwargs):
            super().__init__(TiRex(**kwargs), alias, context)

    __all__.extend(["TiRexVol"])


if sys.version_info >= (3, 11) and sys.version_info < (3, 14):
    from .flowstate import FlowState
    from .patchtst_fm import PatchTSTFM
    from .t0 import T0

    class FlowStateVol(LogVarianceForecaster):
        """FlowState on log(r**2), for the variance target."""

        supported_targets = frozenset({"variance"})

        def __init__(self, alias: str = "FlowStateVol", context: int = 1024, **kwargs):
            super().__init__(FlowState(**kwargs), alias, context)

    class PatchTSTFMVol(LogVarianceForecaster):
        """PatchTSTFM on log(r**2), for the variance target."""

        supported_targets = frozenset({"variance"})

        def __init__(self, alias: str = "PatchTSTFMVol", context: int = 1024, **kwargs):
            super().__init__(PatchTSTFM(**kwargs), alias, context)

    class T0Vol(LogVarianceForecaster):
        """T0 on log(r**2), for the variance target."""

        supported_targets = frozenset({"variance"})

        def __init__(self, alias: str = "T0Vol", context: int = 1024, **kwargs):
            super().__init__(T0(**kwargs), alias, context)

    __all__.extend(["FlowStateVol", "PatchTSTFMVol", "T0Vol"])


if sys.version_info >= (3, 12):
    from .timeh2o import TimeH2O

    class TimeH2OVol(LogVarianceForecaster):
        """TimeH2O on log(r**2), for the variance target."""

        supported_targets = frozenset({"variance"})

        def __init__(self, alias: str = "TimeH2OVol", context: int = 1024, **kwargs):
            super().__init__(TimeH2O(**kwargs), alias, context)

    __all__.extend(["TimeH2OVol"])


if sys.version_info < (3, 13):
    from .sundial import Sundial

    class SundialVol(LogVarianceForecaster):
        """Sundial on log(r**2), for the variance target."""

        supported_targets = frozenset({"variance"})

        def __init__(self, alias: str = "SundialVol", context: int = 1024, **kwargs):
            super().__init__(Sundial(**kwargs), alias, context)

    __all__.extend(["SundialVol"])


# the import path from before this module (foundation.chronos.ChronosVol) still
# works: the package imports this module first, whatever submodule is asked for
for _name in __all__:
    _model = globals()[_name.removesuffix("Vol")]
    setattr(sys.modules[_model.__module__], _name, globals()[_name])
