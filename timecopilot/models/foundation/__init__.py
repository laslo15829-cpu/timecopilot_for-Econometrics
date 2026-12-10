import sys

from .chronos import Chronos, ChronosFinetuningConfig, ChronosVol
from .ciproto import CIProto, CIProtoVol
from .kumo import Kumo, KumoVol
from .moirai import Moirai, MoiraiVol
from .simons import Simons, SimonsVol
from .tabby import Tabby, TabbyVol
from .tafsut import Tafsut, TafsutVol
from .timegpt import TimeGPT, TimeGPTFinetuningConfig
from .timesfm import TimesFM, TimesFMVol
from .timestral import Timestral, TimestralVol
from .toto import Toto, TotoVol

__all__ = [
    "Chronos",
    "ChronosVol",
    "ChronosFinetuningConfig",
    "CIProto",
    "CIProtoVol",
    "Kumo",
    "KumoVol",
    "Moirai",
    "MoiraiVol",
    "Simons",
    "SimonsVol",
    "Tabby",
    "TabbyVol",
    "Tafsut",
    "TafsutVol",
    "TimeGPT",
    "TimeGPTFinetuningConfig",
    "TimesFM",
    "TimesFMVol",
    "Timestral",
    "TimestralVol",
    "Toto",
    "TotoVol",
]

if sys.version_info >= (3, 11):
    from .tirex import TiRex as TiRex
    from .tirex import TiRexVol as TiRexVol

    __all__.extend(["TiRex", "TiRexVol"])

if sys.version_info >= (3, 11) and sys.version_info < (3, 14):
    from .flowstate import FlowState as FlowState
    from .flowstate import FlowStateVol as FlowStateVol
    from .patchtst_fm import PatchTSTFM as PatchTSTFM
    from .patchtst_fm import PatchTSTFMVol as PatchTSTFMVol
    from .t0 import T0 as T0
    from .t0 import T0Vol as T0Vol

    __all__.extend(
        ["FlowState", "FlowStateVol", "PatchTSTFM", "PatchTSTFMVol", "T0", "T0Vol"]
    )

if sys.version_info >= (3, 12):
    from .timeh2o import TimeH2O as TimeH2O
    from .timeh2o import TimeH2OVol as TimeH2OVol

    __all__.extend(["TimeH2O", "TimeH2OVol"])

if sys.version_info < (3, 13):
    from .sundial import Sundial as Sundial
    from .sundial import SundialVol as SundialVol
    from .tabpfn import TabPFN as TabPFN

    __all__.extend(["Sundial", "SundialVol", "TabPFN"])
