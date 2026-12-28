# `timecopilot.models.foundation`

Each foundation model `X` with a variance version has a class `XVol`, in [`timecopilot.models.foundation.variance`][timecopilot.models.foundation.variance]: it forecasts log(r²) and maps it back to a variance (see [`LogVarianceForecaster`][timecopilot.models.utils.forecaster.LogVarianceForecaster]). The variance versions are optional models of the variance target; TimeGPT and TabPFN have none.

::: timecopilot.models.foundation.chronos
    options:
        members:
            - Chronos
            - ChronosFinetuningConfig

::: timecopilot.models.foundation.ciproto
    options:
        members:
            - CIProto

::: timecopilot.models.foundation.flowstate
    options:
        members:
            - FlowState

::: timecopilot.models.foundation.moirai
    options:
        members:
            - Moirai

::: timecopilot.models.foundation.patchtst_fm
    options:
        members:
            - PatchTSTFM

::: timecopilot.models.foundation.simons
    options:
        members:
            - Simons

::: timecopilot.models.foundation.sundial
    options:
        members:
            - Sundial

::: timecopilot.models.foundation.kumo
    options:
        members:
            - Kumo

::: timecopilot.models.foundation.t0
    options:
        members:
            - T0


::: timecopilot.models.foundation.tabby
    options:
        members:
            - Tabby

::: timecopilot.models.foundation.tafsut
    options:
        members:
            - Tafsut

::: timecopilot.models.foundation.tabpfn
    options:
        members:
            - TabPFN

::: timecopilot.models.foundation.timegpt
    options:
        members:
            - TimeGPT
            - TimeGPTFinetuningConfig

::: timecopilot.models.foundation.timeh2o
    options:
        members:
            - TimeH2O

::: timecopilot.models.foundation.timesfm
    options:
        members:
            - TimesFM

::: timecopilot.models.foundation.timestral
    options:
        members:
            - Timestral

::: timecopilot.models.foundation.tirex
    options:
        members:
            - TiRex

::: timecopilot.models.foundation.toto
    options:
        members:
            - Toto

::: timecopilot.models.foundation.variance
    options:
        members:
            - ChronosVol
            - CIProtoVol
            - FlowStateVol
            - MoiraiVol
            - PatchTSTFMVol
            - SimonsVol
            - SundialVol
            - KumoVol
            - T0Vol
            - TabbyVol
            - TafsutVol
            - TimeH2OVol
            - TimesFMVol
            - TimestralVol
            - TiRexVol
            - TotoVol
