# `timecopilot.models.foundation`

Each foundation model `X` with a variance version has a class `XVol`, listed with it: it forecasts log(r²) and maps it back to a variance (see [`LogVarianceForecaster`][timecopilot.models.utils.forecaster.LogVarianceForecaster]). The variance versions are optional models of the variance target; TimeGPT and TabPFN have none.

::: timecopilot.models.foundation.chronos
    options:
        members:
            - Chronos
            - ChronosFinetuningConfig
            - ChronosVol

::: timecopilot.models.foundation.ciproto
    options:
        members:
            - CIProto
            - CIProtoVol

::: timecopilot.models.foundation.flowstate
    options:
        members:
            - FlowState
            - FlowStateVol

::: timecopilot.models.foundation.moirai
    options:
        members:
            - Moirai
            - MoiraiVol

::: timecopilot.models.foundation.patchtst_fm
    options:
        members:
            - PatchTSTFM
            - PatchTSTFMVol

::: timecopilot.models.foundation.simons
    options:
        members:
            - Simons
            - SimonsVol

::: timecopilot.models.foundation.sundial
    options:
        members:
            - Sundial
            - SundialVol

::: timecopilot.models.foundation.kumo
    options:
        members:
            - Kumo
            - KumoVol

::: timecopilot.models.foundation.t0
    options:
        members:
            - T0
            - T0Vol


::: timecopilot.models.foundation.tabby
    options:
        members:
            - Tabby
            - TabbyVol

::: timecopilot.models.foundation.tafsut
    options:
        members:
            - Tafsut
            - TafsutVol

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
            - TimeH2OVol

::: timecopilot.models.foundation.timesfm
    options:
        members:
            - TimesFM
            - TimesFMVol

::: timecopilot.models.foundation.timestral
    options:
        members:
            - Timestral
            - TimestralVol

::: timecopilot.models.foundation.tirex
    options:
        members:
            - TiRex
            - TiRexVol

::: timecopilot.models.foundation.toto
    options:
        members:
            - Toto
            - TotoVol
