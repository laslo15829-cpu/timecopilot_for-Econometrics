from dataclasses import dataclass

__all__ = ["Design"]


@dataclass(frozen=True)
class Design:
    """Roles of the columns of `df` for the causal estimators."""

    treatment: str | None = None
    """The column whose effect is estimated (DML, IV)."""
    instruments: tuple[str, ...] = ()
    """Excluded instruments of the treatment (IV)."""
    cluster: str = "unique_id"
    """Level of the clustered standard errors."""
    fixed_effects: tuple[str, ...] = ("unique_id", "ds")
    """Unit and time fixed effects (panel models)."""
    interactions: tuple[tuple[str, str], ...] = ()
    """Pairs of columns that interact (OLSX): (x, w) adds x, w and x * w, and
    the marginal effect of x is given at the quartiles of w."""
    moderators: tuple[str, ...] = ()
    """Columns along which the effect of the treatment may vary (CATE)."""
