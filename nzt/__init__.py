__version__ = "0.1.0"


def setup_jupyter() -> None:
    """Configure Plotly to render correctly in Jupyter notebooks."""
    import plotly.io as pio
    pio.renderers.default = "notebook"
