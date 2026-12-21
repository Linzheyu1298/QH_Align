"""Paper simulation table reproduction and publication-grade figure plotting."""
from .figures import generate_all_figures, plot_figure3_sim_rankings, plot_figure6_early_readout
from .tables import reproduce_all_simulation_tables

__all__ = [
    "generate_all_figures",
    "plot_figure3_sim_rankings",
    "plot_figure6_early_readout",
    "reproduce_all_simulation_tables",
]
