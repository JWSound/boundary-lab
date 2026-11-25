"""Which plots a Measurement feeds, and what a plot it has no data for says (Qt-free)."""

from __future__ import annotations

#: The plots a Measurement has no data for, each naming what is missing ("... has no <what> data").
#: A Measurement feeds every other plot: on-axis response, group delay, spinorama and both Isobars.
MISSING_DATA = {
    "acoustic_impedance": "acoustic impedance",
    "electrical_impedance": "electrical impedance",
    "transducer_excursion": "excursion",
    "max_spl": "maximum SPL",
    "real_input_power": "input power",
    "interface_velocity": "interface velocity",
    "interface_radiation": "interface radiation",
}


def feeds_plot(plot_id: str) -> bool:
    """Whether a Measurement has data for the plot ``plot_id``."""
    return plot_id not in MISSING_DATA


def missing_data_message(measurement_name: str, plot_id: str) -> str | None:
    """Why the plot shows nothing for the Measurement ``measurement_name``; None when it feeds that plot."""
    what = MISSING_DATA.get(plot_id)
    return None if what is None else f"Measurement '{measurement_name}' has no {what} data"
