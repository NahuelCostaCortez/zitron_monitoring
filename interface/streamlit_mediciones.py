from __future__ import annotations
import streamlit as st
from streamlit_option_menu import option_menu
import sys
from pathlib import Path
import utils
from dashboard_vibraciones import VibrationsDashboard
from dashboard_sonido import SoundDashboard
from dashboard_gases import GasDashboard

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Ficheros de ensayos mediciones
config_dir = PROJECT_ROOT / "configs/mediciones"

# -------- SIDEBAR PARA SELECCIONAR MODELO --------
utils.render_sidebar_config_selector(config_dir)
# -------------------------------------------------

# --------- MENÚ DE NAVEGACIÓN HORIZONTAL ---------
selected = option_menu(
    None,
    ["Info", "Vibraciones", "Sonido", "Gases"],
    icons=["house", "sliders", "soundwave", "wind"],
    menu_icon="cast",
    default_index=0,
    orientation="horizontal",
    styles={
        "container": {"padding": "0!important", "background-color": "#fafafa"},
        "icon": {"color": "orange", "font-size": "20px"},
        "nav-link": {"font-size": "20px", "text-align": "left", "margin": "0px", "--hover-color": "#eee"},
        "nav-link-selected": {"background-color": "DodgerBlue"},
    }
)

config = st.session_state.get("config_data")

# INFORMACIÓN
if selected == "Info":
    utils.render_info_page(config)

# VIBRACIONES
elif selected == "Vibraciones":
    if config['vibraciones'] is not None:
        VibrationsDashboard().render(
            config, 
            type="medicion"
        )
    else:
        st.warning("No hay datos de vibraciones disponibles para este ensayo.")


# SONIDO
elif selected == "Sonido":
    if config['sonido'] is not None:
        SoundDashboard().render(
            config=config,          
            type="medicion"
        )
    else:
        st.warning("No hay datos de sonido disponibles para este ensayo.")

# GASES
elif selected == "Gases":
    if config['gases'] is not None:
        GasDashboard().render(
            config=config,
            type="medicion"
        )
    else:
        st.warning("No hay datos de gases disponibles para este ensayo.")
# -------------------------------------------------