

import streamlit as st
from pathlib import Path
import sys
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import zitron_monitoring.io as z_io
from zitron_monitoring.apps import MonitoringService
from zitron_monitoring.io import build_campaign_from_config

def render_info_page(config: dict) -> None:
    """Renderizar la página de información."""

    if config is None:
        st.error("No se ha cargado ninguna configuración.")
        return

    print("Configuración actual:", config)
    if 'comentarios' not in config or config['comentarios'] is None:
        st.warning("La configuración actual no incluye una sección de comentarios o un fichero especificado.")
        return
    # load the following txt file
    filename = Path(config['root_path']) / config['comentarios']['file']

    if filename.exists():
        with open(filename, 'r', encoding='utf-8') as f:
            comments = f.read()
        if comments:
            st.markdown(comments)
        else:
            st.info("No hay comentarios disponibles en la configuración actual.")
    else:
        st.info("No se encontró el fichero de comentarios especificado.")

    if isinstance(config, dict):
        st.markdown("**Fichero de configuración:**")
        yaml_output_string = yaml.safe_dump(config, sort_keys=False)
        st.code(
            yaml_output_string,
            language="yaml",
            line_numbers=True,
            wrap_lines=True,
        )
    else:
        st.info("Selecciona una configuración desde el menú lateral.")

def render_sidebar_config_selector(config_dir: Path) -> None:
    """Renderizar el selector de configuración en el sidebar."""
    config_files = z_io.list_files(config_dir, "*.yaml")

    with st.sidebar:
        config_names = [path.name for path in config_files]
        if config_files:
            current_name = st.session_state.get("config_name")
            if current_name not in config_names:
                current_name = config_names[0]
            index = config_names.index(current_name)
            selected_name = st.selectbox("Seleccionar ensayo", options=config_names, index=index, key="sidebar_config")
            if selected_name != st.session_state.get("config_name"):
                selected_path = config_dir / selected_name
                try:
                    config = z_io.load_campaign_config(selected_path)
                    st.session_state["config_text"] = selected_path.read_text(encoding="utf-8")
                    st.session_state["config_data"] = config
                    st.session_state["config_name"] = selected_name

                    try:
                        campaign = build_campaign_from_config(config, source_path=selected_path)
                        st.session_state["campaign_config"] = campaign
                        st.session_state["monitoring_service"] = MonitoringService(campaign, cache_dir=campaign.root_path)
                    except Exception as exc:
                        st.session_state["campaign_config"] = None
                        st.session_state["monitoring_service"] = None
                        st.warning(f"No se pudo inicializar el servicio de monitorización: {exc}")
                    else:
                        st.success(f"Configuración '{selected_name}' cargada.")
                except Exception as exc:
                    st.error(f"Error al cargar '{selected_name}': {exc}")
        else:
            st.warning("No se encontraron configuraciones YAML.")
