"""Dashboard de vibraciones."""

from __future__ import annotations

import json
import sys
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import zitron_monitoring.io as z_io
from zitron_monitoring.constants import VIBRATIONS_DATASET
import zitron_monitoring.vibraciones.processing as z_processing
import zitron_monitoring.vibraciones.visualization as z_viz
from zitron_monitoring.vibraciones.analysis_utils import (
    build_two_lane_context,
    build_four_lane_context,
    ensure_list,
    fan_type_lookup,
    extract_ventilator_id,
    vibration_column_name,
)

BAND_EDGES = [0.0, 100.0, 250.0, 500.0, 3000.0]


class VibrationsDashboard:
    """Clase para renderizar el dashboard de vibraciones."""

    def render(self, config: dict = None, type: str = "gemelo") -> None:
        """Renderizar el panel de análisis de vibraciones."""

        if config is None:
            st.error("No se proporcionó configuración de vibraciones.")
            return

        if type == "medicion":
            self.render_medicion_dashboard(config)
            return

        elif type == "gemelo":
            self.render_gemelo_dashboard(config)

    # Helpers -----------------------------------------------------------------
    def _load_processed_csv(self, processed_dir: Path, filename: str, *, silent: bool = False) -> pd.DataFrame:
        file_path = processed_dir / filename
        if not file_path.exists():
            if not silent:
                st.info(f"No se encontró el artefacto procesado '{filename}'. Ejecuta el pipeline para generarlo.")
            return pd.DataFrame()
        return pd.read_csv(file_path)

    def _load_inventory(self, processed_dir: Path) -> dict[str, Any]:
        inventory_path = processed_dir / "inventario.json"
        if not inventory_path.exists():
            st.warning("No se encontró el inventario de artefactos. Reejecuta el procesamiento de vibraciones.")
            return {}
        try:
            return json.loads(inventory_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            st.error(f"No se pudo leer inventario.json: {exc}")
            return {}
    def _get_vibration_pipeline(
        self,
        vib_config: dict[str, Any],
        *,
        full_config: dict | None = None,
        allow_missing_dataset: bool = False,
    ):
        """Obtener el pipeline compartido para los análisis de mediciones."""
        service = st.session_state.get("monitoring_service")
        if not service:
            st.info("Selecciona una configuración válida en el panel lateral para preparar los datos.")
            return None

        if vib_config is None:
            st.error("La configuración no incluye el bloque 'vibraciones'.")
            return None

        dataset_name = VIBRATIONS_DATASET
        campaign = getattr(service, "campaign", None)
        dataset_missing = not campaign or dataset_name not in campaign.datasets
        if dataset_missing and not allow_missing_dataset:
            st.warning("La configuración no define el dataset de vibraciones requerido.")
            return None
        if dataset_missing and allow_missing_dataset:
            st.caption("ℹ️  No se encontró dataset de series temporales.")

        sample_time = float(vib_config.get("muestreo", 1.0))
        resample_seconds = int(vib_config.get("remuestreo", vib_config.get("muestreo", 1)))
        resample_rule = f"{resample_seconds}s"

        try:
            pipeline = service.vibrations(
                dataset_name=dataset_name,
                resample_rule=resample_rule,
                sample_time=sample_time,
                metadata={"config": vib_config.get("datos", "unknown")},
                legacy_config=full_config,
            )
            pipeline.run(force=False)
        except Exception as exc:
            st.error(f"No se pudo preparar la serie temporal de vibraciones: {exc}")
            return None
        return pipeline

    def render_gemelo_dashboard(self, config: dict = None) -> None:
        """Renderizar el panel de análisis de vibraciones para gemelos."""

        if not isinstance(config, dict):
            st.error("No se pudo cargar la configuración del gemelo digital.")
            return

        vib_cfg = config.get("vibraciones")
        if vib_cfg is None:
            st.error("La configuración no define el bloque 'vibraciones'.")
            return

        pipeline = self._get_vibration_pipeline(
            vib_cfg,
            full_config=config,
            allow_missing_dataset=True,
        )
        if pipeline is None:
            return

        processed_dir = pipeline.processed_directory()
        if not processed_dir or not Path(processed_dir).exists():
            st.error("No se encontraron artefactos procesados de vibraciones. Ejecuta el pipeline primero.")
            return

        processed_dir = Path(processed_dir)
        inventory = self._load_inventory(processed_dir)
        band_edges = inventory.get("band_edges", BAND_EDGES)
        timestamps = inventory.get("timestamps") or config.get("timestamps", {}).get("fuera", {})
        speed_files = inventory.get("speed_files", [])
        accel_files = inventory.get("accel_files", [])

        # Cargar artefactos cacheados
        speed_energy = self._load_processed_csv(processed_dir, "energias_velocidad.csv", silent=True)
        accel_energy = self._load_processed_csv(processed_dir, "energias_aceleracion.csv", silent=True)
        variador_df = self._load_processed_csv(processed_dir, "variador_resumen.csv", silent=True)

        vibration_path = Path(config.get("root_path", ".")) / vib_cfg.get("path", "")
        vibration_path = Path(vibration_path).resolve()
        vibration_path_str = str(vibration_path)
        if not vibration_path_str.endswith(os.sep):
            vibration_path_str += os.sep

        tab_names = ["Datos procesados", "Energía por bandas", "Mapa de vibración"]
        tabs = st.tabs(tab_names)

        # Tab 1: datos procesados
        with tabs[0]:
            st.subheader("Panel del variador")
            if not variador_df.empty:
                fig_variador = z_viz.plot_variador(
                    variador_df["velocidad_pct"],
                    variador_df["tension"],
                    variador_df["consumo"],
                    variador_df["potencia"],
                    variador_df["frecuencia"],
                    variador_df["rpm"],
                    title="Panel variador (cacheado)",
                )
                st.plotly_chart(fig_variador, use_container_width=True)
            else:
                st.info("El resumen del variador no está disponible. Ejecuta el pipeline con datos del PLC.")

            st.subheader("Timeline de puntos de trabajo")
            if speed_files and timestamps:
                try:
                    fig_timeline = z_viz.plot_velocidad(speed_files, timestamps)
                    st.plotly_chart(fig_timeline, use_container_width=True)
                except ValueError as exc:
                    st.warning(f"No se pudo construir el timeline de velocidades: {exc}")
            else:
                st.info("No hay archivos de velocidad ni timestamps para mostrar la evolución temporal.")

        # Tab 2: bandas de energía
        with tabs[1]:
            st.subheader("Evolución de energía por bandas")
            energy_cols = None
            if not speed_energy.empty:
                energy_cols = [col for col in speed_energy.columns if col not in {"condition_code", "condition_label", "timestamp_range"}]
                vel_array = speed_energy["condition_code"].to_numpy()
                energy_array = speed_energy[energy_cols].to_numpy()
                fig_speed = z_viz.plot_energy_bands(vel_array, energy_array, band_edges, "Energía (velocidad)")
                st.plotly_chart(fig_speed, use_container_width=True, key="speed_energy")
            else:
                st.info("No se encontraron energías preprocesadas para las señales de velocidad.")

            if not accel_energy.empty:
                energy_cols = [col for col in accel_energy.columns if col not in {"condition_code", "condition_label", "timestamp_range"}]
                vel_array = accel_energy["condition_code"].to_numpy()
                energy_array = accel_energy[energy_cols].to_numpy()
                fig_acc = z_viz.plot_energy_bands(vel_array, energy_array, band_edges, "Energía (aceleración)")
                st.plotly_chart(fig_acc, use_container_width=True, key="accel_energy")
            else:
                st.info("No se encontraron energías preprocesadas para las señales de aceleración.")

        # Tab 3: mapa de vibraciones (se refresca a partir de los archivos crudos)
        with tabs[2]:
            st.subheader("Mapa tiempo-frecuencia")
            if speed_files:
                fig_speed_map = z_viz.plot_vibration_map(
                    speed_files,
                    "speed",
                    "freq",
                    "speed",
                    "Mapa vibración (velocidad)",
                    vibration_path_str,
                )
                st.plotly_chart(fig_speed_map, use_container_width=True, key="speed_map")
            else:
                st.info("No hay archivos resultantes de velocidad para generar el mapa.")

            if accel_files:
                fig_acc_map = z_viz.plot_vibration_map(
                    accel_files,
                    "accel",
                    "frec",
                    "amplitud",
                    "Mapa vibración (aceleración)",
                    vibration_path_str,
                )
                st.plotly_chart(fig_acc_map, use_container_width=True, key="accel_map")
            else:
                st.info("No hay archivos resultantes de aceleración para generar el mapa.")

    # TODO: Remove duplicate methods
    def render_medicion_dashboard(self, config: dict = None) -> None:
        """Renderizar el panel de análisis de vibraciones para gemelos."""

        tab_names = [
            "Datos crudos",
            "Simulaciones",
            "Curvas de nivel",
            "Energía por bandas",
            "Mapa de vibración",
            "Mapa de diferencias",
        ]
        tabs = st.tabs(tab_names)

        if not isinstance(config, dict):
            for tab in tabs[1:]:
                with tab:
                    st.info("Carga una configuración válida en la pestaña anterior.")
            return

        root_path = config.get("root_path")
        vib_config = config.get("vibraciones")
        if vib_config is None:
            st.error("La configuración cargada no incluye el bloque 'vibraciones'.")
            return

        sample_time = vib_config.get("muestreo")
        resample_rule = f"{vib_config.get('remuestreo')}s"
        fundamental_frequency = float(vib_config.get("frequencia_fundamental", 1465 / 60))
        ranges = vib_config.get("rangos", vib_config.get("ranges", {}))
        analysis = vib_config.get("analisis", {})
        num_ventiladores = len(analysis)

        pipeline = self._get_vibration_pipeline(vib_config, full_config=config)
        if pipeline is None:
            return

        datos_resample = pipeline.get_dataframe("preprocessed")
        datos_filtrados = pipeline.get_dataframe("filtered")

        two_cfgs = ensure_list(analysis.get("dos_ventiladores"))
        four_cfgs = ensure_list(analysis.get("cuatro_ventiladores"))

        two_context = None
        if two_cfgs:
            try:
                two_context = build_two_lane_context(two_cfgs[0], datos_filtrados, ranges, sample_time)
            except Exception as exc:
                st.error(f"Error al calcular el tramo de dos ventiladores: {exc}")

        four_context = None
        if four_cfgs:
            try:
                four_context = build_four_lane_context(four_cfgs[0], datos_filtrados, ranges, sample_time)
            except Exception as exc:
                st.error(f"Error al calcular el tramo de cuatro ventiladores: {exc}")

        freq_root = Path(root_path or ".") / vib_config.get("path", "")
        freq_base = str(freq_root.resolve())
        if not freq_base.endswith(os.sep):
            freq_base += os.sep
        spectra_file = vib_config.get("espectros")
        frequency_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if spectra_file:
            frequency_sheets = z_io.load_vibrations(freq_base, spectra_file, sheet_name=None, header=2)
            for name, sheet in frequency_sheets.items():
                try:
                    frequency_arrays[name] = z_processing._extract_frequency_arrays(sheet)
                except Exception as exc:
                    st.warning(f"Error al procesar la hoja {name}: {exc}")
        else:
            st.warning("No se definió el archivo de espectros en la configuración de vibraciones.")

        fan_type_map = fan_type_lookup(two_cfgs, four_cfgs)


        # Recuperar elementos calculados previamente
        '''
        datos_filtrados = model_data["datos_filtrados"]
        two_context = model_data.get("two_context")
        four_context = model_data.get("four_context")
        frequency_arrays = model_data.get("frequency_arrays", {})
        fan_type_map = model_data.get("fan_type_map", {})
        fundamental_frequency = model_data.get("fundamental_frequency", fundamental_frequency)
        sample_time = model_data.get("sample_time", sample_time)
        '''

        campaign = st.session_state.get("campaign_config")

        # Tab 1: datos crudos
        with tabs[0]:
            lane_options: list[str] = []
            if num_ventiladores == 2:
                lane_options.append("Tramo 2 ventiladores")
                lane_options.append("Tramo 4 ventiladores")
            if not lane_options:
                st.info("Selecciona un tramo en la pestaña de configuración para visualizar los datos.")
            else:
                selected_lane = st.radio("Selecciona tramo", lane_options, horizontal=True)
                if selected_lane == "Tramo 2 ventiladores" and two_context:
                    for name, pattern in two_context.grupos.items():
                        fig = z_viz.figure_render_grid_plot(two_context.subset, {name: pattern}, ncols=1)
                        st.plotly_chart(fig, use_container_width=True)
                elif selected_lane == "Tramo 4 ventiladores" and four_context:
                    for name, pattern in four_context.grupos.items():
                        fig = z_viz.figure_render_grid_plot(four_context.subset, {name: pattern}, ncols=1)
                        st.plotly_chart(fig, use_container_width=True)

        # Tab 2: simulaciones
        with tabs[1]:
            if st.button("Cargar datos", type="primary"):
                st.session_state["model_trigger"] = True

            model_trigger = st.session_state.pop("model_trigger", False)
            if model_trigger:
                try:
                    with st.spinner("Cargando datos..."):
                        st.toast("Datos cargados y análisis completado", icon="✅")
                except Exception as exc:
                    st.session_state["model_data"] = None
                    st.toast(f"Error al cargar los datos: {exc}", icon="⚠️")
                model_data = st.session_state.get("model_data")

            st.subheader("Simulaciones de ventiladores")
            if two_context:
                st.markdown("**Tramo de dos ventiladores**")
                model = two_context.model
                fechas = two_context.fechas
                fans = two_context.ventiladores
                anes = two_context.anemometros
                fig_y1 = z_viz.figure_two_fan_simulation(
                    fechas,
                    model["u1"],
                    model["u2"],
                    model["y1"],
                    model["y1_sim"],
                    fans[0],
                    fans[1],
                    anes[0],
                )
                fig_y2 = z_viz.figure_two_fan_simulation(
                    fechas,
                    model["u1"],
                    model["u2"],
                    model["y2"],
                    model["y2_sim"],
                    fans[0],
                    fans[1],
                    anes[1],
                )
                st.plotly_chart(fig_y1, use_container_width=True)
                st.plotly_chart(fig_y2, use_container_width=True)
            else:
                st.info("Selecciona un tramo de dos ventiladores en la pestaña de configuración.")

            st.markdown("---")
            if four_context:
                st.markdown("**Tramo de cuatro ventiladores**")
                model = four_context.model
                fechas = four_context.fechas
                fans = four_context.ventiladores
                anes = four_context.anemometros
                fig_y1 = z_viz.figure_four_fan_simulation(
                    fechas,
                    model["u1"],
                    model["u2"],
                    model["u3"],
                    model["u4"],
                    model["y1"],
                    model["y1_sim"],
                    fans,
                    anes[0],
                )
                fig_y2 = z_viz.figure_four_fan_simulation(
                    fechas,
                    model["u1"],
                    model["u2"],
                    model["u3"],
                    model["u4"],
                    model["y2"],
                    model["y2_sim"],
                    fans,
                    anes[1],
                )
                st.plotly_chart(fig_y1, use_container_width=True)
                st.plotly_chart(fig_y2, use_container_width=True)
            else:
                st.info("Selecciona un tramo de cuatro ventiladores en la pestaña de configuración.")

        # Tab 3: curvas de nivel
        with tabs[2]:
            st.subheader("Curvas de nivel")
            contour_options: list[str] = []
            if two_context:
                contour_options.append("Dos ventiladores")
            if four_context:
                contour_options.append("Cuatro ventiladores")
            if not contour_options:
                st.info("No hay modelos disponibles para mostrar.")
            else:
                selection = st.radio("Selecciona modelo", contour_options, horizontal=True)
                if selection == "Dos ventiladores" and two_context:
                    model = two_context.model
                    fans = two_context.ventiladores
                    anes = two_context.anemometros
                    fig = z_viz.figure_contour_lines(
                        model["u1"],
                        model["u2"],
                        model["y1_clean"],
                        model["y2_clean"],
                        f"JET{fans[0]}",
                        f"JET{fans[1]}",
                        f"ANE{anes[0]}",
                        f"ANE{anes[1]}",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                elif selection == "Cuatro ventiladores" and four_context:
                    model = four_context.model
                    anes = four_context.anemometros
                    u12 = 0.5 * (model["u1"] + model["u2"])
                    u34 = 0.5 * (model["u3"] + model["u4"])
                    fig = z_viz.figure_contour_lines(
                        u12,
                        u34,
                        model["y1_clean"],
                        model["y2_clean"],
                        "JET12",
                        "JET34",
                        f"ANE{anes[0]}",
                        f"ANE{anes[1]}",
                    )
                    st.plotly_chart(fig, use_container_width=True)

        # Tab 4: bandas de energía
        with tabs[3]:
            st.subheader("Evolución de energía por bandas")
            if not frequency_arrays:
                st.info("Carga un archivo de espectros para visualizar este apartado.")
            else:
                sheet_names = sorted(frequency_arrays.keys())
                sheet_index = st.selectbox("Selecciona ventilador", options=list(range(len(sheet_names))), format_func=lambda i: sheet_names[i])
                freq_matrix, vel_matrix, acc_matrix = frequency_arrays[sheet_names[sheet_index]]
                measurement = st.radio("Magnitud", ("Velocidad", "Aceleración"), horizontal=True)
                band_text = st.text_input("Bandas de frecuencia (Hz)", "0, 100, 250, 500, 3000")
                try:
                    band_edges = z_processing.parse_band_edges(band_text)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    if measurement == "Velocidad":
                        #energies = z_processing.compute_band_energy(freq_matrix, vel_matrix, band_edges)
                        energies = np.array([
                            z_processing.compute_band_energy(freq_matrix[i], vel_matrix[i], band_edges)
                            for i in range(freq_matrix.shape[0])
                        ])
                    else:
                        #energies = z_processing.compute_band_energy(freq_matrix, acc_matrix, band_edges)
                        energies = np.array([
                            z_processing.compute_band_energy(freq_matrix[i], acc_matrix[i], band_edges)
                            for i in range(freq_matrix.shape[0])
                        ])

                    ventilator_id = extract_ventilator_id(sheet_names[sheet_index])
                    velocity_column = f"Velocidad\nJet-{ventilator_id}"
                    if velocity_column not in datos_filtrados.columns:
                        st.error(f"No se encontró la columna {velocity_column} en las series temporales.")
                    else:
                        u = datos_filtrados[velocity_column].values
                        tu = datos_filtrados["Fecha"].values
                        times = np.arange(freq_matrix.shape[0])
                        title = f"Energía ({measurement.lower()}) {sheet_names[sheet_index]}"
                        fig = z_viz.figure_energy_bands(times, energies, band_edges, title, u, tu)
                        st.plotly_chart(fig, use_container_width=True)

        # Tab 5: mapa de vibraciones
        with tabs[4]:
            st.subheader("Mapa tiempo-frecuencia")
            if not frequency_arrays:
                st.info("Carga un archivo de espectros para visualizar este apartado.")
            else:
                sheet_names = sorted(frequency_arrays.keys())
                sheet_index = st.selectbox(
                    "Ventilador",
                    options=list(range(len(sheet_names))),
                    format_func=lambda i: sheet_names[i],
                    key="vibration_sheet",
                )
                freq_matrix, vel_matrix, acc_matrix = frequency_arrays[sheet_names[sheet_index]]
                magnitude = st.radio("Magnitud", ("Velocidad", "Aceleración"), horizontal=True, key="vibration_mag")
                sigma_freq = st.slider("Suavizado en frecuencia", min_value=0.0, max_value=3.0, value=0.0, step=0.1)
                sigma_time = st.slider("Suavizado temporal", min_value=0.0, max_value=3.0, value=0.0, step=0.1)

                ventilator_id = extract_ventilator_id(sheet_names[sheet_index])
                velocity_column = f"Velocidad\nJet-{ventilator_id}"
                if velocity_column not in datos_filtrados.columns:
                    st.error(f"No se encontró la columna {velocity_column} en las series temporales.")
                else:
                    u = datos_filtrados[velocity_column].values
                    tu = datos_filtrados["Fecha"].values
                    freqs = freq_matrix[0]
                    variable = vel_matrix if magnitude == "Velocidad" else acc_matrix
                    title = f"{magnitude} · {sheet_names[sheet_index]}"
                    fig = z_viz.figure_vibration_map(
                        fundamental_frequency,
                        freqs,
                        variable,
                        u,
                        tu,
                        title,
                        sigma_freq=sigma_freq,
                        sigma_time=sigma_time,
                    )
                    st.plotly_chart(fig, use_container_width=True)

        # Tab 6: mapa de diferencias de frecuencia
        with tabs[5]:
            st.subheader("Mapa de diferencias entre ventiladores")
            if len(frequency_arrays) < 2:
                st.info("Se necesitan al menos dos hojas de espectros para comparar ventiladores.")
            else:
                sheet_names = sorted(frequency_arrays.keys())

                def _label(name: str) -> str:
                    tag = fan_type_map.get(name, "otro")
                    alias = {"two": "2 ventiladores", "four": "4 ventiladores"}.get(tag, "sin categoría")
                    return f"{name} · {alias}"

                col_left, col_right = st.columns(2)
                selected_a = col_left.selectbox("Ventilador A", options=sheet_names, format_func=_label)
                fan_tag = fan_type_map.get(selected_a)
                if fan_tag is None:
                    st.warning("El ventilador seleccionado no está asignado a un tramo analizado.")
                else:
                    allowed_b = [
                        name
                        for name in sheet_names
                        if name != selected_a and fan_type_map.get(name) == fan_tag
                    ]

                    if not allowed_b:
                        st.warning("Selecciona un ventilador cuya configuración tenga al menos otro homólogo para comparar.")
                    else:
                        selected_b = col_right.selectbox("Ventilador B", options=allowed_b, format_func=_label)
                        sigma_freq = st.slider("Suavizado en frecuencia", min_value=0.0, max_value=3.0, value=0.5, step=0.1, key="diff_sigma_f")
                        sigma_time = st.slider("Suavizado temporal", min_value=0.0, max_value=3.0, value=0.5, step=0.1, key="diff_sigma_t")
                        freq_a, vel_a, _ = frequency_arrays[selected_a]
                        freq_b, vel_b, _ = frequency_arrays[selected_b]
                        try:
                            z_a, f_log = z_viz.regrid_log_spectrum(vel_a.T, freq_a[0])
                            z_b, _ = z_viz.regrid_log_spectrum(vel_b.T, freq_b[0])
                        except Exception as exc:
                            st.error(f"No se pudo reinterpolar el espectro: {exc}")
                        else:
                            id_a = extract_ventilator_id(selected_a)
                            id_b = extract_ventilator_id(selected_b)
                            fig = z_viz.figure_frequency_difference_map(
                                fundamental_frequency,
                                z_a,
                                z_b,
                                f_log,
                                id_a,
                                id_b,
                                datos_filtrados,
                                sigma_freq=sigma_freq,
                                sigma_time=sigma_time,
                            )
                            st.plotly_chart(fig, use_container_width=True)
