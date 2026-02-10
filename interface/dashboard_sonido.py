"""Dashboard de sonido."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import streamlit as st
import zitron_monitoring.sonido.processing as z_audio_proc
import zitron_monitoring.sonido.visualization as z_audio_vis


class SoundDashboard:
    """Clase para renderizar el dashboard de sonido."""

    def render(self, config: dict = None, type: str = "gemelo") -> None:
        """Renderizar el panel de análisis de sonido."""

        if config is None:
            st.error("No se proporcionó configuración de sonido.")
            return

        if type == "medicion":
            st.warning("El dashboard de sonido para mediciones aún no está implementado.")
            return

        elif type == "gemelo":            
            #timestamps = config.get("timestamps")
            self.render_gemelo_dashboard(config)

    def render_gemelo_dashboard(self, config: dict = None) -> None:
        """Renderizar el dashboard de sonido para gemelos."""

        pipeline = self._get_sound_pipeline(config)
        if pipeline is None:
            return

        target_path = pipeline.processed_directory()
        if target_path is None:
            st.error("No se pudo determinar la carpeta de datos de sonido procesados.")
            return
        target_path = str(target_path)

        # Puntos de trabajo y localizaciones
        puntos_trabajo = list(config['mapeado'].keys())
        locations = config["sonido"].get("localizaciones")

        # 1. DATOS CRUDOS (procesados)
        col1, col2 = st.columns(2)
        
        # Sonómetro
        with col1:
            st.subheader("📊 Datos del Sonómetro")        
            # Selector de ubicación
            sono_location_1 = st.selectbox(
                "Ubicación de medición:",
                locations,
                key="sono_location_1",
                help="Selecciona la ubicación donde se realizó la medición con sonómetro"
            )

            # Selector de punto de funcionamiento
            sono_point = st.selectbox(
                "Punto de funcionamiento:",
                puntos_trabajo,
                key="sono_point",
                help="Selecciona el punto de funcionamiento a visualizar"
            )

            # Mostrar datos del sonómetro
            try:
                # Cargar datos procesados
                df_sono = z_audio_proc.load_processed_data(target_path + "/" + sono_location_1, "sonometro")
                time_points = config['timestamps'][sono_location_1]
                point_data = z_audio_proc.get_sonometer_point_data(df_sono, time_points, sono_point)

                # Usar la función de visualización
                result = z_audio_vis.plot_db_fq(point_data, "Sonómetro - " + sono_point)
                if result is not None:
                    fig, _ = result
                    st.pyplot(fig)
                    plt.close()

            except Exception as e:
                st.info(f"No hay datos para esta ubicación")
        
        # ZMicro
        with col2:
            st.subheader("📊 Datos de la ZMicro")
            
            # Selector de ubicación for ZMicro
            zmicro_location_1 = st.selectbox(
                "Ubicación de medición:",
                locations,
                key="zmicro_location_1",
                help="Selecciona la ubicación donde se realizó la medición con ZMicro"
            )

            # Selector de punto de funcionamiento
            zmicro_point = st.selectbox(
                "Punto de funcionamiento:",
                puntos_trabajo,
                key="zmicro_point",
                help="Selecciona el punto de funcionamiento a visualizar"
            )
            
            # Mostrar datos de la ZMicro
            try:
                # Cargar datos procesados
                df_zmicro = z_audio_proc.load_processed_data(target_path + "/" + zmicro_location_1, "zmicro")
                # en zmicro no hay time_points, hay que obtener los datos en función del nombre del punto de trabajo
                point_data = z_audio_proc.get_zmicro_point_data(df_zmicro, zmicro_point)

                # Usar la función de visualización
                result = z_audio_vis.plot_db_fq(point_data, "Zmicro - " + zmicro_point)
                if result is not None:
                    fig, _ = result
                    st.pyplot(fig)
                    plt.close()
                    
            except Exception as e:
                st.error(f"Error cargando datos del ZMicro: {e}")

        # 2. EVOLUCIÓN TEMPORAL
        st.markdown("---")
        st.subheader("📈 Evolución temporal de decibelios")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Sonómetro")
            sono_location_2 = st.selectbox(
                "Ubicación de medición (Sonómetro):",
                locations,
                key="sono_location_2",
                help="Selecciona la ubicación para ver la evolución temporal del sonómetro"
            )

            try:
                # Cargar datos procesados
                df_sono = z_audio_proc.load_processed_data(target_path + "/" + sono_location_2, "sonometro")
                time_points = config['timestamps'][sono_location_2]

                # Usar la función de visualización
                fig, _ = z_audio_vis.plot_sonometer_time_evolution(
                    df_sono,
                    time_points,
                    title=f"Evolución temporal de decibelios - Sonómetro ({sono_location_2.title()})",
                    min_freq=50.0,
                    max_freq=10000.0
                )
                st.pyplot(fig)
                plt.close()

            except Exception as e:
                st.info(f"No hay datos para esta ubicación")

        with col2:
            st.markdown("### ZMicro")
            zmicro_location_2 = st.selectbox(
                "Ubicación de medición (ZMicro):",
                locations,
                key="zmicro_location_2",
                help="Selecciona la ubicación para ver la evolución temporal del ZMicro"
            )

            try:
                # Cargar datos procesados
                df_zmicro = z_audio_proc.load_processed_data(target_path + "/" + zmicro_location_2, "zmicro")
                time_points = list(config['mapeado'].keys())

                # Usar la función de visualización con los datos ya procesados
                fig, _ = z_audio_vis.plot_zmicro_time_evolution(
                    df_zmicro,
                    time_points,
                    title=f"Evolución temporal de decibelios - ZMicro ({zmicro_location_2.title()})"
                )
                st.pyplot(fig)
                plt.close()

            except Exception as e:
                st.error(f"Error mostrando evolución temporal del ZMicro: {e}")

        # 3. EVOLUCIÓN DEL ESPECTRO 3D
        st.markdown("---")
        st.subheader("📊 Evolución de espectro en 3D")
        
        st.markdown("Visualización tridimensional de la evolución del espectro de frecuencias a lo largo del tiempo.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Sonómetro")
            sono_location_3 = st.selectbox(
                "Ubicación de medición (Sonómetro 3D):",
                locations,
                key="sono_location_3",
                help="Selecciona la ubicación para ver la evolución espectral 3D del sonómetro"
            )
            
            try:
                # Cargar datos procesados
                df_sono = z_audio_proc.load_processed_data(target_path + "/" + sono_location_3, "sonometro")
                time_points = config['timestamps'][sono_location_3]

                # Crear gráfico 3D
                fig_3d = z_audio_vis.plot_sonometer_3d_spectrum(
                    df_sono,
                    list(time_points.values()),
                    title=f"Evolución de espectro - Sonómetro ({sono_location_3.title()})",
                    min_freq=50.0,
                    max_freq=10000.0
                )
                
                if fig_3d is not None:
                    st.plotly_chart(fig_3d, use_container_width=True)
                    st.caption("Gráfico 3D interactivo: Tiempo vs Frecuencia vs Magnitud (dB)")
                else:
                    st.warning("No se pudo generar el gráfico 3D. Asegúrate de que Plotly esté instalado.")
                    
            except Exception as e:
                st.info(f"No hay datos para esta ubicación")
        
        with col2:
            st.markdown("### ZMicro")
            zmicro_location_3 = st.selectbox(
                "Ubicación de medición (ZMicro 3D):",
                locations,
                key="zmicro_location_3",
                help="Selecciona la ubicación para ver la evolución espectral 3D del ZMicro"
            )
            
            try:
                # Cargar datos procesados
                df_zmicro = z_audio_proc.load_processed_data(target_path + "/" + zmicro_location_3, "zmicro")

                # Crear gráfico 3D
                fig_3d_zmicro = z_audio_vis.plot_zmicro_3d_spectrum(
                    df_zmicro,
                    title=f"Evolución de espectro - ZMicro ({zmicro_location_3.title()})"
                )
                
                if fig_3d_zmicro is not None:
                    st.plotly_chart(fig_3d_zmicro, use_container_width=True)
                    st.caption("Gráfico 3D interactivo: Mediciones vs Frecuencia vs Magnitud (dB SPL)")
                else:
                    st.warning("No se pudo generar el gráfico 3D. Asegúrate de que Plotly esté instalado.")
                    
            except Exception as e:
                st.error(f"Error mostrando evolución espectral 3D del ZMicro: {e}")

    def _get_sound_pipeline(self, config: dict[str, Any]):
        service = st.session_state.get("monitoring_service")
        if not service:
            st.info("Selecciona primero una configuración desde el menú lateral.")
            return None

        sound_cfg = config.get("sonido")
        if not sound_cfg:
            st.warning("La configuración actual no incluye datos de sonido.")
            return None

        try:
            pipeline = service.acoustics(
                puntos_trabajo=config.get("timestamps", {}),
                sound_config=sound_cfg,
                legacy_config=config,
            )
            pipeline.run(force=False)
            return pipeline
        except Exception as exc:
            st.error(f"No se pudieron preparar los datos acústicos: {exc}")
            return None
