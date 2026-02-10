"""Dashboard de gases."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class GasDashboard:
    """Clase para renderizar el dashboard de gases."""

    def render(self, config: dict = None) -> None:
        """Renderizar el panel de análisis de gases."""
        root_path = config.get("root_path")
        file_rel = config.get("gases", {}).get("file")
        if not root_path or not file_rel:
            st.info("La configuración no contiene el archivo de gases.")
            return

        file_path = Path(root_path) / file_rel
        file_path = file_path.resolve()

        try:
            # Leer el archivo CSV
            df_gases = pd.read_csv(file_path)
            
            # Mostrar información básica
            st.markdown("---")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total de mediciones", len(df_gases))
            with col2:
                st.metric("Variables medidas", len(df_gases.columns) - 2)  # Excluyendo Imagen y Hora
            with col3:
                if 'Hora (últ. actualización)' in df_gases.columns:
                    st.metric("Duración", f"{len(df_gases)} lecturas")
            
            # Tabs para diferentes visualizaciones
            tab1, tab2, tab3 = st.tabs(["📋 Datos Crudos", "📈 Evolución Temporal", "📊 Estadísticas"])
            
            with tab1:            
                st.dataframe(df_gases, use_container_width=True)
        
            with tab2:            
                # Selector de variables a visualizar
                gas_variables = [col for col in df_gases.columns 
                               if col not in ['Imagen', 'Hora (últ. actualización)']]
                
                selected_vars = st.multiselect(
                    "Selecciona variables a visualizar:",
                    options=gas_variables,
                    default=gas_variables[:3] if len(gas_variables) >= 3 else gas_variables
                )
                
                if selected_vars:
                    # Crear gráfico de evolución temporal
                    fig, axes = plt.subplots(len(selected_vars), 1, figsize=(12, 4 * len(selected_vars)))
                    
                    if len(selected_vars) == 1:
                        axes = [axes]
                    
                    for idx, var in enumerate(selected_vars):
                        axes[idx].plot(range(len(df_gases)), df_gases[var], marker='o', linestyle='-', alpha=0.7)
                        axes[idx].set_xlabel('Medición #')
                        axes[idx].set_ylabel(var)
                        axes[idx].set_title(f'Evolución de {var}')
                        axes[idx].grid(True, alpha=0.3)
                        
                        # Añadir línea de promedio
                        mean_val = df_gases[var].mean()
                        axes[idx].axhline(y=mean_val, color='r', linestyle='--', 
                                         label=f'Promedio: {mean_val:.2f}', alpha=0.5)
                        axes[idx].legend()
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
                else:
                    st.warning("Selecciona al menos una variable para visualizar")
            
            with tab3:            
                # Calcular estadísticas para variables numéricas
                numeric_cols = df_gases.select_dtypes(include=[np.number]).columns
                
                if len(numeric_cols) > 0:
                    stats_df = df_gases[numeric_cols].describe().T
                    stats_df = stats_df.round(2)
                    
                    st.dataframe(stats_df, use_container_width=True)
                    
                    # Visualización de distribuciones
                    st.markdown("### Distribución de Variables")
                    
                    selected_var_dist = st.selectbox(
                        "Selecciona variable para ver distribución:",
                        options=numeric_cols.tolist()
                    )
                    
                    if selected_var_dist:
                        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
                        
                        # Histograma
                        ax1.hist(df_gases[selected_var_dist].dropna(), bins=20, 
                                edgecolor='black', alpha=0.7)
                        ax1.set_xlabel(selected_var_dist)
                        ax1.set_ylabel('Frecuencia')
                        ax1.set_title(f'Histograma de {selected_var_dist}')
                        ax1.grid(True, alpha=0.3)
                        
                        # Box plot
                        ax2.boxplot(df_gases[selected_var_dist].dropna())
                        ax2.set_ylabel(selected_var_dist)
                        ax2.set_title(f'Box Plot de {selected_var_dist}')
                        ax2.grid(True, alpha=0.3)
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                else:
                    st.warning("No se encontraron variables numéricas para análisis estadístico")
                    
        except Exception as e:
            st.error(f"Error al cargar o procesar los datos de gases: {e}")
            st.exception(e)
