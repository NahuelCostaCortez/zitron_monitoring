"""Helpers de entrada/salida para la configuración de campañas y el acceso a datos."""

from __future__ import annotations

import os
from glob import glob
from pathlib import Path
from typing import Any

import pandas as pd

from zitron_monitoring.core.config import CampaignConfig, DatasetSpec, LoadOptions
from zitron_monitoring.constants import VIBRATIONS_DATASET, ACOUSTIC_SONOMETER_DATASET
from zitron_monitoring.utils import CONDITION_MAP


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

def list_files(directory: Path, pattern: str) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(directory.glob(pattern))

def load_campaign_config(path: str | Path) -> dict[str, Any]:
    """Cargar un archivo de configuración YAML que describa un ensayo."""
    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyYAML es requerido para cargar configuraciones. Ejecuta 'pip install -r requirements.txt'."
        ) from exc
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handler:
        config = yaml.safe_load(handler)
        # Add root to root_path in config
        if "root_path" in config:
            config['root_path'] = str(config_path.parent.parent.parent / config['root_path'])
    if not isinstance(config, dict):
        raise TypeError("El archivo de configuración debe contener un objeto tipo diccionario.")
    return config


def build_campaign_from_config(config: dict[str, Any], *, source_path: str | Path | None = None) -> CampaignConfig:
    """Crear un CampaignConfig a partir del diccionario legado de configuración."""
    if "root_path" not in config:
        raise KeyError("La configuración debe definir 'root_path'.")
    root_path = Path(config["root_path"]).resolve()
    datasets: dict[str, DatasetSpec] = {}
    vib_cfg = config.get("vibraciones") or {}
    vib_data = vib_cfg.get("datos")
    vib_dir = vib_cfg.get("path", "")
    if vib_data:
        dataset_path = (root_path / vib_dir / vib_data).resolve()
        datasets[VIBRATIONS_DATASET] = DatasetSpec(
            name=VIBRATIONS_DATASET,
            path=dataset_path,
            load=LoadOptions(format=vib_cfg.get("formato", "auto")),
            description="Series temporales de vibraciones",
        )
    spectra_file = vib_cfg.get("espectros")
    if spectra_file:
        spectra_path = (root_path / vib_dir / spectra_file).resolve()
        datasets["vibrations_spectra"] = DatasetSpec(
            name="vibrations_spectra",
            path=spectra_path,
            load=LoadOptions(format="auto"),
            description="Espectros de frecuencia de vibraciones",
        )
    sonido_cfg = config.get("sonido") or {}
    sonido_dir = sonido_cfg.get("path")
    if sonido_dir:
        sonometro_file = sonido_cfg.get("archivo_sonometro", "medidas_sonometro.xlsx")
        sonometro_path = (root_path / sonido_dir / sonometro_file).resolve()
        datasets[ACOUSTIC_SONOMETER_DATASET] = DatasetSpec(
            name=ACOUSTIC_SONOMETER_DATASET,
            path=sonometro_path,
            load=LoadOptions(format=sonido_cfg.get("formato", "auto")),
            description="Libro de mediciones del sonómetro",
        )

    name = config.get("name")
    if not name:
        if source_path:
            name = Path(source_path).stem
        else:
            name = "campaign"
    return CampaignConfig(name=name, root_path=root_path, datasets=datasets, metadata=config)

def load_vibrations(data_path: str, filename: str, sheet_name: str=0, header: int=0) -> pd.DataFrame:
    """Cargar conjunto de datos de series temporales."""
    data_path = data_path + filename
    return pd.read_excel(data_path, sheet_name=sheet_name, header=header)

def extract_comments(text: str) -> list[str]:
    comments: list[str] = []
    if not text:
        return comments
    for line in text.splitlines():
        hash_pos = line.find("#")
        if hash_pos != -1:
            comment = line[hash_pos + 1 :]
            comments.append(comment.rstrip())
    return comments

def load_vibration_files(file_list, file_prefix, freq_col, value_col, vibration_path):
    """Cargar y procesar archivos de vibración (speed o accel)"""
    data_dict = {}
    for file_name in file_list:
        condition = file_name.replace(f'{file_prefix}_', '').split(' ')[0].split('.')[0]
        if condition in CONDITION_MAP:
            try:
                file_path = f"{vibration_path}{file_name}"
                df = pd.read_csv(file_path, sep=';')
                # Convertir a numérico y eliminar NaNs
                df[freq_col] = pd.to_numeric(df[freq_col], errors='coerce')
                df[value_col] = pd.to_numeric(df[value_col], errors='coerce')
                df = df.dropna()
                
                if condition not in data_dict:
                    data_dict[condition] = []
                data_dict[condition].append(df)
            except Exception as e:
                print(f"Error loading {file_name}: {e}")
                continue
    return data_dict

def convert_16bit_complement(value):
    """Convierte valores en complemento a 2 de 16 bits a enteros con signo"""
    if value > 32767:  # Si es mayor que 2^15 - 1, es negativo
        return value - 65536
    return value

def process_plc_file(filepath):
    """
    Carga un archivo CSV del PLC y procesa los datos:
    - Divide por 10 todos los valores excepto VSD VELOCIDAD RPM
    - Convierte valores en complemento a 2 de 16 bits
    """
    # Leer CSV con separador punto y coma
    df = pd.read_csv(filepath, sep=';')
    
    # Aplicar conversión de complemento a 2 a todas las columnas numéricas
    numeric_cols = df.columns[1:]  # Todas excepto timestamp
    for col in numeric_cols:
        df[col] = df[col].apply(convert_16bit_complement)
    
    # Dividir por 10 todas las columnas excepto timestamp y VSD VELOCIDAD RPM
    cols_to_divide = [col for col in numeric_cols if 'RPM' not in col]
    df[cols_to_divide] = df[cols_to_divide] / 10.0
    
    return df

def _load_variador_from_excel(path_variador: str) -> tuple[list[float], list[float], list[float], list[float], list[float], list[float]]:
    """Leer mediciones del variador desde un libro Excel cuando no existen CSV."""
    xlsx_files = glob(os.path.join(path_variador, "*.xlsx"))
    if not xlsx_files:
        return [], [], [], [], [], []

    velocidades: list[float] = []
    tensiones: list[float] = []
    consumos: list[float] = []
    potencias: list[float] = []
    frecuencias: list[float] = []
    rpms: list[float] = []

    try:
        workbook = pd.read_excel(xlsx_files[0], sheet_name=None, header=1, usecols="B:H")
    except Exception as exc:
        print(f"No se pudo leer {xlsx_files[0]}: {exc}")
        return velocidades, tensiones, consumos, potencias, frecuencias, rpms

    for _, sheet in workbook.items():
        try:
            velocidades.append(float(sheet['%Velocidad'].iloc[0]))
            tensiones.append(float(sheet['Tension'].iloc[0]))
            consumos.append(float(sheet['Consumo'].iloc[0]))
            potencias.append(float(sheet['Potencia'].iloc[0]))
            frecuencias.append(float(sheet['Frecuencia'].iloc[0]))
            rpms.append(float(sheet['RPM'].iloc[0]))
        except (KeyError, IndexError, ValueError):
            continue

    return velocidades, tensiones, consumos, potencias, frecuencias, rpms


def load_variador_files(path_variador: str) -> tuple[list[float], list[float], list[float], list[float], list[float], list[float]]:
    """Cargar y procesar todos los archivos del variador en el directorio dado."""
    csv_files = glob(os.path.join(path_variador, "*.csv"))

    velocidades: list[float] = []
    tensiones: list[float] = []
    consumos: list[float] = []
    potencias: list[float] = []
    frecuencias: list[float] = []
    rpms: list[float] = []

    if csv_files:
        for csv_file in sorted(csv_files):
            if 'readme' in csv_file.lower():
                continue
            df = process_plc_file(csv_file)
            velocidades.append(df['VSD VELOCIDAD %'].mean())
            tensiones.append(df['VSD TENSION'].mean())
            consumos.append(df['VSD CONSUMO'].mean())
            potencias.append(df['VSD POTENCIA'].mean())
            frecuencias.append(df['VSD FRECUENCIA'].mean())
            rpms.append(df['VSD VELOCIDAD RPM'].mean())
    else:
        return _load_variador_from_excel(path_variador)

    return velocidades, tensiones, consumos, potencias, frecuencias, rpms

def load_frequency_sheets(config: dict[str, Any], key: str = "frequency_spectra") -> dict[str, pd.DataFrame]:
    """Load all sheets from the frequency spectra workbook for the campaign."""
    # Obtener la ruta desde la configuración
    if key not in config:
        raise KeyError(f"La clave '{key}' no está en la configuración.")
    
    data_file = config[key]
    # Construir la ruta completa basándose en el patrón de load_vibrations
    # Asumiendo que la ruta está relativa a DEFAULT_DATA_DIR
    if isinstance(data_file, str):
        data_path = Path(data_file) if Path(data_file).is_absolute() else DEFAULT_DATA_DIR / data_file
    else:
        data_path = Path(data_file)
    
    return pd.read_excel(data_path, sheet_name=None, header=2)


__all__ = [
    "DEFAULT_DATA_DIR",
    "list_files",
    "load_campaign_config",
    "build_campaign_from_config",
    "load_frequency_sheets",
    "load_vibrations",
    "extract_comments",
    "load_vibration_files",
]
