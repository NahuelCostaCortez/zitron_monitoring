"""Procesamiento de señales de audio y análisis acústico."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
import os
import re
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Constantes para procesamiento ZMicro
FREQUENCIA_MUESTREO = 24000  # Frecuencia de muestreo en Hz
SENSIBILIDAD_DBFS = -26      # Sensibilidad en dBFS del micrófono para 94 dB SPL
DB_SPL_REF = 94              # Nivel de referencia en dB SPL
MAX_DIGITAL_VAL = 2**23      # Valor digital máximo para 24 bits
ARCHIVOS_SONIDO_PERMITIDOS: set[str] = {"medidas_sonometro.csv", "medidas_zmicro.csv"}


def cleanup_location_files(directory: str, keep: set[str] | None = None) -> None:
    """Eliminar archivos CSV intermedios manteniendo únicamente los declarados en *keep*."""
    if keep is None:
        keep = set()
    if not os.path.isdir(directory):
        return
    for nombre in os.listdir(directory):
        if not nombre.lower().endswith(".csv"):
            continue
        if nombre in keep:
            continue
        ruta = os.path.join(directory, nombre)
        try:
            os.remove(ruta)
            logging.info("Archivo temporal eliminado: %s", ruta)
        except OSError as exc:
            logging.warning("No se pudo eliminar %s: %s", ruta, exc)

# --------------- Funciones auxiliares --------------
def parse_timestamp_to_seconds(timestamp: str) -> tuple[int, int | None]:
    """
    Parsear un timestamp en formato "MM:SS" o "MM:SS-MM:SS" y convertir a segundos.
    
    Parámetros:
    -----------
    timestamp : str
        Cadena en formato "MM:SS" (un único punto) o "MM:SS-MM:SS" (inicio-fin).
    
    Retorna:
    --------
    tuple[int, int | None]
        Tupla con (tiempo_inicio_segundos, tiempo_fin_segundos).
        Si solo hay un punto en el tiempo, tiempo_fin_segundos será None.
    
    Ejemplos:
    ---------
    >>> parse_timestamp_to_seconds("20:37")
    (1237, None)
    >>> parse_timestamp_to_seconds("20:37-21:13")
    (1237, 1273)
    """
    if "-" in timestamp:
        # Formato "MM:SS-MM:SS", dividir por guión
        parts = timestamp.split("-")
        if len(parts) != 2:
            raise ValueError(f"Formato de timestamp inválido: '{timestamp}'. Debe ser 'MM:SS' o 'MM:SS-MM:SS'")
        
        start_str, end_str = parts[0].strip(), parts[1].strip()
        
        # Convertir cada parte a segundos
        start_parts = start_str.split(":")
        end_parts = end_str.split(":")
        
        if len(start_parts) != 2 or len(end_parts) != 2:
            raise ValueError(f"Formato de timestamp inválido: '{timestamp}'. Debe ser 'MM:SS-MM:SS'")
        
        start_seconds = int(start_parts[0]) * 60 + int(start_parts[1])
        end_seconds = int(end_parts[0]) * 60 + int(end_parts[1])
        
        return start_seconds, end_seconds
    else:
        # Formato "MM:SS", solo un timestamp
        parts = timestamp.split(":")
        if len(parts) != 2:
            raise ValueError(f"Formato de timestamp inválido: '{timestamp}'. Debe ser 'MM:SS' o 'MM:SS-MM:SS'")
        
        start_seconds = int(parts[0]) * 60 + int(parts[1])
        return start_seconds, None


# --------------- Lectura de archivos --------------
def load_sonometer_data(location: str, path: str | None = None) -> pd.DataFrame:
    """
    Cargar datos de sonómetro para una ubicación específica (suelo o plataforma).

    Parámetros:
    -----------
    location : str
        Localización
    base_path : str | None
        Ruta base al directorio de datos. Si es None, utiliza la ruta relativa por defecto.
    
    Retorna:
    --------
    pd.DataFrame
        DataFrame con las mediciones del sonómetro.
    """
    try:
        return pd.read_excel(path, sheet_name=location)
    except Exception as e:
        logging.warning(f"Error al leer {path} (hoja '{location}'): {e}")
        return pd.DataFrame()



def load_processed_data(path: str, device: str) -> pd.DataFrame:
    """
    Cargar datos procesados del sonómetro para una ubicación específica.

    Parámetros:
    -----------
    path : str
        Ruta al directorio de datos procesados.

    device : str
        Dispositivo ('sonometro' o 'zmicro')

    Retorna:
    --------
    pd.DataFrame
        DataFrame con los datos procesados.
    """
    file_path = os.path.join(path, f"medidas_{device}.csv")
    return pd.read_csv(file_path)

def read_zmicro_data(filepath: str) -> Optional[np.ndarray]:
    """
    Leer archivo CSV de ZMicro y devolver los datos crudos.

    Parámetros:
    -----------
    filepath : str
        Ruta al archivo CSV de ZMicro.

    Retorna:
    --------
    np.ndarray | None
        Datos como arreglo de NumPy o None si ocurre un error.
    """
    try:
        # Leer el archivo CSV
        df = pd.read_csv(filepath, header=0)

        # El archivo puede tener la columna "DatoS:", "Datos:" o "Datos"
        if 'DatoS:' in df.columns:
            data = df['DatoS:'].values
        elif 'Datos:' in df.columns:
            data = df['Datos:'].values
        elif 'Datos' in df.columns:
            data = df['Datos'].values
        elif 'Frecuencia' in df.columns:
            return df['Frecuencia'].values, df['Amplitud SPL'].values
        else:
            logging.info(f"No hay ninguna columna encontrada en {filepath}")
            return None
    except Exception as e:
        logging.info(f"Error leyendo {filepath}: {e}")
        return None
    return data
# -------------------------------------------

# ------------- Procesamiento de archivos -------------
def extract_frequency(col_name):
    """Extraer valor de frecuencia numérico del nombre de la columna como 'LZeq 100 Hz' o 'LZeq 1,25 kHz'"""
    if 'LZeq' not in col_name:
        return None

    # Extraer la parte de frecuencia
    match = re.search(r'LZeq\s+([\d,\.]+)\s*(Hz|kHz)', col_name)
    if match:
        freq_str = match.group(1).replace(',', '.')  # Sustituir coma por punto para decimales
        freq_value = float(freq_str)
        unit = match.group(2)

        # Convertir kHz a Hz
        if unit == 'kHz':
            freq_value *= 1000
        
        return freq_value
    return None


def time_to_seconds(time_obj):
    """Convertir objeto datetime.time a segundos"""
    if pd.isna(time_obj):
        return 0
    return time_obj.hour * 3600 + time_obj.minute * 60 + time_obj.second


def process_sonometer_dataframe(data: pd.DataFrame) -> pd.DataFrame:    
    """
    Procesar el dataframe del sonómetro para reestructurarlo en formato largo con columnas de Tiempo, Frecuencia y dB.

    Parámetros:
    -----------
    data : pd.DataFrame
        DataFrame original del sonómetro con columnas de tiempo y frecuencia.

    Retorna:
    --------
    pd.DataFrame
        DataFrame reestructurado en formato largo.
    """

    # Obtener columnas de frecuencia
    freq_columns = [col for col in data.columns if 'LZeq' in col and 'Hz' in col]

    # Extraer valores de frecuencia para cada columna
    freq_mapping = {col: extract_frequency(col) for col in freq_columns}
    freq_mapping = {k: v for k, v in freq_mapping.items() if v is not None}

    logging.info("Procesando dataframe del sonómetro...")
    logging.info(f"\tSe encontraron {len(freq_mapping)} columnas de frecuencia (antes de filtrar)")
    logging.info(f"\tRango completo de frecuencias: {min(freq_mapping.values()):.1f} Hz a {max(freq_mapping.values()):.1f} Hz")

    # Filtrar frecuencias al rango de zmicro [50, 10000] Hz (inclusive)
    LOWER_HZ = 50.0
    UPPER_HZ = 10000.0

    # Mantener solo las entradas de mapeo dentro de la banda de frecuencia especificada
    freq_mapping_filtered = {k: v for k, v in freq_mapping.items() if LOWER_HZ <= v <= UPPER_HZ}

    freq_mapping = dict(sorted(freq_mapping_filtered.items(), key=lambda kv: kv[1]))  # sort by frequency

    if freq_mapping:
        logging.info(f"\tRango de frecuencia filtrado: {min(freq_mapping.values()):.1f} Hz a {max(freq_mapping.values()):.1f} Hz")

    # Calcular tiempo acumulativo
    data_copy = data.copy()
    # Convertir columna 'Tiempo transcurrido' a objetos de tiempo
    data_copy['Tiempo transcurrido'] = pd.to_datetime(data_copy['Tiempo transcurrido'], format='%H:%M:%S').dt.time
    # Ordenar por "Fecha/Hora de inicio" para asegurar el orden correcto
    data_copy = data_copy.sort_values('Fecha/Hora de inicio')
    # Convertir objetos de tiempo a segundos
    data_copy['Time_seconds'] = data_copy['Tiempo transcurrido'].apply(time_to_seconds)
    # Calcular tiempo acumulativo
    data_copy['Cumulative_Time'] = data_copy['Time_seconds'].cumsum()

    # Reshapear a formato largo (solo frecuencias dentro del rango permitido)
    rows = []
    for _, row in data_copy.iterrows():
        cumulative_time = row['Cumulative_Time']
        for col, freq in freq_mapping.items():
            db_value = row[col]
            if pd.notna(db_value):  # Only include non-null values
                rows.append({
                    'Time': cumulative_time,
                    'Freq': freq,
                    'dB': db_value
                })

    # Crear el nuevo dataframe
    df_long = pd.DataFrame(rows)

    # Ordenar por Tiempo y Frecuencia para mejor organización
    df_long = df_long.sort_values(['Time', 'Freq']).reset_index(drop=True)
    return df_long


def get_sonometer_point_data(data: pd.DataFrame, puntos_trabajo: dict[str, str], punto_deseado: str) -> pd.DataFrame:
    """
    Extraer datos del sonómetro para un punto de funcionamiento específico basado en los tiempos definidos en la configuración.

    Parámetros:
    -----------
    data : pd.DataFrame
        DataFrame con los datos del sonómetro.
    puntos_trabajo : dict[str, str]
        Diccionario que mapea nombres de puntos a timestamps en formato "MM:SS-MM:SS" (inicio-fin).
    punto_deseado : str
        Nombre del punto de funcionamiento deseado.

    Retorna:
    --------
    pd.DataFrame
        Datos filtrados del punto de funcionamiento deseado.
    """

    # Verificar que el punto deseado existe
    if punto_deseado not in puntos_trabajo:
        raise ValueError(f"Punto deseado '{punto_deseado}' no encontrado en puntos_trabajo.")
    
    # Obtener el timestamp del punto deseado
    timestamp = puntos_trabajo[punto_deseado]
    
    # Parsear el timestamp usando la función de utilidad
    start_time, end_time = parse_timestamp_to_seconds(timestamp)
    
    # Si no hay tiempo de fin, asumir 60 segundos de duración
    if end_time is None:
        end_time = start_time + 60
        logging.warning(f"Timestamp para '{punto_deseado}' no tiene formato 'MM:SS-MM:SS'. Asumiendo duración de 60 segundos.")

    # Extraer datos para el punto deseado
    point_data = data[(data["Time"] >= start_time) & (data["Time"] < end_time)]
    
    return point_data


def get_zmicro_point_data(df_zmicro: pd.DataFrame, zmicro_point: str) -> pd.DataFrame:
    """
    Obtener los datos de ZMicro para un punto de trabajo específico.

    Parámetros:
    -----------
    df_zmicro : pd.DataFrame
        DataFrame con los datos procesados de ZMicro.
    zmicro_point : str
        Nombre del punto de trabajo deseado.

    Retorna:
    --------
    pd.DataFrame
        DataFrame filtrado con los datos del punto de trabajo.
    """
    # Filtrar filas donde la columna "Punto" empiece con el nombre del punto de trabajo
    filtered_df = df_zmicro[df_zmicro['Punto'].str.startswith(zmicro_point)]
    return filtered_df


def process_and_save_zmicro_file(filepath: str, output_path: str, fs: int = 24000, save: bool = True) -> str:
    """
    Procesar un archivo ZMicro y guardar los datos procesados (FFT y tercio de octava) en un directorio especificado.

    Parámetros:
    -----------
    filepath : str
        Ruta del archivo CSV de ZMicro.
    output_path : str
        Carpeta donde se guardarán los datos procesados.
    fs : int
        Frecuencia de muestreo en Hz.

    Retorna:
    --------
    pd.DataFrame
        DataFrame con los datos procesados.
    """

    logging.info(f"Procesando y guardando el archivo: {filepath}")
    # Leer y procesar los datos
    data = read_zmicro_data(filepath)
    if data is None:
        raise ValueError(f"No se pudo leer los datos de {filepath}")
    if len(data) == 2: # esto significa que los datos no vienen en crudo, sino en 'Frecuencia' y 'Amplitud SPL'
        frequencies, magnitudes = data
    else:
        frequencies, magnitudes = calculate_fft(data, fs)
        if frequencies is None or magnitudes is None:
            raise ValueError(f"No se pudo calcular la FFT para {filepath}")

    freq_centers, band_values = third_octave_filter(frequencies, magnitudes)
    if freq_centers is None or band_values is None:
        raise ValueError(f"No se pudieron calcular las bandas de tercio de octava para {filepath}")

    # Asegurarse de que todos los arrays tengan la misma longitud rellenando los arrays más cortos con NaN
    max_length = max(len(frequencies), len(freq_centers))
    frequencies = np.pad(frequencies, (0, max_length - len(frequencies)), constant_values=np.nan)
    magnitudes = np.pad(magnitudes, (0, max_length - len(magnitudes)), constant_values=np.nan)
    freq_centers = np.pad(freq_centers, (0, max_length - len(freq_centers)), constant_values=np.nan)
    band_values = np.pad(band_values, (0, max_length - len(band_values)), constant_values=np.nan)

    # Guardar los datos procesados en un archivo CSV
    processed_df = pd.DataFrame({
        "Frequency (Hz)": frequencies,
        "FFT Magnitude (dB)": magnitudes,
        "Third-Octave Frequency (Hz)": freq_centers,
        "Third-Octave Magnitude (dB)": band_values
    })
    if save:
        processed_df.to_csv(output_path+"/"+os.path.basename(filepath), index=False)

    logging.info(f"Datos procesados guardados en: {output_path}")
    return processed_df


def process_save_audio_data(
    config,
    base_path: str,
    target_path: str,
    fs: int = FREQUENCIA_MUESTREO,
    force: bool = False,
):
    """
    Procesa y guarda los datos del sonómetro y de la ZMicro en un formato homogéneo:
    ----------|Frecuencia|--------|-----dB-----|
    tiempo 1--|---freq1--|--------|--valor dB--|
    tiempo 1--|---freq2--|--------|--valor dB--|

    Parámetros:
    -----------
    config : dict
        Diccionario de configuración de campaña.
    base_path : str
        Ruta base a los datos crudos.
    target_path : str
        Carpeta donde se almacenarán los datos procesados.
    """
    # Crear directorio de destino si no existe
    os.makedirs(target_path, exist_ok=True)
    if os.listdir(target_path) and not force:
        logging.info(
            "Se encontraron artefactos previos en %s; se reutilizarán a menos que force=True.",
            target_path,
        )

    # Puntos de trabajo y localizaciones
    locations = config["sonido"].get("localizaciones")

    # DATOS SONÓMETRO
    for loc in locations:
        logging.info(f"Procesando datos de sonómetro para la localización: {loc}")

        filename = "medidas_sonometro.xlsx"
        output_path = os.path.join(target_path+"/"+loc, filename.replace(".xlsx", ".csv"))

        # Si ya existe el archivo procesado, saltar
        if os.path.exists(output_path) and not force:
            continue

        # Si no, cargar y procesar
        df_sono = load_sonometer_data(loc, base_path + filename)
        if df_sono.empty:
            logging.warning(f"No se encontraron datos de sonómetro para la localización: {loc}")
            continue
        else:
            logging.info(f"Datos de sonómetro cargados para la localización: {loc}")
            df_sono = process_sonometer_dataframe(df_sono)
            # guardar datos procesados
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            df_sono.to_csv(output_path, index=False)
            logging.info(f"Datos del sonómetro procesados guardados en: {output_path}")

    # DATOS ZMICRO

    # Inicializar un diccionario dinámico para cada localización
    location_data = {loc: [] for loc in locations}

    for loc in locations:
        ficheros = [
            f for f in os.listdir(os.path.join(base_path, loc))
            if f.lower().endswith('.csv')
        ]
        output_path = os.path.join(target_path, loc)
        output_file = os.path.join(output_path, "medidas_zmicro.csv")

        if os.path.exists(output_file) and not force:
            logging.info("Datos ZMicro ya procesados para %s; omitiendo reprocesado.", loc)
            continue

        for archivo in ficheros:
            # crear directorio de salida si no existe
            os.makedirs(output_path, exist_ok=True)
            df = process_and_save_zmicro_file(base_path+loc+"/"+archivo, output_path, fs, save=False)

            # Crear columna 'Punto' para identificar cada punto de trabajo
            logging.info(f"Asignando punto de trabajo al archivo '{archivo}'")
            punto = [punto for punto in config['mapeado'].values() if punto in archivo][0] # buscar nombre del punto de acuerdo al nombre del fichero
            nombre_punto = [key for key, value in config['mapeado'].items() if value == punto][0] # buscar key para ponerle ese nombre a la columna 'Punto'
            logging.info(f"Asignado punto de trabajo '{nombre_punto}' al archivo '{archivo}'")
            df['Punto'] = [nombre_punto] * len(df)

            # Renombrar columnas si existen
            df = df.rename(columns={
                "Frequency (Hz)": "Freq",
                "FFT Magnitude (dB)": "dB",
                "Third-Octave Frequency (Hz)": "OctFreq",
                "Third-Octave Magnitude (dB)": "OctdB"
            })

            # Reordenar columnas (Punto primero)
            df = df[['Punto'] + [col for col in df.columns if col != 'Punto']]

            # guardar en diccionario
            location_data[loc].append(df)

    # Guardar resultados por localización
    for loc, dataframes in location_data.items():
        if dataframes:
            combined_df = pd.concat(dataframes, ignore_index=True)
            output_path = os.path.join(target_path, loc)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            output_file = os.path.join(output_path, "medidas_zmicro.csv")
            combined_df.to_csv(output_file, index=False)
            logging.info(f"Datos ZMicro agregados para {loc} guardados en: {output_file}")
        else:
            output_path = os.path.join(target_path, loc)
        cleanup_location_files(output_path, ARCHIVOS_SONIDO_PERMITIDOS)

    logging.info(f"Datos ZMicro procesados y guardados en: {target_path}")
# -------------------------------------------

# ------------- Procesamiento de datos -------------
def calculate_fft(data: np.ndarray, fs: int = FREQUENCIA_MUESTREO) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Calcular la FFT de los datos de ZMicro y convertir a dB SPL.

    Parámetros:
    -----------
    data : np.ndarray
        Serie de datos digitales.
    fs : int
        Frecuencia de muestreo en Hz.

    Retorna:
    --------
    tuple[np.ndarray | None, np.ndarray | None]
        Pares (frecuencias, magnitudes en dB SPL).
    """
    if data is None or len(data) == 0:
        return None, None

    # Normalización de datos (8 bits)
    c = data / (2**8)
    n_samples = len(data)

    # Array de frecuencias de 0 a la frecuencia de Nyquist
    frequencies = np.arange(n_samples/2+1) / n_samples * fs

    # Transformada de Fourier
    Y = np.fft.fft(c)
    P2 = abs(Y/n_samples)
    P1 = P2[0:int(n_samples/2+1)]

    # Convertir a dB SPL
    magnitudes_db = 20*np.log10(abs(P1)/((2**23)-1)) + 120

    return frequencies, magnitudes_db


def third_octave_bands(freq: np.ndarray, mag: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[list]]:
    """
    Filtrar los datos de frecuencia en bandas de tercio de octava.

    Parámetros:
    -----------
    freq : np.ndarray
        Frecuencias devueltas por `calculate_fft`.
    mag : np.ndarray
        Magnitudes en dB SPL devueltas por `calculate_fft`.

    Retorna:
    --------
    tuple[np.ndarray | None, list | None]
        Frecuencias centrales y valores en dB para cada banda.
    """
    if freq is None or mag is None:
        return None, None

    # Definir bandas de tercio de octava
    fcentre = 2**(np.arange(-18, 14)/3) * 10**3
    fd = 2**(1/6)
    fupper = fcentre * fd
    flower = fcentre / fd

    # Crear 32 listas vacías para las bandas
    bands = [[] for _ in range(32)]
    j = 0

    # Para cada frecuencia en el espectro, clasificar en bandas
    for i in range(len(freq)):
        a = mag[i]
        # Clasificar en la banda correspondiente
        while j < len(flower) - 1 and freq[i] > flower[j + 1]:
            j += 1
        if flower[j] <= freq[i] <= fupper[j]:
            bands[j].append(a)

    # Calcular el nivel total en cada banda
    v_bands = []
    for band in bands:
        if len(band) > 0:
            aux = 0
            for v in band:
                aux += 10**(0.1 * v)
            v_global = 10 * np.log10(aux)
            v_bands.append(v_global)
        else:
            v_bands.append(np.nan)  # Si no hay datos en la banda

    return fcentre, v_bands


def f_global(v_freq: list) -> float:
    """
    Calcular la suma ponderada de los valores en dB que aportan a una banda.

    Parámetros:
    -----------
    v_freq : list
        Valores individuales que contribuyen a la banda.

    Retorna:
    --------
    float
        Valor único que representa el total de dB de la banda.
    """
    aux = 0
    for v in v_freq:
        aux += 10**(0.1 * v)            # Convertir a escala lineal y sumar contribuciones de potencia en cada banda
    if aux > 0:
        v_global = 10 * np.log10(aux)       # Convertir de nuevo a dB
    else:
        v_global = float('-inf')  # Manejar el caso log10(0)
    return v_global

def third_octave_filter(freq: np.ndarray, mag: np.ndarray) -> Tuple[np.ndarray, list]:
    """
    Filtrar los datos de frecuencia en bandas de tercio de octava.

    Parámetros:
    -----------
    freq : np.ndarray
        Frecuencias devueltas por `convert_to_db_spl`.
    mag : np.ndarray
        Valores en dB SPL (salida `y_P1`).

    Retorna:
    --------
    tuple[np.ndarray, list]
        Frecuencias centrales de cada banda y valores de dB asociados.
    """
    # Definir bandas de tercio de octava
    fcentre = 2**(np.arange(-18, 14)/3) * 10**3
    fd = 2**(1/6)
    fupper = fcentre * fd
    flower = fcentre / fd

    # Crear 32 listas vacías para las bandas
    bands = [[] for _ in range(32)]
    j = 0

    # Para cada frecuencia en el espectro, clasificar en bandas
    for i in range(len(freq)):
        a = mag[i]  # Usando dB
        # Clasificar en la banda correspondiente
        while j < len(flower) - 1 and freq[i] > flower[j + 1]:
            j += 1  # Mover a la siguiente banda si la frecuencia excede el límite superior
        if flower[j] <= freq[i] <= fupper[j]:  # Verificar si la frecuencia está dentro de los límites de la banda
            bands[j].append(a)

    # En cada banda, calcular el nivel total en dB sumando las contribuciones de todas sus frecuencias.
    v_bands = [f_global(band) for band in bands]
    return fcentre, v_bands


def convert_to_db_spl(data_raw: np.ndarray, sampling_freq: int = 48000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convertir datos crudos a dB SPL utilizando la FFT.

    Parámetros:
    -----------
    data_raw : np.ndarray
        Datos digitales de entrada.
    sampling_freq : int
        Frecuencia de muestreo en Hz.

    Retorna:
    --------
    tuple[np.ndarray, np.ndarray]
        Eje de frecuencias y nivel de presión sonora en decibelios.
    """
    c = data_raw / (2**8)           # Normalización de los datos (8 bits)
    n_samples = len(data_raw)      # Los datos digitales (16384)

    # Array de frecuencias de 0 a la frecuencia de Nyquist
    xaxis = np.arange(n_samples/2+1) / n_samples * sampling_freq

    # Realizar la transformada de Fourier y seleccionar frecuencias positivas
    Y = np.fft.fft(c)
    P2 = abs(Y/n_samples)
    P1 = P2[0:int(n_samples/2+1)]

    # Convertir a decibelios de presión sonora
    y_P1 = 20*np.log10(abs(P1)/((2**23)-1)) + 120  # dB calculation
    return xaxis, y_P1


def calculate_dba(bands: list[float], frequencies: list[float]) -> float:
    """
    Calcular el valor de decibelios A ponderados (dBA) a partir de bandas de frecuencia.

    Parámetros:
    -----------
    bands : list[float]
        Valores en decibelios para cada banda de frecuencia.
    frequencies : list[float]
        Frecuencias centrales de las bandas.

    Retorna:
    --------
    float
        Valor de decibelios A ponderados (dBA).
    """
    # Factores de ponderación A para frecuencias estándar
    standard_frequencies = [
        50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000
    ]
    a_weighting = [
        -39.4, -33.2, -27.2, -21.4, -15.9, -10.5, -5.5, -1.2, 0.0, -1.2,
        -5.5, -10.5, -15.9, -21.4, -27.2, -33.2, -39.4
    ]

    # Hacer coincidir las frecuencias de entrada con las frecuencias estándar
    weighted_bands = []
    for freq, band in zip(frequencies, bands):
        if freq in standard_frequencies:
            index = standard_frequencies.index(freq)
            weighted_bands.append(10**((band + a_weighting[index]) / 10))

    # Sumar las bandas ponderadas en escala lineal y convertir de nuevo a dB
    total_power = sum(weighted_bands)
    if total_power > 0:
        dba_value = 10 * np.log10(total_power)
    else:
        dba_value = float('-inf')  # Manejar el caso en el que la potencia total es cero

    return dba_value
# -------------------------------------------
