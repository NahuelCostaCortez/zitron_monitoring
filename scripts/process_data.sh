#!/bin/bash

# Directorio donde están los archivos de configuración
CONFIG_DIR="configs/gemelos"

# Comprobar si el directorio existe para evitar errores
if [ ! -d "$CONFIG_DIR" ]; then
  echo "Error: El directorio $CONFIG_DIR no existe."
  exit 1
fi

# Iterar sobre cada archivo .yaml en la carpeta
for config_file in "$CONFIG_DIR"/*.yaml; do
  
  echo "----------------------------------------------------------"
  echo "Procesando: $config_file"
  echo "----------------------------------------------------------"

  # Ejecutar el comando usando la variable del archivo actual
  python3 scripts/process_campaign_data.py \
    --config "$config_file" \
    --domains vibrations sonido \
    --force

done

echo "Proceso finalizado para todos los archivos en $CONFIG_DIR."