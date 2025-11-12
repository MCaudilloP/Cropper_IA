# Pipeline de Segmentación y Recorte - Guía de Configuración

## ✅ Configuración Completada

Todas las dependencias y configuraciones han sido instaladas correctamente.

### Dependencias instaladas:
- ✅ Python 3.10.12
- ✅ TensorFlow 2.20.0
- ✅ Keras 3.11.3
- ✅ OpenCV 4.12.0
- ✅ NumPy 1.26.4
- ✅ Pandas 2.3.2
- ✅ tqdm 4.67.1
- ✅ ipykernel 7.1.0

### Modelo verificado:
- ✅ Archivo: `/home/carlos/Documents/croper_Opencv/transunet_3class.keras` (6.3MB)
- ✅ Input shape: (None, 256, 256, 3)
- ✅ Output shape: (1, 256, 256, 3)
- ✅ Modelo de 3 clases funcionando correctamente

### Archivos de prueba generados:
- `test_model.py` - Script de prueba del modelo
- `test_crop.jpg` - Ejemplo de recorte generado
- `test_mask.jpg` - Ejemplo de máscara generada
- `test_overlay.jpg` - Visualización de máscara sobre imagen original

## 📁 Estructura de Datos

Tu estructura de datos:
```
/home/carlos/Documents/data/crude/
├── batch_000001F/
│   ├── 20251106T080431055.jpg
│   ├── 20251106T080436675.jpg
│   └── ... (más imágenes)
├── batch_000002F/
├── batch_000003F/
└── ... (573 carpetas batch)
```

El notebook está configurado para procesar cada carpeta `batch_*` como un lote independiente.

## 🚀 Cómo Usar el Notebook

### 1. Abrir el notebook
```bash
cd /home/carlos/Documents/croper_Opencv
jupyter notebook segmentation_crop_pipeline.ipynb
```

### 2. Configuración básica (Celda 6)

Las configuraciones principales ya están ajustadas:

```python
# Ruta al modelo
MODEL_PATH = "/home/carlos/Documents/croper_Opencv/transunet_3class.keras"

# Directorios
INPUT_ROOT = "/home/carlos/Documents/data/crude"
OUTPUT_ROOT = "/home/carlos/Documents/croper_Opencv/output_crops"

# Modo de procesamiento
PROCESSING_MODE = "subfolders"  # Procesa cada batch_* como categoría

# Límite de carpetas a procesar (None = todas)
MAX_FILES_PER_FOLDER = None  # Cambiar a 10 para probar con 10 batches

# Configuración de recorte
CROP_PREFIX = "crop_"
MASK_THRESHOLD = 0.5
PADDING = 10
MIN_CROP_SIZE = 32
```

### 3. Ejecutar el pipeline

**Paso 1: Ejecutar celdas secuencialmente (celdas 1-8)**
- Imports
- Configuración
- Logging
- Funciones auxiliares
- Carga del modelo

**Paso 2: Probar con modo DRY-RUN (celda 20)**
- Verifica la estructura de salida sin procesar
- Estima cuántas imágenes se procesarán

**Paso 3: Desactivar DRY-RUN y ejecutar (celda 22)**
```python
# En celda 6, cambiar:
DRY_RUN = False

# Luego ejecutar celda 22
```

### 4. Resultados

El pipeline generará:
```
output_crops/
├── batch_000001F/
│   └── batch_000001F_processed_batch_000001F.zip
│       ├── crop_20251106T080431055.jpg
│       ├── crop_20251106T080436675.jpg
│       └── ...
├── batch_000002F/
│   └── ...
├── overlays/ (si SAVE_OVERLAY = True)
│   ├── batch_000001F/
│   │   └── overlay_batch_000001F.zip
│   └── ...
├── processing_report.csv  <- Registro detallado de cada imagen
└── process_log.txt         <- Log completo del proceso
```

## 📊 Archivos de Salida

### `processing_report.csv`
Contiene para cada imagen:
- `source`: Carpeta batch de origen
- `class`: Categoría (nombre del batch)
- `original_name`: Nombre del archivo original
- `crop_name`: Nombre del archivo recortado
- `xmin, ymin, xmax, ymax`: Coordenadas del bounding box
- `crop_width, crop_height`: Dimensiones del recorte
- `status`: OK, NO_MASK, TOO_SMALL, ERROR
- `message`: Descripción del resultado

### `process_log.txt`
Log detallado de todo el proceso con timestamps.

## ⚙️ Configuraciones Avanzadas

### Procesar solo algunos batches
```python
# Procesar solo los primeros 10 batches de cada carpeta
MAX_FILES_PER_FOLDER = 10
```

### Ajustar umbrales
```python
# Umbral de confianza de la máscara (0.0 - 1.0)
MASK_THRESHOLD = 0.5  # Aumentar para ser más estricto

# Tamaño mínimo del crop en píxeles
MIN_CROP_SIZE = 32  # Aumentar para descartar crops pequeños

# Padding alrededor del bounding box
PADDING = 10  # Aumentar para incluir más contexto
```

### Guardar overlays para debug
```python
SAVE_OVERLAY = True
OVERLAY_SAMPLE_RATE = 0.01  # 1% de las imágenes (aumentar para más muestras)
```

## 🔍 Debugging

### Ver resultados de una imagen específica
Usar la celda 28 (función `check_single_image()`):
```python
check_single_image("/home/carlos/Documents/data/crude/batch_000001F/20251106T080431055.jpg")
```

### Analizar resultados después de procesar
Ejecutar celda 24 (`analyze_results()`) para ver estadísticas por batch.

### Visualizar muestras
Descomentar y ejecutar celda 26:
```python
visualize_samples(n_samples_per_folder=5)
```

## ⚠️ Notas Importantes

1. **Procesamiento largo**: Con 573 carpetas batch, el procesamiento completo puede tardar varias horas.
   - Recomendación: Probar primero con `MAX_FILES_PER_FOLDER = 5`

2. **Espacio en disco**: Cada batch genera un archivo .zip con los crops.
   - Estimar ~70% del tamaño original por batch

3. **Memoria**: El modelo usa ~500MB de RAM durante inferencia.
   - No debería haber problemas con tu sistema

4. **GPU**: El modelo funciona en CPU. Si tienes GPU disponible, instalar CUDA puede acelerar el proceso.

## 🐛 Solución de Problemas

### Error: "Cannot reshape mask"
- Este error se solucionó. El código ahora redimensiona correctamente las máscaras.

### Error al cargar el modelo
- El notebook usa `compile=False` para carga solo de inferencia
- No se requieren las funciones de pérdida personalizadas

### No se generan crops
- Revisar `MASK_THRESHOLD`: puede estar muy alto
- Revisar `MIN_CROP_SIZE`: puede estar muy alto
- Verificar overlays para ver qué está detectando el modelo

## 📝 Próximos Pasos

1. **Probar con un batch**: Configurar `MAX_FILES_PER_FOLDER = 1` y ejecutar
2. **Revisar resultados**: Verificar los crops generados
3. **Ajustar parámetros**: Modificar umbrales según necesites
4. **Procesar todo**: Configurar `MAX_FILES_PER_FOLDER = None` y ejecutar completo

## 🎯 Resumen de Cambios Realizados

1. ✅ Eliminada dependencia de variable `CLASSES`
2. ✅ Agregado soporte para procesar directorios con imágenes (no solo .zip/.tar)
3. ✅ Configurado carga del modelo con `compile=False`
4. ✅ Ajustado pipeline para tu estructura de carpetas batch_*
5. ✅ Probado y verificado funcionamiento con imagen de muestra

---

**Todo está listo para usar!** 🚀

Puedes comenzar abriendo el notebook y ejecutando las celdas secuencialmente.
