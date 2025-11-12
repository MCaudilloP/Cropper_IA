# Configuración del Modelo TransUNet

Este directorio contiene todos los archivos necesarios para cargar y ejecutar el modelo de segmentación TransUNet.

## Archivos del Modelo

### Arquitectura
- **transunet.py**: Define la arquitectura del modelo TransUNet con encoder-decoder + transformer
- **save_model.py**: Funciones para guardar modelos (referencia del entrenamiento)

### Modelo Entrenado
- **transunet_3class.keras**: Modelo entrenado con 3 clases de segmentación
  - Input: (256, 256, 3) - Imágenes RGB de 256x256
  - Output: (256, 256, 3) - Máscaras de 3 canales (multiclase)

### Scripts de Prueba
- **test_model.py**: Script para probar que el modelo carga y funciona correctamente

## Cómo usar en el Notebook

El notebook ya está configurado para:

1. **Importar la arquitectura** (celda de imports):
```python
from transunet import build_transunet, conv_block, transformer_block
```

2. **Cargar el modelo** (celda de carga del modelo):
```python
custom_objects = {
    'dice_loss': dice_loss,
    'dice_coef': dice_coef,
    'build_transunet': build_transunet,
    'conv_block': conv_block,
    'transformer_block': transformer_block,
}

model = keras.models.load_model(
    MODEL_PATH,
    custom_objects=custom_objects,
    compile=False  # Solo para inferencia
)
```

## Verificación

Para verificar que todo funciona:
```bash
source .venv/bin/activate
python3 test_model.py
```

Esto debería:
- ✅ Cargar el modelo correctamente
- ✅ Procesar una imagen de prueba
- ✅ Generar máscara de segmentación
- ✅ Calcular bounding box
- ✅ Guardar visualizaciones en: test_crop.jpg, test_overlay.jpg, test_mask.jpg

## Notas Importantes

- El modelo se carga con `compile=False` porque solo se usa para inferencia
- Se requiere TensorFlow 2.20.0+ y Keras 3.12.0+
- El modelo usa GPU automáticamente si está disponible
