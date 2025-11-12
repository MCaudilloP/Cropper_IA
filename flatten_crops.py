#!/usr/bin/env python3
"""
Script para juntar todos los crops de diferentes batches en una sola carpeta.
"""

import shutil
from pathlib import Path

def flatten_crops(crops_root, output_dir):
    """
    Junta todos los crops de diferentes batches en una sola carpeta.

    Args:
        crops_root: Directorio con subdirectorios batch_* que contienen crops
        output_dir: Directorio de salida donde se copiarán todos los crops
    """
    crops_root = Path(crops_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    errors = 0

    print(f"📁 Buscando crops en: {crops_root}")
    print(f"💾 Copiando a: {output_dir}\n")

    # Iterar sobre todos los batch_*
    for batch_dir in sorted(crops_root.iterdir()):
        if not batch_dir.is_dir() or not batch_dir.name.startswith('batch_'):
            continue

        print(f"📂 Procesando {batch_dir.name}...")
        batch_copied = 0

        # Copiar todas las imágenes del batch
        for img_path in sorted(batch_dir.glob("*.*")):
            if img_path.name.startswith('.'):
                continue

            try:
                # Copiar a la carpeta de salida con el mismo nombre
                dest_path = output_dir / img_path.name
                shutil.copy2(img_path, dest_path)
                copied += 1
                batch_copied += 1

            except Exception as e:
                print(f"   ❌ Error copiando {img_path.name}: {e}")
                errors += 1

        print(f"   ✅ {batch_copied} crops copiados\n")

    print("="*60)
    print(f"✅ Total copiados: {copied}")
    print(f"❌ Errores: {errors}")
    print(f"💾 Crops en: {output_dir}")
    print("="*60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description='Junta todos los crops de diferentes batches en una sola carpeta'
    )
    parser.add_argument(
        '--input',
        default='/home/carlos/Documents/data/data_reinforsment/mau',
        help='Directorio con los crops organizados por batch (default: data/data_reinforsment/mau)'
    )
    parser.add_argument(
        '--output',
        default='/home/carlos/Documents/data/data_reinforsment/overlay_crops',
        help='Directorio donde juntar todos los crops (default: data/data_reinforsment/overlay_crops)'
    )

    args = parser.parse_args()

    flatten_crops(
        crops_root=args.input,
        output_dir=args.output
    )
