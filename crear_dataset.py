"""
GENERADOR DE DATASET DE COLORES - COMPLETO
Ejecuta: python crear_dataset_completo.py
Genera 5000 imágenes balanceadas en 2-3 minutos
"""

from PIL import Image, ImageDraw
import numpy as np
import os
import random

# 10 Colores con variaciones de tonos
COLORES = {
    'rojo': [(255,0,0), (220,20,60), (178,34,34), (139,0,0), (205,92,92)],
    'azul': [(0,0,255), (0,0,139), (30,144,255), (0,191,255), (70,130,180)],
    'verde': [(0,255,0), (0,128,0), (34,139,34), (50,205,50), (144,238,144)],
    'amarillo': [(255,255,0), (255,215,0), (255,255,224), (238,232,170), (189,183,107)],
    'naranja': [(255,165,0), (255,140,0), (255,69,0), (255,127,80), (255,99,71)],
    'morado': [(128,0,128), (138,43,226), (148,0,211), (153,50,204), (186,85,211)],
    'rosa': [(255,192,203), (255,105,180), (219,112,147), (255,20,147), (255,182,193)],
    'negro': [(0,0,0), (20,20,20), (40,40,40), (60,60,60), (80,80,80)],
    'blanco': [(255,255,255), (250,250,250), (245,245,245), (240,240,240), (235,235,235)],
    'gris': [(128,128,128), (169,169,169), (105,105,105), (192,192,192), (158,158,158)]
}

IMG_SIZE = 224
IMGS_POR_COLOR = 500  # Total por color

def crear_carpetas():
    """Crea estructura de carpetas"""
    base = 'dataset_colores'
    for split in ['train', 'val', 'test']:
        for color in COLORES.keys():
            path = os.path.join(base, split, color)
            os.makedirs(path, exist_ok=True)
    print(f"✅ Estructura creada: {base}/")
    return base

def generar_solido_con_ruido(color_rgb):
    """Genera imagen de color sólido con variación de ruido"""
    img_array = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    
    for i in range(IMG_SIZE):
        for j in range(IMG_SIZE):
            r = max(0, min(255, color_rgb[0] + np.random.randint(-25, 25)))
            g = max(0, min(255, color_rgb[1] + np.random.randint(-25, 25)))
            b = max(0, min(255, color_rgb[2] + np.random.randint(-25, 25)))
            img_array[i, j] = [r, g, b]
    
    return Image.fromarray(img_array)

def generar_solido_uniforme(color_rgb):
    """Genera imagen de color sólido uniforme"""
    img = Image.new('RGB', (IMG_SIZE, IMG_SIZE), color_rgb)
    return img

def generar_degradado(color_rgb, direccion='horizontal'):
    """Genera degradado del color"""
    img = Image.new('RGB', (IMG_SIZE, IMG_SIZE))
    draw = ImageDraw.Draw(img)
    
    if direccion == 'horizontal':
        for x in range(IMG_SIZE):
            factor = x / IMG_SIZE
            r = int(color_rgb[0] * (0.3 + factor * 0.7))
            g = int(color_rgb[1] * (0.3 + factor * 0.7))
            b = int(color_rgb[2] * (0.3 + factor * 0.7))
            draw.line([(x, 0), (x, IMG_SIZE)], fill=(r, g, b))
    else:  # vertical
        for y in range(IMG_SIZE):
            factor = y / IMG_SIZE
            r = int(color_rgb[0] * (0.3 + factor * 0.7))
            g = int(color_rgb[1] * (0.3 + factor * 0.7))
            b = int(color_rgb[2] * (0.3 + factor * 0.7))
            draw.line([(0, y), (IMG_SIZE, y)], fill=(r, g, b))
    
    return img

def generar_con_forma(color_rgb, forma='circulo'):
    """Genera imagen con forma geométrica"""
    # Fondo con variación
    bg_color = tuple([max(0, c - 50) for c in color_rgb])
    img = Image.new('RGB', (IMG_SIZE, IMG_SIZE), bg_color)
    draw = ImageDraw.Draw(img)
    
    if forma == 'circulo':
        margen = 30
        draw.ellipse([(margen, margen), (IMG_SIZE-margen, IMG_SIZE-margen)], 
                     fill=color_rgb)
    elif forma == 'rectangulo':
        margen = 40
        draw.rectangle([(margen, margen), (IMG_SIZE-margen, IMG_SIZE-margen)], 
                       fill=color_rgb)
    
    return img

def generar_textura(color_rgb):
    """Genera textura con el color"""
    img_array = np.ones((IMG_SIZE, IMG_SIZE, 3)) * np.array(color_rgb)
    noise = np.random.randint(-40, 40, size=(IMG_SIZE, IMG_SIZE, 3))
    img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(img_array)

def main():
    print("\n" + "="*70)
    print("🎨 GENERADOR DE DATASET DE COLORES BALANCEADO")
    print("="*70)
    
    base_dir = crear_carpetas()
    
    # Distribución train/val/test
    splits_cantidad = {
        'train': int(IMGS_POR_COLOR * 0.7),   # 350 imgs
        'val': int(IMGS_POR_COLOR * 0.15),     # 75 imgs
        'test': int(IMGS_POR_COLOR * 0.15)     # 75 imgs
    }
    
    tipos_generacion = [
        generar_solido_con_ruido,
        generar_solido_uniforme,
        lambda c: generar_degradado(c, 'horizontal'),
        lambda c: generar_degradado(c, 'vertical'),
        lambda c: generar_con_forma(c, 'circulo'),
        lambda c: generar_con_forma(c, 'rectangulo'),
        generar_textura
    ]
    
    total_generadas = 0
    
    for color_nombre, tonos in COLORES.items():
        print(f"\n📦 Generando {color_nombre.upper()}...")
        
        for split, cantidad in splits_cantidad.items():
            print(f"   {split}: ", end='', flush=True)
            
            for i in range(cantidad):
                # Seleccionar tono aleatorio
                tono = tonos[i % len(tonos)]
                
                # Seleccionar tipo de generación aleatorio
                tipo_func = tipos_generacion[i % len(tipos_generacion)]
                
                # Generar imagen
                img = tipo_func(tono)
                
                # Guardar
                filename = f"{color_nombre}_{split}_{i:04d}.jpg"
                filepath = os.path.join(base_dir, split, color_nombre, filename)
                img.save(filepath, quality=95)
                
                total_generadas += 1
                
                # Mostrar progreso
                if (i + 1) % 50 == 0:
                    print(f"{i+1}", end=' ', flush=True)
            
            print(f"✅ {cantidad} imgs")
    
    print("\n" + "="*70)
    print(f"🎉 ¡DATASET COMPLETO!")
    print(f"📊 Total: {total_generadas} imágenes generadas")
    print(f"📂 Ubicación: {os.path.abspath(base_dir)}")
    print("="*70)
    
    # Verificar distribución
    print("\n🔍 VERIFICACIÓN DE BALANCE:")
    print("-"*70)
    for split in ['train', 'val', 'test']:
        print(f"\n{split.upper()} ({splits_cantidad[split]} imgs por color):")
        for color in COLORES.keys():
            path = os.path.join(base_dir, split, color)
            num_imgs = len([f for f in os.listdir(path) if f.endswith('.jpg')])
            print(f"  {color:12s}: {num_imgs:4d} imágenes {'✅' if num_imgs > 0 else '❌'}")
    
    print("\n" + "="*70)
    print("✅ PRÓXIMOS PASOS:")
    print("1. Comprime la carpeta: dataset_colores.zip")
    print("2. Súbela a Google Drive")
    print("3. Usa el notebook de Colab para entrenar")
    print("="*70 + "\n")

if __name__ == '__main__':
    main()