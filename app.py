"""
DETECTOR DE COLORES MULTI-OBJETO - VERSIÓN MEJORADA
Detecta múltiples objetos y sus colores simultáneamente
"""

from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
from tensorflow import keras
import threading
import os
import time
import json
import base64
from PIL import Image
from io import BytesIO

app = Flask(__name__)

# ============================================
# CONFIGURACIÓN
# ============================================

MODELO_PATH = 'mejor_modelo.h5'
IMG_SIZE = 224
USAR_CAMARA_NORMAL = True
DROIDCAM_URL = "http://192.168.0.101:4747/video"

# Variables globales
model = None
COLORES_MODELO = []
camera = None
camera_activa = False
estadisticas = {}
total_detecciones = 0
lock = threading.Lock()

# ⭐ NUEVA: Última detección múltiple
ultima_deteccion_multiple = {
    'objetos': [],  # Lista de {color, confianza}
    'timestamp': 0
}

# ============================================
# RANGOS HSV PARA DETECCIÓN DE COLORES (⭐ MEJORADOS)
# ============================================
RANGOS_HSV = {
    'rojo': [(0, 100, 100), (10, 255, 255), (170, 100, 100), (180, 255, 255)],
    'amarillo': [(20, 80, 80), (35, 255, 255)],  # ⭐ Rango más específico
    'verde': [(35, 40, 40), (85, 255, 255)],  # ⭐ RANGO MÁS AMPLIO para verdes oscuros/brillantes
    'azul': [(90, 100, 100), (130, 255, 255)],
    'naranja': [(8, 100, 100), (20, 255, 255)],  # ⭐ Separar mejor de amarillo
    'morado': [(130, 50, 50), (160, 255, 255)],
    'rosa': [(145, 50, 100), (170, 255, 255)],
    'negro': [(0, 0, 0), (180, 255, 50)],
    'blanco': [(0, 0, 200), (180, 30, 255)],  # ⭐ Umbral más alto para blancos puros
    'gris': [(0, 0, 50), (180, 30, 200)]
}

# ============================================
# CARGAR MODELO Y CLASES
# ============================================

def cargar_clases():
    """Carga el orden de clases"""
    global COLORES_MODELO, estadisticas
    
    COLORES_MODELO = [
        "amarillo", "azul", "blanco", "gris", "morado",
        "naranja", "negro", "rojo", "rosa", "verde"
    ]
    
    print(f"✅ {len(COLORES_MODELO)} clases configuradas")
    estadisticas = {color: 0 for color in COLORES_MODELO + ["desconocido"]}
    return True

def cargar_modelo():
    """Carga el modelo entrenado"""
    global model
    try:
        if not os.path.exists(MODELO_PATH):
            print(f"❌ ERROR: No se encontró '{MODELO_PATH}'")
            return False
        
        print(f"📥 Cargando modelo desde: {MODELO_PATH}")
        model = keras.models.load_model(MODELO_PATH, compile=False)
        print("✅ Modelo cargado correctamente")
        cargar_clases()
        return True
    except Exception as e:
        print(f"❌ Error cargando modelo: {e}")
        return False

# ============================================
# CONEXIÓN CON CÁMARA
# ============================================

def iniciar_camara():
    """Inicia DroidCam"""
    global camera
    
    if USAR_CAMARA_NORMAL:
        print("🔍 Buscando DroidCam como cámara virtual...")
        for i in range(1, 5):
            print(f"   Probando índice {i}...", end=" ")
            camera = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            time.sleep(0.5)
            
            if camera.isOpened():
                ret, frame = camera.read()
                if ret and frame is not None:
                    width, height = frame.shape[1], frame.shape[0]
                    print(f"✅ {width}x{height}")
                    if width >= 640 and height >= 480:
                        print(f"   🎉 DroidCam encontrada (índice {i})")
                        break
                    else:
                        camera.release()
                        camera = None
                else:
                    print("❌")
                    camera.release()
                    camera = None
            else:
                print("❌")
                camera = None
        
        if camera is None:
            print("\n⚠ No se encontró DroidCam")
            return False
    else:
        print(f"📱 Conectando por IP: {DROIDCAM_URL}")
        camera = cv2.VideoCapture(DROIDCAM_URL)
        time.sleep(1)
        if not camera.isOpened():
            print("❌ No se pudo conectar por IP")
            return False
    
    try:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        camera.set(cv2.CAP_PROP_FPS, 30)
        print("✅ Resolución: 1280x720 @ 30fps")
    except:
        print("⚠ Usando resolución predeterminada")
    
    return True

# ============================================
# ⭐ DETECCIÓN MÚLTIPLE DE OBJETOS POR COLOR
# ============================================

def detectar_objetos_por_color(frame, limite_profundidad=True):
    """
    Detecta múltiples objetos en el frame y clasifica su color
    limite_profundidad: Si True, solo detecta objetos en primer plano (50-80cm)
    Retorna: lista de {color, bbox, confianza}
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, w = frame.shape[:2]
    
    objetos_detectados = []
    
    # ⭐ ÁREA MÍNIMA AJUSTADA para 50-80cm (objetos más grandes)
    if limite_profundidad:
        area_minima = h * w * 0.03  # ⭐ 3% del frame (solo objetos MUY cercanos)
    else:
        area_minima = h * w * 0.005  # 0.5% para análisis de imágenes
    
    # ⭐ ZONA MÁS RESTRICTIVA: Centro 60% del frame = 50-80cm aprox
    if limite_profundidad:
        margen_x = int(w * 0.20)  # ⭐ 20% margen (antes era 15%)
        margen_y = int(h * 0.20)  # ⭐ 20% margen
        zona_interes = (margen_x, margen_y, w - margen_x, h - margen_y)
    else:
        zona_interes = None
    
    # Buscar objetos de cada color
    for color_nombre, rango in RANGOS_HSV.items():
        if color_nombre == 'rojo':
            mask1 = cv2.inRange(hsv, np.array(rango[0]), np.array(rango[1]))
            mask2 = cv2.inRange(hsv, np.array(rango[2]), np.array(rango[3]))
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            mask = cv2.inRange(hsv, np.array(rango[0]), np.array(rango[1]))
        
        # Limpiar ruido
        kernel = np.ones((3,3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Encontrar contornos
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area > area_minima:
                x, y, w_box, h_box = cv2.boundingRect(contour)
                
                # ⭐ FILTRAR OBJETOS FUERA DE LA ZONA DE INTERÉS
                if zona_interes:
                    x1_zona, y1_zona, x2_zona, y2_zona = zona_interes
                    centro_x = x + w_box // 2
                    centro_y = y + h_box // 2
                    
                    # Si el centro está fuera, ignorar
                    if not (x1_zona <= centro_x <= x2_zona and y1_zona <= centro_y <= y2_zona):
                        continue
                
                # Extraer región y verificar con modelo
                region = frame[y:y+h_box, x:x+w_box]
                
                if region.size > 0:
                    color_pred, confianza = predecir_color_region(region)
                    
                    # ⭐ UMBRAL MÁS ALTO para cámara en vivo (50% en lugar de 40%)
                    umbral_confianza = 50 if limite_profundidad else 40
                    
                    if confianza > umbral_confianza:
                        objetos_detectados.append({
                            'color': color_pred,
                            'bbox': (x, y, w_box, h_box),
                            'confianza': confianza,
                            'area': area
                        })
    
    # Filtrar duplicados
    objetos_filtrados = filtrar_objetos_duplicados(objetos_detectados)
    
    return objetos_filtrados

def filtrar_objetos_duplicados(objetos):
    """Elimina detecciones duplicadas del mismo objeto"""
    if len(objetos) <= 1:
        return objetos
    
    objetos_unicos = []
    
    for obj in objetos:
        x1, y1, w1, h1 = obj['bbox']
        duplicado = False
        
        for obj_unico in objetos_unicos:
            x2, y2, w2, h2 = obj_unico['bbox']
            
            # Calcular solapamiento (IoU)
            x_left = max(x1, x2)
            y_top = max(y1, y2)
            x_right = min(x1 + w1, x2 + w2)
            y_bottom = min(y1 + h1, y2 + h2)
            
            if x_right > x_left and y_bottom > y_top:
                intersection = (x_right - x_left) * (y_bottom - y_top)
                area1 = w1 * h1
                area2 = w2 * h2
                iou = intersection / float(area1 + area2 - intersection)
                
                if iou > 0.3:  # Solapamiento significativo
                    duplicado = True
                    # Quedarse con el de mayor confianza
                    if obj['confianza'] > obj_unico['confianza']:
                        objetos_unicos.remove(obj_unico)
                        objetos_unicos.append(obj)
                    break
        
        if not duplicado:
            objetos_unicos.append(obj)
    
    return objetos_unicos

def predecir_color_region(region):
    """Predice el color de una región específica"""
    try:
        if model is None:
            return None, 0
        
        img_resized = cv2.resize(region, (IMG_SIZE, IMG_SIZE))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_array = np.expand_dims(img_rgb.astype('float32')/255.0, axis=0)
        
        predictions = model.predict(img_array, verbose=0)
        idx_max = np.argmax(predictions[0])
        confianza = float(predictions[0][idx_max] * 100)
        
        if idx_max < len(COLORES_MODELO):
            color_pred = COLORES_MODELO[idx_max]
        else:
            color_pred = "desconocido"
            confianza = 0
        
        return color_pred, confianza
        
    except Exception as e:
        print(f"Error en predicción de región: {e}")
        return None, 0

def obtener_color_rgb(color):
    """Retorna color RGB para visualización"""
    colores_rgb = {
        'rojo': (0,0,255), 'azul': (255,0,0), 'verde': (0,255,0),
        'amarillo': (0,255,255), 'negro': (50,50,50), 'blanco': (255,255,255),
        'naranja': (0,165,255), 'morado': (128,0,128), 'rosa': (203,192,255),
        'gris': (128,128,128), 'desconocido': (200,200,200)
    }
    return colores_rgb.get(color, (255,255,255))

# ============================================
# ⭐ DETECCIÓN EN FRAME (MULTI-OBJETO)
# ============================================

# ⭐ NUEVA VARIABLE GLOBAL para controlar conteo
ultimo_conteo_guardado = {}
tiempo_ultimo_conteo = 0
INTERVALO_CONTEO = 10.0  # ⭐ 10 SEGUNDOS entre conteos (antes era 3)

def detectar_y_dibujar_frame(frame):
    """Detecta múltiples objetos y los dibuja en el frame"""
    global ultima_deteccion_multiple, estadisticas, total_detecciones
    global ultimo_conteo_guardado, tiempo_ultimo_conteo
    
    h, w = frame.shape[:2]
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    
    if model is None:
        cv2.rectangle(frame, (10,10), (w-10,100), (0,0,0), -1)
        cv2.putText(frame, "ERROR: MODELO NO CARGADO", (50,60), 
                    FONT, 1.2, (0,0,255), 3)
        return frame
    
    # ⭐ DETECTAR MÚLTIPLES OBJETOS (con límite de profundidad)
    objetos = detectar_objetos_por_color(frame, limite_profundidad=True)
    
    if len(objetos) > 0:
        # Contar objetos por color
        conteo_colores = {}
        for obj in objetos:
            color = obj['color']
            conteo_colores[color] = conteo_colores.get(color, 0) + 1
        
        # Dibujar bounding boxes
        for obj in objetos:
            x, y, w_box, h_box = obj['bbox']
            color_rgb = obtener_color_rgb(obj['color'])
            
            # Dibujar rectángulo
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), color_rgb, 3)
            
            # Etiqueta
            label = f"{obj['color'].upper()} {obj['confianza']:.0f}%"
            cv2.putText(frame, label, (x, max(15, y-10)), 
                       FONT, 0.6, color_rgb, 2)
        
        # ⭐ MOSTRAR RESUMEN: CLASIFICACIÓN POR COLOR
        colores_mostrar = list(conteo_colores.items())[:5]
        altura_panel = 30 + len(colores_mostrar) * 30
        
        # Fondo semi-transparente
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (min(450, w-10), altura_panel), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        y_offset = 35
        # ⭐ TÍTULO: CLASIFICACIÓN POR COLOR
        cv2.putText(frame, "CLASIFICACION POR COLOR", 
                   (20, y_offset), FONT, 0.7, (255,255,255), 2)
        y_offset += 30
        
        # ⭐ MOSTRAR: Color + Cantidad de objetos
        for color, cantidad in colores_mostrar:
            color_rgb = obtener_color_rgb(color)
            texto = f"{color.upper()}: {cantidad} objeto{'s' if cantidad > 1 else ''}"
            cv2.putText(frame, texto, (20, y_offset), FONT, 0.6, color_rgb, 2)
            y_offset += 30
        
        # ⭐ SOLO CONTAR SI PASARON 10 SEGUNDOS (no importa si cambió)
        tiempo_actual = time.time()
        tiempo_transcurrido = (tiempo_actual - tiempo_ultimo_conteo) >= INTERVALO_CONTEO
        
        if tiempo_transcurrido:
            with lock:
                # Actualizar estadísticas
                for color in conteo_colores:
                    if color in estadisticas:
                        estadisticas[color] += conteo_colores[color]
                        total_detecciones += conteo_colores[color]
                
                # Guardar este conteo
                ultimo_conteo_guardado = conteo_colores.copy()
                tiempo_ultimo_conteo = tiempo_actual
                
                print(f"✅ Conteo guardado (cada 10s): {conteo_colores}")
        
        # Actualizar última detección (para visualización, no para conteo)
        with lock:
            ultima_deteccion_multiple = {
                'objetos': [
                    {'color': obj['color'], 'confianza': f"{obj['confianza']:.1f}%"}
                    for obj in objetos
                ],
                'conteo': conteo_colores,
                'total': len(objetos),
                'timestamp': time.time()
            }
    
    else:
        # Sin detección - reiniciar control
        ultimo_conteo_guardado = {}
    
    return frame

# ============================================
# GENERADOR DE VIDEO
# ============================================

def generar_frames():
    global camera_activa
    
    if not iniciar_camara():
        camera_activa = False
        return
    
    camera_activa = True
    print("📹 Transmisión iniciada")
    
    # ⭐ VARIABLES PARA OPTIMIZACIÓN
    frame_count = 0
    ultimo_analisis = time.time()
    ultimo_frame_procesado = None
    
    while camera_activa:
        success, frame = camera.read()
        if not success:
            continue
        
        frame_count += 1
        tiempo_actual = time.time()
        
        # ⭐ PROCESAR SOLO CADA 5 FRAMES (reduce lag)
        if frame_count % 5 == 0 or tiempo_actual - ultimo_analisis > 0.5:
            frame_procesado = detectar_y_dibujar_frame(frame.copy())
            ultimo_frame_procesado = frame_procesado
            ultimo_analisis = tiempo_actual
        else:
            # ⭐ REUTILIZAR último frame procesado (ahorra procesamiento)
            if ultimo_frame_procesado is not None:
                frame_procesado = ultimo_frame_procesado
            else:
                frame_procesado = frame
        
        # ⭐ REDUCIR CALIDAD JPEG para transmisión más rápida (85 en lugar de 90)
        ret, buffer = cv2.imencode('.jpg', frame_procesado, 
                                   [cv2.IMWRITE_JPEG_QUALITY, 85])
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    
    if camera is not None:
        camera.release()
        camera_activa = False

# ============================================
# ⭐ ANÁLISIS DE IMAGEN (MULTI-COLOR)
# ============================================

def analizar_imagen_completa(imagen_pil):
    """Analiza una imagen y detecta múltiples colores/objetos"""
    try:
        # Convertir PIL a OpenCV
        img_array = np.array(imagen_pil)
        if len(img_array.shape) == 2:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
        else:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # ⭐ NUEVO: Aplicar el MISMO preprocesamiento que en entrenamiento
        img_array = preprocesar_para_analisis(img_array)
        
        # ⭐ DETECTAR OBJETOS SIN LÍMITE DE PROFUNDIDAD (analiza toda la imagen)
        objetos = detectar_objetos_por_color(img_array, limite_profundidad=False)
        
        # ⭐ NUEVO: Si no se detectó nada por HSV, predecir la imagen completa
        if len(objetos) == 0:
            print("⚠ No se detectaron objetos por HSV, analizando imagen completa...")
            color_pred, confianza = predecir_imagen_completa(img_array)
            
            if confianza > 30:  # Umbral más bajo para imágenes
                objetos = [{
                    'color': color_pred,
                    'confianza': confianza,
                    'bbox': (0, 0, img_array.shape[1], img_array.shape[0]),
                    'area': img_array.shape[0] * img_array.shape[1]
                }]
        
        if len(objetos) == 0:
            return {
                'status': 'success',
                'total': 0,
                'mensaje': 'No se detectaron objetos con colores reconocibles',
                'objetos': []
            }
        
        # Contar por color
        conteo_colores = {}
        for obj in objetos:
            color = obj['color']
            conteo_colores[color] = conteo_colores.get(color, 0) + 1
        
        # Formatear resultados
        objetos_resultado = []
        for obj in objetos:
            objetos_resultado.append({
                'color': obj['color'],
                'confianza': f"{obj['confianza']:.1f}%"
            })
        
        return {
            'status': 'success',
            'total': len(objetos),
            'conteo': conteo_colores,
            'objetos': objetos_resultado
        }
        
    except Exception as e:
        print(f"❌ Error en análisis de imagen: {e}")
        import traceback
        traceback.print_exc()
        return {
            'status': 'error',
            'message': str(e)
        }
    
def preprocesar_para_analisis(img_bgr):
    """
    Aplica el MISMO preprocesamiento que en entrenamiento
    para mejorar detección de colores en imágenes subidas
    """
    try:
        # Convertir a LAB para normalizar iluminación
        # Convertir de BGR (OpenCV) a LAB (espacio de color especial)
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        # LAB separa: L=luminosidad, A=verde-rojo, B=azul-amarillo
        
        # Separar en 3 canales
        l, a, b = cv2.split(lab)
        # l = brillo/oscuridad
        # a = componente verde-rojo
        # b = componente azul-amarillo

        # Aplicar CLAHE (ecualización adaptativa de histograma)
        # CLAHE: ecualización adaptativa del histograma
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        # Esto BALANCEA la luz: las zonas oscuras se aclaran,
        # las muy brillantes se oscurecen un poco
        # clipLimit=3.0 = cuánto puede cambiar (no muy agresivo)
        # tileGridSize=(8,8) = dividir imagen en cuadros de 8x8 píxeles

        # Recombinar y convertir de vuelta a BGR
        lab = cv2.merge([l, a, b])
        # Convertir de vuelta a BGR (formato de OpenCV)
        img_mejorado = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return img_mejorado
        
    except Exception as e:
        print(f"⚠ Error en preprocesamiento: {e}")
        return img_bgr


def predecir_imagen_completa(img_bgr):
    """
    Predice el color de la imagen completa cuando no se detectan objetos por HSV
    """
    try:
        # Verificar que el modelo esté cargado
        if model is None:
            return None, 0
        
        # Redimensionar a tamaño del modelo
        # Redimensionar a 224x224 (tamaño que espera tu modelo)
        img_resized = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
        # IMG_SIZE = 224 (definido al inicio de tu código)
        # Convertir de BGR a RGB (tu modelo fue entrenado con RGB)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        # Normalizar: dividir entre 255 para tener valores 0-1
        # Y agregar dimensión batch (el modelo espera [1, 224, 224, 3])
        img_array = np.expand_dims(img_rgb.astype('float32') / 255.0, axis=0)
        # Antes: (224, 224, 3)
        # Después: (1, 224, 224, 3) ← el "1" es el batch size
    
        # Predecir
        # Hacer predicción con el modelo
        predictions = model.predict(img_array, verbose=0)
        # predictions = [0.05, 0.02, 0.89, ...] ← probabilidades para cada color
        
        # Encontrar el color con mayor probabilidad
        idx_max = np.argmax(predictions[0])
        # Si predictions = [0.05, 0.02, 0.89, 0.01, ...]
        # idx_max = 2 (el índice del 0.89)
        
        # Convertir probabilidad a porcentaje
        confianza = float(predictions[0][idx_max] * 100)
        # 0.89 * 100 = 89%
        
        # 8️⃣ Obtener el nombre del color
        if idx_max < len(COLORES_MODELO):
            color_pred = COLORES_MODELO[idx_max]
            # COLORES_MODELO = ["amarillo", "azul", "blanco", ...]
            # Si idx_max = 2, entonces color_pred = "blanco"
        else:
            color_pred = "desconocido"
            confianza = 0
        
        print(f"🔍 Predicción imagen completa: {color_pred} ({confianza:.1f}%)")
        
        return color_pred, confianza
        
    except Exception as e:
        print(f"❌ Error en predicción completa: {e}")
        return None, 0

# ============================================
# RUTAS FLASK
# ============================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/captura')
def captura():
    return render_template('captura.html')

@app.route('/video_feed')
def video_feed():
    return Response(generar_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_detection')
def get_detection():
    """Endpoint para obtener la última detección múltiple"""
    with lock:
        if time.time() - ultima_deteccion_multiple.get('timestamp', 0) < 2:
            return jsonify(ultima_deteccion_multiple)
        else:
            return jsonify({
                'total': 0,
                'objetos': [],
                'conteo': {}
            })

@app.route('/api/estadisticas')
def api_estadisticas():
    with lock:
        return jsonify({
            'estadisticas': {k:int(v) for k,v in estadisticas.items()},
            'total': int(total_detecciones)
        })

@app.route('/api/reiniciar', methods=['POST'])
def api_reiniciar():
    global estadisticas, total_detecciones, ultimo_conteo_guardado, tiempo_ultimo_conteo
    with lock:
        estadisticas = {color: 0 for color in COLORES_MODELO + ["desconocido"]}
        total_detecciones = 0
        ultimo_conteo_guardado = {}
        tiempo_ultimo_conteo = 0
    return jsonify({'success': True})

@app.route('/analyze_image', methods=['POST'])
def analyze_image():
    """Analiza una imagen subida y detecta múltiples colores"""
    try:
        data = request.get_json()
        image_data = data.get('image')
        
        if not image_data:
            return jsonify({'status': 'error', 'message': 'No se recibió imagen'})
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes))
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        resultado = analizar_imagen_completa(image)
        return jsonify(resultado)
        
    except Exception as e:
        print(f"❌ Error en analyze_image: {e}")
        return jsonify({'status': 'error', 'message': str(e)})

# ============================================
# INICIAR
# ============================================

if __name__ == '__main__':
    print("\n🎨 DETECTOR MULTI-OBJETOS CON DROIDCAM")
    print("=" * 60)
    
    if not cargar_modelo():
        print("❌ No se pudo cargar el modelo")
        exit(1)
    
    print("\n⚡ INSTRUCCIONES:")
    print("   1. Abre DroidCam en tu teléfono")
    print("   2. Abre DroidCam Client en tu PC")
    print("   3. Presiona 'START'")
    print("\n🌐 Servidor en http://localhost:5000")
    print("   📹 Detección múltiple: http://localhost:5000/")
    print("   📸 Captura de imagen: http://localhost:5000/captura")
    print("   📊 Analytics: http://localhost:5000/dashboard")
    print("=" * 60)
    
    try:
        app.run(debug=False, threaded=True, host='0.0.0.0', port=5000)
    except KeyboardInterrupt:
        print("\n👋 Cerrando...")
        camera_activa = False
        if camera is not None:
            camera.release()