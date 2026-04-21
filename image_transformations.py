# TRANSFORMACIÓN 1: NEGATIVO
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Cargar la imagen / OpenCV la carga en formato BGR (no RGB).
imagen = cv2.imread("imgR.jpg")

# Verificar que la imagen se cargó correctamente
if imagen is None:
    print("Error al cargar la imagen")
    exit()

# Convertir de BGR (OpenCV) a RGB para mostrar correctamente con matplotlib
imagen_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

# Obtener el negativo
# Fórmula: s = 255 - r
negativo = 255 - imagen_rgb

# Mostrar resultados

#Crea un lienzo o ventana donde se colocarán las imágenes
#figsize define el tamaño de ese lienzo en pulgadas (ancho de 10, alto de 5).
plt.figure(figsize=(10,5))

#Divide el lienzo en una cuadrícula. Una fila, Dos columnas, Se usa el primer espacio
plt.subplot(1,2,1)
#Dibuja la imagen en el espacio a usar.
plt.imshow(imagen_rgb)
plt.title("Imagen Original")
#Elimina los ejes cartesianos
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(negativo)
plt.title("Imagen Negativa")
plt.axis("off")

#Es el comando final que "renderiza" y muestra todo
plt.show()


# ======================================================================================================================================


# TRANSFORMACIÓN 2: AJUSTE DE CONTRASTE

# Parámetros
alpha = 1.5  # Factor de contraste (>1 aumenta contraste)
beta = 0      # No modificamos brillo en este caso

# Aplicar transformación lineal: s = alpha*r + beta
contraste = cv2.convertScaleAbs(imagen_rgb, alpha=alpha, beta=beta)

# Mostrar resultados
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(imagen_rgb)
plt.title("Imagen Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(contraste)
plt.title(f"Contraste Ajustado (alpha={alpha})")
plt.axis("off")

plt.show()

# HISTOGRAMAS

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
#imagen_rgb.ravel() = Las imágenes se almacenan como matrices multidimencionales
#.ravel() "aplana" esa matriz en una lista larga de valores 
#plt.hist necesita esa lista para contar la frecuencia de cada tono.
#bins=256: Indica que el histograma debe dividirse en 256 contenedores
#range=[0,256]: Define los límites inferior y superior de los datos que se van a contar
plt.hist(imagen_rgb.ravel(), bins=256, range=[0,256])
plt.title("Histograma Original")

plt.subplot(1,2,2)
plt.hist(contraste.ravel(), bins=256, range=[0,256])
plt.title("Histograma con Contraste Ajustado")

plt.show()

#=================================================================================================================================

# TRANSFORMACIÓN 3: ECUALIZACIÓN DE HISTOGRAMA

# Convertir a escala de grises
imagen_gray = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

# Aplicar ecualización
ecualizada = cv2.equalizeHist(imagen_gray)

# Mostrar imágenes
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(imagen_gray, cmap='gray')
plt.title("Imagen Original (Grises)")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(ecualizada, cmap='gray')
plt.title("Imagen Ecualizada")
plt.axis("off")

plt.show()


# HISTOGRAMAS

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.hist(imagen_gray.ravel(), bins=256, range=[0,256])
plt.title("Histograma Original")

plt.subplot(1,2,2)
plt.hist(ecualizada.ravel(), bins=256, range=[0,256])
plt.title("Histograma Ecualizado")

plt.show()

#=================================================================================================================================================

# TRANSFORMACIÓN 4: CORRECCIÓN GAMMA

# Valor gamma 
gamma = 0.7

# Normalizar imagen (convertir de 0-255 a 0-1)
imagen_normalizada = imagen_rgb / 255.0

# Aplicar corrección gamma
imagen_gamma = np.power(imagen_normalizada, gamma)

# Regresar a rango 0-255
imagen_gamma = np.uint8(imagen_gamma * 255)

# Mostrar resultados
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(imagen_rgb)
plt.title("Imagen Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(imagen_gamma)
plt.title(f"Corrección Gamma (γ={gamma})")
plt.axis("off")

plt.show()

#===========================================================================================================================

# TRANSFORMACIÓN GEOMÉTRICA 1: TRASLACIÓN

# Obtener dimensiones
alto, ancho = imagen_rgb.shape[:2]

# Parámetros de desplazamiento
tx = 100   # desplazamiento horizontal
ty = 50    # desplazamiento vertical

# Matriz de traslación
M_traslacion = np.float32([
    [1, 0, tx],
    [0, 1, ty]
])

# Aplicar transformación
imagen_trasladada = cv2.warpAffine(imagen_rgb, M_traslacion, (ancho, alto))

# Mostrar resultados
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(imagen_rgb)
plt.title("Imagen Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(imagen_trasladada)
plt.title(f"Traslación (tx={tx}, ty={ty})")
plt.axis("off")

plt.show()

#===============================================================================================================================================

# TRANSFORMACIÓN GEOMÉTRICA 2: ROTACIÓN

# Obtener dimensiones
alto, ancho = imagen_rgb.shape[:2]

# Centro de la imagen
centro = (ancho // 2, alto // 2)

# Ángulo de rotación
angulo = 30  # grados

# Escala (1 = tamaño original)
escala = 1.0

# Obtener matriz de rotación
M_rotacion = cv2.getRotationMatrix2D(centro, angulo, escala)

# Aplicar rotación
imagen_rotada = cv2.warpAffine(imagen_rgb, M_rotacion, (ancho, alto))

# Mostrar resultados
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(imagen_rgb)
plt.title("Imagen Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(imagen_rotada)
plt.title(f"Rotación ({angulo}°)")
plt.axis("off")

plt.show()

#===============================================================================================================================================

# TRANSFORMACIÓN GEOMÉTRICA 3: ESCALAMIENTO

# Factor de escala
factor_escala = 1.8  # >1 aumenta tamaño, <1 reduce

# Obtener nuevas dimensiones
alto, ancho = imagen_rgb.shape[:2]
nuevo_ancho = int(ancho * factor_escala)
nuevo_alto = int(alto * factor_escala)

# Aplicar escalamiento
imagen_escalada = cv2.resize(imagen_rgb, (nuevo_ancho, nuevo_alto), 
                             interpolation=cv2.INTER_LINEAR)

# Mostrar resultados
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(imagen_rgb)
plt.title("Imagen Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(imagen_escalada)
plt.title(f"Escalamiento (factor={factor_escala})")
plt.axis("off")

plt.show()

#=====================================================================================================================================

# TRANSFORMACIÓN GEOMÉTRICA 4: RECORTE

# Obtener dimensiones
alto, ancho = imagen_rgb.shape[:2]

# Definir región de interés (ROI)
# Ajusta estos valores según lo que quieras recortar
x1 = 100
y1 = 50
x2 = ancho - 100
y2 = alto - 50

# Aplicar recorte
imagen_recortada = imagen_rgb[y1:y2, x1:x2]

# Mostrar resultados
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(imagen_rgb)
plt.title("Imagen Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(imagen_recortada)
plt.title("Imagen Recortada")
plt.axis("off")

plt.show()