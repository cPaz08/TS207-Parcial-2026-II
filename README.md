# TS-207 · Examen parcial 2026-II

**Carlos Daniel Paz Valdivia** · Universidad Nacional de Ingeniería, FIIS · Posgrado

## Pregunta 1 · Diagnóstico foliar bajo cambio de dominio

[Informe en PDF](Pregunta_1/informe/Pregunta_1.pdf) · [Código y protocolo](Pregunta_1/README.md) · [Resultados de referencia](Pregunta_1/resultados)

Con doce clases compartidas, ResNet-18 alcanzó 99,21 % de exactitud en PlantVillage y 24,24 % en PlantDoc. El ajuste con veinte fotos por clase alcanzó 36,36 % en la prueba externa. Las tres medidas corresponden al mismo problema de clasificación con etiquetas de cultivo y enfermedad.

Con el [entorno de la pregunta 1](Pregunta_1/requirements.txt) instalado, se ejecuta toda la pregunta desde la raíz con un único comando.

```bash
python Pregunta_1/run.py
```

Para comprobar las cifras del informe sin descargar las imágenes, ejecute `python Pregunta_1/verificar.py`.

## Pregunta 2 · Segmentación de pólipos

[Informe en PDF](Pregunta_2/informe/Pregunta_2.pdf) · [Código y protocolo](Pregunta_2/README.md) · [Resultados de referencia](Pregunta_2/resultados)

La U-Net con supervisión completa obtuvo un Dice de 44,20 % en Kvasir-SEG y 27,97 % en CVC-ClinicDB. La supervisión con cajas mejoró el Dice frente al régimen de 160 máscaras reales en 1,53 puntos porcentuales en Kvasir-SEG y 0,24 en CVC-ClinicDB.

Con el [entorno de la pregunta 2](Pregunta_2/requirements.txt) instalado, ejecuta `python Pregunta_2/run.py --kvasir /ruta/Kvasir-SEG.zip` desde la raíz. Para cotejar las cifras guardadas, ejecuta `python Pregunta_2/verificar.py`.

## Pregunta 3 · Detección de daños en el pavimento

[Informe en PDF](Pregunta_3/Informe/Pregunta_3.pdf) · [Cuadernos y protocolo](Pregunta_3/README.md) · [Resultados](Pregunta_3/resultados)

YOLOv8n obtuvo un mAP@0,5 de 38,30 % en la prueba interna, 11,38 % en Chequia y 1,04 % en la prueba exploratoria de Lima y Callao. La concordancia intra-anotador está pendiente.

[Informe consolidado de las tres preguntas](Informe_TS207_Parcial_2026-II.pdf)

## Cuadernos de Google Colab con resultados

Las copias de Drive conservan las salidas guardadas. Para revisarlas sin repetir el entrenamiento, abre los archivos en orden numérico dentro de cada carpeta.

- [Pregunta 1 · Clasificación y cambio de dominio](Pregunta_1/Cuadernos_ejecutados) (9 cuadernos)
- [Pregunta 2 · Segmentación de pólipos](Pregunta_2/Cuadernos_ejecutados) (5 cuadernos)
- [Pregunta 3 · Detección de daños viales](Pregunta_3/Cuadernos_ejecutados) (5 cuadernos)

En la pregunta 1, los cuadernos 01 y 03 conservan salidas con algunos contadores de ejecución vacíos. El 03 muestra el entrenamiento y la selección del modelo, pero su última celda de empaquetado no tiene salida ni contador guardado.
