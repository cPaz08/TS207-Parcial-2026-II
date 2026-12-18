# Pregunta 3 · Detección de daños en el pavimento

[Informe](Informe/Pregunta_3.pdf) · [Resultados exportados de Drive](resultados) · [Pesos entrenados en Drive](https://drive.google.com/file/d/17pbfWB3ZCDu6wG9TsDnu5qlGvsTeRw0v/view)

Abre los cuadernos de [Desarrollo](Desarrollo) en Google Colab y ejecútalos en orden. Todos usan `Mi unidad/TS207/Pregunta_3`.

1. **01 Preparación** descarga RDD2022, convierte el XML a YOLO y guarda las particiones.
2. **02 Entrenamiento** requiere GPU y guarda `modelo/best.pt`. Los cuadernos de YOLO instalan Ultralytics 8.3.245.
3. **03 Evaluación entre países** compara la prueba interna con Chequia.
4. **04 Perú o segundo país** usa `MODO = 'peru'` para reproducir el informe. Copia [la carpeta peru](Desarrollo/peru) a Drive. Las imágenes de KartaView son datos de terceros y la evaluación es exploratoria. La concordancia queda pendiente hasta disponer de la segunda ronda ciega.
5. **05 Inventario** usa [recorrido.mp4](Desarrollo/recorrido.mp4) en la carpeta de Drive. Con `TAM_BLOQUE = 30`, el clip de 12 fotogramas produce el único bloque documentado en el informe.

Los ZIP de trabajo y los cuadernos de referencia se conservan en esta carpeta. Los pesos se enlazan desde Drive con los permisos de la cuenta propietaria.
