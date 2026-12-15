# Pregunta 1 · Del laboratorio al campo

[Informe NeurIPS](informe/Pregunta_1.pdf) · [Fuente LaTeX](informe/Pregunta_1.tex) · [Correspondencia literal de etiquetas](resultados/01/correspondencia.csv)

## Entorno

Desde la raíz del repositorio, use Python 3.12 en un entorno virtual. Los comandos siguientes son para macOS o Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r Pregunta_1/requirements.txt
```

## Ejecución completa

```bash
python Pregunta_1/run.py
```

Este comando descarga los datos en la primera ejecución, prepara las particiones, entrena los modelos y genera predicciones, métricas, figuras y nueve ZIP. No requiere interfaz de Colab, credenciales de Drive, intervención entre etapas ni pesos entrenados previamente por el usuario. Se requiere conexión para obtener los repositorios y los pesos de ImageNet. Disponga de espacio para dos ZIP, las fotos extraídas y los modelos. Se usa CUDA cuando está disponible y CPU en su defecto. Entrenar en CPU puede tardar varias horas.

Las salidas se escriben en `Pregunta_1/ejecuciones/real/Parcial_P1/`. La carpeta `resultados/` contiene evidencia de la ejecución original de Colab y nunca se sobrescribe. La nueva ejecución crea sus propias particiones y conserva las versiones de origen. Los resultados nuevos pueden variar por hardware, bibliotecas y operaciones numéricas. Las etapas de evaluación utilizan los modelos de la ejecución en curso.

- Para cambiar de disco, añada `--salida /ruta/con/espacio`. Se crearán los subdirectorios real o demo.
- Para repetir a partir de una etapa completada parcialmente, use, por ejemplo, `python Pregunta_1/run.py --desde 7` con la misma carpeta de salida. El paso elegido comienza de nuevo. Los pasos anteriores deben estar completos.
- Si ya dispone de los ZIP de las revisiones indicadas, colóquelos como PV.zip y PD.zip dentro del directorio real/Parcial_P1 antes de iniciar. Deben conservar la carpeta raíz de GitHub.

## Verificación sin entrenamiento

```bash
python Pregunta_1/verificar.py
```

Recalcula las métricas desde las predicciones originales y comprueba particiones, matrices, resúmenes Grad-CAM y resultados de mitigación y pocos ejemplos. Reestima ambas temperaturas desde los logits de validación y verifica la NLL, el ECE y la invariancia de las predicciones. No se necesitan imágenes ni GPU. La auditoría de Grad-CAM emplea las fracciones guardadas por foto. Para obtener mapas nuevos hay que ejecutar el flujo completo.

## Prueba funcional

```bash
python Pregunta_1/run.py --demo
```

Genera dos colecciones sintéticas con doce clases y ejecuta los nueve pasos en `ejecuciones/demo/`. Reduce el entrenamiento a una época de CNN y una por fase de ResNet. La primera ejecución puede descargar los pesos oficiales de ResNet-18. Las cifras de la demostración carecen de interpretación científica.

## Organización del código y de la evidencia

Cada número identifica un script de `src/` y la carpeta homóloga de `resultados/`. El programa principal lanza cada script en un proceso separado. Los módulos cnn_hojas.py y resnet_hojas.py contienen los clasificadores. El método de Grad-CAM está implementado en PyTorch con activaciones y derivadas del último bloque.

| Paso | Procedimiento | Evidencia de referencia |
|---|---|---|
| 01 | Correspondencia, duplicados, grupos y reserva de ejemplos | [Particiones](resultados/01/resumen.csv), [auditoría](resultados/01/auditoria.csv) |
| 02 | A, CNN pequeña inicializada al azar | [Historial](resultados/02/historial.csv) |
| 03 | B, ResNet-18 con extractor fijo y ajuste fino | [Historial](resultados/03/historial.csv) |
| 04 | Pruebas de PV y PD sin adaptación | [Métricas](resultados/04/metricas.csv), [predicciones](resultados/04/predicciones.csv) |
| 05 | C, bosque aleatorio con 24 valores RGB | [Exactitud](resultados/05/metricas.csv) |
| 06 | Grad-CAM, fracción dentro de la hoja y control de máscaras | [Resumen](resultados/06/resumen.csv), [ejemplos](resultados/06/ejemplos.csv) |
| 07 | D, entrenamiento segmentado y prueba en color | [Efecto frente a B](resultados/07/efecto_mitigacion.csv) |
| 08 | E y F, ajuste independiente desde B con 5 y 20 ejemplos por clase | [Curva](resultados/08/metricas.csv) |
| 09 | Escalado de temperatura en validación PV | [Temperaturas](resultados/09/temperaturas.csv), [calibración](resultados/09/metricas.csv) |

## Protocolo y límites

Se fijó la semilla 42. Las imágenes de una misma hoja identificada y las coincidencias visuales detectadas se agruparon antes del reparto. La selección se basó en el F1 macro de validación de PV. En PD se reservó entrenamiento exclusivamente para el paso 08. Las clases de los CSV están numeradas de 0 a 11 y la tabla del informe de 1 a 12.

El entrenamiento original se realizó en Colab con PyTorch 2.14.1 y torchvision 0.29.1. Los archivos experimento.json y protocolo.json registran los entornos y las firmas originales. El archivo requirements.txt fija las versiones usadas para la comprobación local en Python 3.12. La repetición local del bosque con la misma matriz de características y scikit-learn 1.6.1 produjo 1 254 aciertos frente a 1 257 en Colab. Coincidieron 2 012 de 2 150 predicciones. No se determinó el origen de esta diferencia. Se presentan los resultados originales de Colab.

Las carpetas de referencia incluyen tablas y figuras seleccionadas. Los pesos completos, los ZIP y las colecciones completas de fotografías se regeneran mediante run.py y están excluidos de Git. El informe corresponde a los datos de referencia. Para redibujar las gráficas de referencia use `python Pregunta_1/informe/figuras.py`. Para compilar el PDF, entre en `Pregunta_1/informe` y ejecute `tectonic Pregunta_1.tex` con Times New Roman disponible. Los gráficos y el PDF ya compilados están incluidos.

## Procedencia

- [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset/tree/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a), versiones en color y segmentada y mapa de hojas.
- [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset/tree/5467f6012d78d1c446145d5f582da6096f852ae8), clasificación, CC BY 4.0. Las figuras de Grad-CAM muestran fotografías con mapas superpuestos, con las rutas en el paso 06.
- [Estilo oficial NeurIPS 2025](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip). Se incluye el estilo en modalidad preprint para identificar la autoría académica.
- Los trabajos de referencia se detallan en el PDF. La organización experimental sigue los laboratorios de clase de AlexNet y ResNet. Se utilizó asistencia de IA para desarrollar código, revisar resultados y preparar la documentación.
