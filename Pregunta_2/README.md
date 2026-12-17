# Pregunta 2 · Segmentación de pólipos

[Informe en PDF](informe/Pregunta_2.pdf) · [Resultados de Colab](resultados/) · [Particiones fijadas](particiones_kvasir.json)

## Reproducir el experimento

Usa Python 3.12. Se recomienda GPU con CUDA para las 20 épocas de cada régimen. Instala el entorno desde la raíz del repositorio.

```bash
python -m pip install -r Pregunta_2/requirements.txt
```

Descarga el [ZIP original de Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) y conserva el archivo comprimido. Desde la raíz del repositorio, este comando entrena A, B y C y evalúa sus mejores checkpoints sobre los dos conjuntos de prueba.

```bash
python Pregunta_2/run.py --kvasir /ruta/Kvasir-SEG.zip
```

El script valida las particiones exactas de Colab contra el JSON de anotaciones de Kvasir-SEG. Descarga la copia en PNG de [CVC-ClinicDB](https://huggingface.co/datasets/berkaytrhn/cvc-clinicdb) y verifica los 612 pares. Si ya tienes los datos externos, agrega `--cvc-zip /ruta/CVC-ClinicDB.zip`. El ZIP debe contener las carpetas hermanas `Original` y `Ground Truth`. Se admiten TIFF y PNG.

La salida predeterminada es `Pregunta_2/ejecucion`. Los checkpoints y las curvas se guardan en `regimen_A`, `regimen_B` y `regimen_C`. Al repetir el comando, el entrenamiento retoma desde `ultimo.pt` si existe. Usa `--salida /ruta/nueva` para una ejecución independiente. Con `--solo-evaluar`, el script carga los tres `mejor.pt` existentes dentro de la ruta de salida, incluidos los del Laboratorio 05. La evaluación genera CSV, un registro del protocolo y las galerías en `evaluacion_lab05`.

El protocolo usa un umbral fijo de 0,5 a 256 × 256 y una semilla de 42. Las cifras de referencia corresponden a la ejecución en Colab. El hardware y la versión de las bibliotecas pueden introducir diferencias al volver a entrenar.

## Comprobar las cifras guardadas

```bash
python Pregunta_2/verificar.py
```

La verificación recalcula el resumen, la brecha entre dominios y el rendimiento recuperado a partir de los conteos por imagen exportados desde Colab. Funciona sin GPU y usa la biblioteca estándar de Python.

## Compilar el informe

Desde `Pregunta_2/informe`, ejecuta `tectonic Pregunta_2.tex`. La compilación usa la plantilla NeurIPS 2025, Times New Roman y la galería CVC de la carpeta de resultados.
