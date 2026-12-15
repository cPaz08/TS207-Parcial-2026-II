# TS-207 · Examen parcial 2026-II

**Carlos Daniel Paz Valdivia** · Universidad Nacional de Ingeniería, FIIS · Posgrado

## Pregunta 1 · Diagnóstico foliar bajo cambio de dominio

[Informe en PDF](Pregunta_1/informe/Pregunta_1.pdf) · [Código y protocolo](Pregunta_1/README.md) · [Resultados de referencia](Pregunta_1/resultados)

Con doce clases compartidas, ResNet-18 alcanzó 99,21 % de exactitud en PlantVillage y 24,24 % en PlantDoc. El ajuste con veinte fotos por clase alcanzó 36,36 % en la prueba externa. Las tres medidas corresponden al mismo problema de clasificación con etiquetas de cultivo y enfermedad.

Con el [entorno de la pregunta 1](Pregunta_1/requirements.txt) instalado, se ejecuta toda la pregunta desde la raíz con un único comando.

```bash
python Pregunta_1/run.py
```

Para comprobar las cifras del informe sin descargar las imágenes, ejecute `python Pregunta_1/verificar.py`. El repositorio contiene la primera pregunta del parcial.
