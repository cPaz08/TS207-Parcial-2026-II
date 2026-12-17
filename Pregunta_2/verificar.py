"""Verifica los resultados de referencia sin depender de PyTorch."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


BASE = Path(__file__).resolve().parent
RESULTADOS = BASE / 'resultados'
METRICAS = ('dice', 'iou', 'precision', 'recall')


def leer(nombre):
    with (RESULTADOS / nombre).open(encoding='utf-8', newline='') as archivo:
        return list(csv.DictReader(archivo))


def comprobar(actual, esperado):
    if not math.isclose(actual, float(esperado), rel_tol=0, abs_tol=1e-10):
        raise ValueError(f'Métrica inconsistente: {actual} != {esperado}')


def main():
    archivo = BASE / 'particiones_kvasir.json'
    particiones = json.loads(archivo.read_text())
    protocolo = json.loads((RESULTADOS / 'protocolo.json').read_text())
    assert protocolo['particiones_sha256'] == hashlib.sha256(archivo.read_bytes()).hexdigest()

    grupos = defaultdict(dict)
    for fila in leer('metricas_por_imagen.csv'):
        clave = fila['regimen'], fila['dominio']
        identificador = fila['id_imagen']
        assert identificador not in grupos[clave]
        tp, fp, fn = (int(fila[k]) for k in ('tp', 'fp', 'fn'))
        assert min(tp, fp, fn) >= 0 and tp + fp + fn <= 256 ** 2
        dice = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1
        iou = tp / (tp + fp + fn) if tp + fp + fn else 1
        comprobar(dice, fila['dice'])
        comprobar(iou, fila['iou'])
        grupos[clave][identificador] = (tp, fp, fn, dice, iou)

    dominios = ('Kvasir-SEG', 'CVC-ClinicDB')
    esperados = {(r, d) for r in 'ABC' for d in dominios}
    assert set(grupos) == esperados
    assert all(set(grupos[r, 'Kvasir-SEG']) == set(particiones['prueba']) for r in 'ABC')
    assert all(set(grupos[r, 'CVC-ClinicDB']) == set(grupos['A', 'CVC-ClinicDB']) for r in 'ABC')

    calculadas = {}
    for clave, grupo in grupos.items():
        assert len(grupo) == (100 if clave[1] == 'Kvasir-SEG' else 612)
        tp, fp, fn = map(sum, list(zip(*grupo.values()))[:3])
        calculadas[clave] = {
            'imagenes': len(grupo),
            'dice': mean(v[3] for v in grupo.values()),
            'iou': mean(v[4] for v in grupo.values()),
            'precision': tp / (tp + fp) if tp + fp else 0,
            'recall': tp / (tp + fn) if tp + fn else 0,
        }
    tabla = leer('metricas_resumen.csv')
    assert len(tabla) == 6 and {(f['regimen'], f['dominio']) for f in tabla} == esperados
    for fila in tabla:
        for k, valor in calculadas[fila['regimen'], fila['dominio']].items():
            comprobar(valor, fila[k])

    brechas = leer('brecha_dominios_pp.csv')
    assert len(brechas) == 3 and {f['regimen'] for f in brechas} == set('ABC')
    for fila in brechas:
        r = fila['regimen']
        for k in METRICAS:
            comprobar(100 * (calculadas[r, dominios[0]][k] - calculadas[r, dominios[1]][k]),
                      fila[f'{k}_pp'])

    recuperacion = leer('recuperacion_supervision.csv')
    assert len(recuperacion) == 4
    assert {(f['dominio'], f['metrica']) for f in recuperacion} == {
        (dominio, k) for dominio in dominios for k in ('dice', 'iou')
    }
    for fila in recuperacion:
        a, b, c = (calculadas[r, fila['dominio']][fila['metrica']] for r in 'ABC')
        comprobar(100 * (a - b), fila['A_menos_B_pp'])
        comprobar(100 * (c - b), fila['C_menos_B_pp'])
        comprobar(100 * (a - c), fila['A_menos_C_pp'])
        if a > b:
            comprobar(100 * (c - b) / (a - b), fila['recuperacion_pct'])
        else:
            assert not fila['recuperacion_pct']
    print('Verificados 2 136 registros, seis resúmenes, tres brechas y cuatro recuperaciones.')


if __name__ == '__main__':
    main()
