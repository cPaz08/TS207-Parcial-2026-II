from comun import BASE_LOCAL, DEMO, display

# Laboratorio 01 — Preparación de datos para la clasificación de hojas

# Parte A — Configuración y fuentes

from pathlib import Path
import hashlib, json, random, shutil, zipfile
from collections import defaultdict
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

SEMILLA = 42
random.seed(SEMILLA)
np.random.seed(SEMILLA)
BASE = BASE_LOCAL
RAIZ = BASE / 'Parcial_P1'
DATOS, SALIDA = RAIZ / 'datos', RAIZ / 'preparacion'
for carpeta in (DATOS, SALIDA):
    carpeta.mkdir(parents=True, exist_ok=True)

FUENTES = {
    'PV': ('spMohanty/PlantVillage-Dataset', '7f7ecc7e1eaca78107e3affe7cb5abd9427e139a'),
    'PD': ('pratikkayal/PlantDoc-Dataset', '5467f6012d78d1c446145d5f582da6096f852ae8')
}
print('Directorio de trabajo', RAIZ)
print('Espacio libre (GiB)', round(shutil.disk_usage(RAIZ).free / 2**30, 1))

# A.2 Descarga de las fuentes originales

import requests
from tqdm import tqdm

def descargar(sigla):
    repo, revision = FUENTES[sigla]
    destino = DATOS / sigla
    marca = destino / '.revision'
    if marca.exists() and marca.read_text() == revision:
        print(sigla, 'ya disponible')
        return
    if marca.exists():
        raise ValueError('Use una carpeta nueva para otra revisión')
    archivo = RAIZ / (sigla + '.zip')
    if not archivo.exists():
        url = f'https://codeload.github.com/{repo}/zip/{revision}'
        with requests.get(url, stream=True, timeout=(30, 300)) as r:
            r.raise_for_status()
            with archivo.with_suffix('.part').open('wb') as f, tqdm(
                desc=sigla, unit='B', unit_scale=True, total=int(r.headers.get('Content-Length', 0)) or None
            ) as barra:
                for bloque in r.iter_content(1024 * 1024):
                    barra.update(f.write(bloque))
        archivo.with_suffix('.part').replace(archivo)
    prefijos = ('raw/color/', 'raw/segmented/') if sigla == 'PV' else ('train/', 'test/')
    if not zipfile.is_zipfile(archivo):
        archivo.replace(archivo.with_suffix('.incompleto'))
        raise ValueError('ZIP incompleto. Vuelva a ejecutar A.2.')
    with zipfile.ZipFile(archivo) as z:
        for item in tqdm(z.infolist(), desc='Extracción ' + sigla):
            ruta = item.filename.partition('/')[2]
            if item.is_dir() or not (ruta.startswith(prefijos) or ruta == 'leaf-map.json'):
                continue
            p = destino / ruta
            if not p.resolve().is_relative_to(destino.resolve()):
                raise ValueError(ruta)
            p.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as entrada, p.open('wb') as salida:
                shutil.copyfileobj(entrada, salida)
    assert all((destino / d).is_dir() for d in prefijos)
    if sigla == 'PV':
        assert (destino / 'leaf-map.json').is_file()
    marca.write_text(revision)
    print('Extracción completa', sigla)

for dominio in FUENTES:
    descargar(dominio)

# Parte B — Correspondencia de clases

PV, PD = DATOS / 'PV', DATOS / 'PD'
CARPETAS = {'color': PV/'raw/color', 'segmentada': PV/'raw/segmented',
            'pd_train': PD/'train', 'pd_test': PD/'test'}

def imagenes(d):
    return sorted(p for p in d.iterdir() if p.is_file() and not p.name.startswith('.')
                  and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp','.jfif','.gif','.tif','.tiff'})

inventario = pd.DataFrame([
    (origen, d.name, len(imagenes(d))) for origen, base in CARPETAS.items()
    for d in sorted(base.iterdir()) if d.is_dir() and not d.name.startswith('.')
], columns=['origen','etiqueta','archivos'])
display(inventario.groupby('origen').agg(clases=('etiqueta','size'), fotos=('archivos','sum')))
display(inventario.pivot(index='etiqueta', columns='origen', values='archivos').fillna(0).astype(int))

# B.2 Una etiqueta significa lo mismo en ambos dominios

pares = [
    ('Apple___Apple_scab', 'Apple Scab Leaf', 'manzana_sarna'),
    ('Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn Gray leaf spot', 'maiz_mancha_gris'),
    ('Grape___Black_rot', 'grape leaf black rot', 'uva_podredumbre_negra'),
    ('Potato___Early_blight', 'Potato leaf early blight', 'papa_tizon_temprano'),
    ('Potato___Late_blight', 'Potato leaf late blight', 'papa_tizon_tardio'),
    ('Squash___Powdery_mildew', 'Squash Powdery mildew leaf', 'calabaza_oidio'),
    ('Tomato___Bacterial_spot', 'Tomato leaf bacterial spot', 'tomate_mancha_bacteriana'),
    ('Tomato___Early_blight', 'Tomato Early blight leaf', 'tomate_tizon_temprano'),
    ('Tomato___Late_blight', 'Tomato leaf late blight', 'tomate_tizon_tardio'),
    ('Tomato___Leaf_Mold', 'Tomato mold leaf', 'tomate_moho'),
    ('Tomato___Septoria_leaf_spot', 'Tomato Septoria leaf spot', 'tomate_septoria'),
    ('Tomato___Tomato_mosaic_virus', 'Tomato leaf mosaic virus', 'tomate_mosaico')
]
tabla = pd.DataFrame(pares, columns=['PV','PD','clase']).rename_axis('id').reset_index()
assert all(tabla[c].is_unique for c in tabla)
for origen, base in CARPETAS.items():
    col = 'PV' if origen in ('color','segmentada') else 'PD'
    conteos = inventario[inventario.origen == origen].set_index('etiqueta').archivos
    tabla[origen] = tabla[col].map(conteos).fillna(0).astype(int)
tabla['criterio'] = 'Mismo cultivo y diagnóstico explícito'
display(tabla)
assert (tabla[list(CARPETAS)] > 0).all().all(), 'Revise las etiquetas sin imágenes'
def criterio(f):
    col = 'PD' if f.origen.startswith('pd_') else 'PV'
    if f.etiqueta in set(tabla[col]):
        return 'Incluida'
    if col == 'PD' and f.etiqueta not in set(inventario.query("origen == 'pd_test'").etiqueta):
        return 'Sin clase de prueba en PlantDoc'
    return 'Fuera de los 12 pares de diagnóstico explícito elegidos'
inventario['decision'] = inventario.apply(criterio, axis=1)

# Parte C — Control de calidad

mapa = json.loads((PV/'leaf-map.json').read_text())
def leer(p):
    with Image.open(p) as im:
        return ImageOps.exif_transpose(im).convert('RGB')

def huellas(im):
    exacta = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
    grises = np.asarray(im.convert('L').resize((32,32), Image.Resampling.LANCZOS), dtype=float)
    # Primeras frecuencias de la transformada discreta del coseno.
    frecuencias = DCT @ grises @ DCT.T
    firmas = []
    for m in (frecuencias, frecuencias.T * SIGNO, frecuencias * SIGNO * SIGNO.T,
              frecuencias.T * SIGNO.T):
        firmas.append(int.from_bytes(np.packbits(m > np.median(m)), 'big'))
    return exacta, firmas

DCT = np.cos(np.pi/32 * np.arange(8)[:,None] * (np.arange(32)+0.5))
SIGNO = (-1.)**np.arange(8)[None,:]
registros, errores, firmas = [], [], []
def relativa(p):
    return p.relative_to(DATOS).as_posix()

for fila in tqdm(list(tabla.itertuples()), desc='Clases'):
    seg = {p.stem.lower().removesuffix('_final_masked'): p
           for p in imagenes(CARPETAS['segmentada']/fila.PV)}
    for dom, parte, directorio in [('PV','pendiente',CARPETAS['color']/fila.PV),
                                   ('PD','train',PD/'train'/fila.PD), ('PD','test',PD/'test'/fila.PD)]:
        for p in imagenes(directorio):
            try:
                im = leer(p)
                sha, giros = huellas(im)
            except (OSError, ValueError) as exc:
                errores.append((relativa(p), str(exc)))
                continue
            ids, par = [], ''
            if dom == 'PV':
                clave = p.stem.split('___')[-1].strip().lower()
                ids = [x for x in mapa.get(clave, []) if x.startswith(fila.PV+':::')]
                q = seg.get(p.stem.lower())
                if q:
                    try:
                        if leer(q).size != im.size:
                            raise ValueError('Tamaño diferente')
                        par = relativa(q)
                    except (OSError, ValueError) as exc:
                        errores.append((relativa(q), str(exc)))
            registros.append((dom, parte, fila.id, fila.clase, relativa(p), par, '|'.join(ids), sha))
            firmas.append(giros)

df = pd.DataFrame(registros, columns=['dominio','split','id','clase','ruta','segmentada','hoja','sha256'])
pv = df.dominio.eq('PV')
print('Fotos válidas', len(df), '| incidencias de lectura', len(errores))
print('PV con ID de hoja', df.loc[pv,'hoja'].ne('').sum(), 'de', pv.sum())
print('PV con par segmentado', df.loc[pv,'segmentada'].ne('').sum())
assert df.loc[pv,'hoja'].ne('').any(), 'Revise el formato del mapa de hojas'
assert df.loc[pv].groupby('id').segmentada.apply(lambda s: s.ne('').any()).all()

# C.2 Agrupar antes de dividir

padre = list(range(len(df)))
def raiz(i):
    while padre[i] != i:
        padre[i] = padre[padre[i]]
        i = padre[i]
    return i

def unir(i,j):
    a,b = raiz(i), raiz(j)
    padre[max(a,b)] = min(a,b)

vistos, bloques, candidatos = {}, defaultdict(list), []
for i, fila in enumerate(tqdm(df.itertuples(), total=len(df))):
    for clave in [fila.sha256] + list(filter(None, fila.hoja.split('|'))):
        unir(i, vistos.setdefault(clave, i))
    for h in firmas[i]:
        posibles = set()
        for b in range(4):
            posibles.update(bloques.get((b, (h >> (16*b)) & 65535), ()))
        for j in sorted(posibles):
            distancia = (h ^ firmas[j][0]).bit_count()
            if distancia <= 3 and raiz(i) != raiz(j):
                candidatos.append((df.at[j,'ruta'], fila.ruta, distancia))
                unir(i,j)
    for b in range(4):
        bloques[b, (firmas[i][0] >> (16*b)) & 65535].append(i)

df['grupo'] = [raiz(i) for i in df.index]
print('Uniones perceptuales', len(candidatos), '| grupos', df.grupo.nunique())
print('Grupos con etiquetas diferentes', (df.groupby('grupo').id.nunique() > 1).sum())
print('Tamaño del grupo más grande', df.grupo.value_counts().max())

# Parte D — Particiones reproducibles

df['motivo'] = ''
def apartar(mask, motivo):
    df.loc[mask, ['split','motivo']] = ['excluido', motivo]

externos = set(df.loc[~pv,'grupo'])
prueba = set(df.loc[~pv & df.split.eq('test'),'grupo'])
apartar(~pv & df.split.eq('train') & df.grupo.isin(prueba), 'Coincide con prueba PD')
apartar(pv & df.grupo.isin(externos), 'Coincide con PD')
apartar(pv & df.groupby('grupo').id.transform('nunique').gt(1), 'Grupo con etiquetas distintas')
rng = np.random.default_rng(SEMILLA)
for clase, sub in df[pv & df.split.ne('excluido')].groupby('clase'):
    grupos = sub.groupby('grupo').size()
    grupos = grupos.loc[rng.permutation(grupos.index)]
    n = len(grupos)
    assert n >= 3, f'Grupos insuficientes para {clase}'
    acum = grupos.cumsum().to_numpy() / grupos.sum()
    a = 1 + np.argmin(abs(acum[:n-2] - .70))
    b = a + 1 + np.argmin(abs(acum[a:n-1] - .85))
    asignacion = dict(zip(grupos.index, ['train']*a + ['val']*(b-a) + ['test']*(n-b)))
    df.loc[sub.index,'split'] = sub.grupo.map(asignacion)

activos = df[df.split.ne('excluido')].copy()
resumen = pd.crosstab(activos.clase, activos.dominio + '_' + activos.split).reindex(tabla.clase, fill_value=0)
display(resumen)
display(resumen[['PV_train','PV_val','PV_test']].div(resumen.filter(like='PV_').sum(axis=1),axis=0).round(3))
print('Exclusiones', df.motivo.value_counts().drop('', errors='ignore').to_dict())

# D.2 Pruebas de integridad y reserva para k = 5 y k = 20

assert activos.ruta.is_unique
assert set(resumen.columns) == {'PV_train','PV_val','PV_test','PD_train','PD_test'}
assert (resumen[['PV_train','PV_val','PV_test','PD_test']] > 0).all().all()
for campo in ('grupo','sha256'):
    assert activos.groupby(campo).split.nunique().max() == 1
    assert activos.groupby(campo).dominio.nunique().max() == 1
assert activos.query("dominio == 'PV' and split == 'train'").groupby('id').segmentada.apply(lambda s:s.ne('').any()).all()
reserva = activos.query("dominio == 'PD' and split == 'train'").sample(frac=1, random_state=SEMILLA)
reserva = reserva.drop_duplicates('grupo').copy()
disponibles = reserva.groupby('clase').size().reindex(tabla.clase, fill_value=0)
resumen['PD_grupos_disponibles'] = disponibles
resumen['apta_k20'] = disponibles >= 20
reserva['orden'] = reserva.groupby('clase').cumcount() + 1
reserva = reserva[reserva.clase.isin(disponibles[disponibles >= 20].index) & (reserva.orden <= 20)]
reserva = reserva.sort_values(['id','orden'])
display(resumen[['PD_grupos_disponibles','apta_k20']])
print('Imágenes para k=5 y k=20', (reserva.orden <= 5).sum(), len(reserva))

# Parte E — Guardar los resultados

archivos = {
    'correspondencia':tabla, 'inventario':inventario, 'manifiesto':activos,
    'auditoria':df, 'resumen':resumen.reset_index(), 'reserva_plantdoc':reserva,
    'similares':pd.DataFrame(candidatos,columns=['ruta_a','ruta_b','distancia']),
    'errores':pd.DataFrame(errores,columns=['ruta','motivo'])
}
for nombre, datos in archivos.items():
    datos.to_csv(SALIDA/(nombre+'.csv'),index=False)
config = dict(semilla=SEMILLA, fuentes=FUENTES, clases=dict(zip(tabla.clase,tabla.id)),
              proporcion_pv=[.70,.15,.15], distancia_maxima=3, resolucion=224)
(SALIDA/'config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False))
paquete = RAIZ/'preparacion_P1.zip'
with zipfile.ZipFile(paquete,'w',zipfile.ZIP_DEFLATED) as z:
    for nombre in [n+'.csv' for n in archivos] + ['config.json']:
        z.write(SALIDA/nombre, nombre)
print('Tablas guardadas en', SALIDA)
print('Archivo preparado', paquete)
