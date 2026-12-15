from comun import BASE_LOCAL, DEMO, display

# Laboratorio 05 — ¿Qué revelan ocho píxeles del borde?

from pathlib import Path
import hashlib, json, zipfile, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from tqdm import tqdm

import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

LOCAL = BASE_LOCAL
CACHE = LOCAL/'Parcial_P1'
RAIZ = CACHE
OUT = RAIZ/'Ocho_pixeles'
OUT.mkdir(parents=True,exist_ok=True)
CACHE.mkdir(parents=True,exist_ok=True)
archivo = next((d/'preparacion_P1.zip' for d in (RAIZ,CACHE,LOCAL) if (d/'preparacion_P1.zip').is_file()),None)
if archivo is None: raise FileNotFoundError('Ejecute la preparación')
firma = hashlib.sha256(archivo.read_bytes()).hexdigest()
with zipfile.ZipFile(archivo) as z:
    cfg = json.loads(z.read('config.json'))
    pv = pd.read_csv(z.open('manifiesto.csv')).query("dominio == 'PV'").reset_index(drop=True)
clases = sorted(cfg['clases'],key=cfg['clases'].get)
assert pv.ruta.is_unique and pv.clase.map(cfg['clases']).eq(pv.id).all()
assert pv.groupby('grupo').split.nunique().max()==1 and pv.groupby('sha256').split.nunique().max()==1
assert DEMO or pv.split.value_counts().to_dict()=={'train':10001,'val':2139,'test':2150}
print('scikit-learn',sklearn.__version__)
display(pd.crosstab(pv.clase,pv.split))

# Parte B — Extraer las características

def puntos(w,h):
    return [(0,0),(w//2,0),(w-1,0),(w-1,h//2),(w-1,h-1),(w//2,h-1),(0,h-1),(0,h//2)]

def extraer(im):
    return np.array([im.getpixel(p) for p in puntos(*im.size)],dtype=np.uint8).reshape(24)

columnas = [f'p{i}_{canal}' for i in range(1,9) for canal in 'RGB']
ejemplo = np.arange(5*7*3,dtype=np.uint8).reshape(5,7,3)
assert np.array_equal(extraer(Image.fromarray(ejemplo)).reshape(8,3),
                      ejemplo[[0,0,0,2,4,4,4,2],[0,3,6,6,6,3,0,0]])

# B.2 Leer las fotos una sola vez

from comun import localizar

cache = OUT/('bordes_v1_'+firma[:12]+'.npz')
if not cache.exists():
    ubicacion = localizar('PV',pv)
    X = np.empty((len(pv),24),dtype=np.uint8)
    muestra = None
    for i,fila in enumerate(tqdm(pv.itertuples(),total=len(pv),desc='Extrayendo RGB')):
        with Image.open(ubicacion[fila.ruta]) as foto:
            im = ImageOps.exif_transpose(foto).convert('RGB')
        assert hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()==fila.sha256, fila.ruta
        X[i] = extraer(im)
        if muestra is None and fila.split=='train':
            muestra = np.array(im)
    tmp = cache.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,X=X,muestra=muestra,rutas=pv.ruta.to_numpy(dtype=str))
    tmp.replace(cache)
with np.load(cache,allow_pickle=False) as datos:
    assert np.array_equal(datos['rutas'],pv.ruta.to_numpy())
    X,muestra = datos['X'],datos['muestra']
assert X.shape==(len(pv),24) and X.dtype==np.uint8
print('Matriz de características',X.shape)

# B.3 Inspección visual

h,w = muestra.shape[:2]
fig,axes = plt.subplots(1,2,figsize=(11,4))
axes[0].imshow(muestra)
for i,(x,y) in enumerate(puntos(w,h),1):
    axes[0].scatter(x,y,s=170,color='darkred',edgecolor='white')
    axes[0].text(x,y,str(i),ha='center',va='center',color='white',fontsize=8)
axes[0].set(xlim=(-18,w+18),ylim=(h+18,-18),title='Ejemplo de entrenamiento')
axes[0].axis('off')
axes[1].imshow(extraer(Image.fromarray(muestra)).reshape(1,8,3))
axes[1].set(xticks=range(8),xticklabels=range(1,9),yticks=[],title='Los ocho colores de entrada')
fig.tight_layout()
fig.savefig(OUT/'ocho_puntos.png',dpi=160)
plt.close()

# Parte C — Entrenar sin ver la prueba

y = pv.id.to_numpy()
tr,va,te = [pv.split.eq(s).to_numpy() for s in ['train','val','test']]
mayor = int(np.bincount(y[tr]).argmax())
azar = 1/len(clases)
modelo = RandomForestClassifier(random_state=cfg['semilla'],n_jobs=-1)
modelo.fit(X[tr],y[tr])
assert modelo.n_features_in_==24
print('Clase mayoritaria',clases[mayor])
print(f'Azar uniforme {azar:.2%}')
print(f'Exactitud de validación {modelo.score(X[va],y[va]):.2%}')

# Parte D — Comparar en la prueba interna

pred = modelo.predict(X[te])
acc = accuracy_score(y[te],pred)
base = accuracy_score(y[te],np.full_like(pred,mayor))
f1 = f1_score(y[te],pred,average='macro',zero_division=0)
tabla = pd.DataFrame({'metodo':['Azar uniforme (esperado)','Clase mayoritaria','Random Forest · 8 píxeles'],
                      'exactitud':[azar,base,acc]})
tabla['diferencia_azar_pp'] = 100*(tabla.exactitud-azar)
display(tabla)
texto = (f'En {te.sum()} fotos de prueba se obtuvieron {(pred==y[te]).sum()} aciertos ({acc:.2%}). '
         f'La diferencia frente al azar fue {100*(acc-azar):+.2f} pp y frente a la clase mayoritaria '
         f'{100*(acc-base):+.2f} pp. F1 macro {f1:.2%}.')
print(texto)
reporte = pd.DataFrame(classification_report(y[te],pred,labels=range(len(clases)),target_names=clases,
                                             output_dict=True,zero_division=0)).T.loc[clases]
display(reporte.round(4))
fig,ax = plt.subplots(figsize=(9,3.5))
bars = ax.barh(tabla.metodo,100*tabla.exactitud,color=['#86939b','#266a83','#c45825'])
ax.bar_label(bars,fmt='%.2f%%',padding=4)
ax.set(xlim=(0,110),xlabel='Exactitud (%)',title='PlantVillage · prueba por grupos')
fig.tight_layout()
fig.savefig(OUT/'exactitud.png',dpi=180,bbox_inches='tight')
plt.close()

# Parte E — Guardar la evidencia

salida = pv.loc[te,['ruta','clase','id','grupo']].copy()
salida['prediccion'] = np.array(clases)[pred]
salida['acierto'] = pred==y[te]
salida.to_csv(OUT/'predicciones.csv',index=False)
tabla.to_csv(OUT/'metricas.csv',index=False)
reporte.to_csv(OUT/'por_clase.csv',index_label='clase')
info = dict(preparacion=firma,version=sklearn.__version__,parametros=modelo.get_params(),
            columnas=columnas,clases=clases,mayoritaria=clases[mayor],f1_macro=float(f1),resultado=texto)
(OUT/'protocolo.json').write_text(json.dumps(info,indent=2,ensure_ascii=False))
paquete = RAIZ/'Ocho_Pixeles_resultados.zip'
with zipfile.ZipFile(paquete,'w',zipfile.ZIP_DEFLATED) as z:
    for n in ['predicciones.csv','metricas.csv','por_clase.csv','protocolo.json','ocho_puntos.png','exactitud.png',cache.name]:
        z.write(OUT/n,n)
with zipfile.ZipFile(paquete) as z:
    assert z.testzip() is None
print(paquete)
