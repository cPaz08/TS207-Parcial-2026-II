from comun import BASE_LOCAL, DEMO, display

# Laboratorio 04 — Del laboratorio al campo

# Parte A — Preparar la evaluación

from pathlib import Path
import hashlib, io, json, shutil, zipfile
import numpy as np
import pandas as pd
import sympy.logic.boolalg
import torch
import torchvision
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support
import matplotlib.pyplot as plt

from tqdm import tqdm

LOCAL = BASE_LOCAL
RAIZ = LOCAL/'Parcial_P1'
CACHE = LOCAL/'Parcial_P1'
OUT = CACHE/'Evaluacion_AB'
for carpeta in (RAIZ, CACHE, OUT):
    carpeta.mkdir(parents=True, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Dispositivo', device, '| PyTorch',torch.__version__, '| torchvision',torchvision.__version__)

# A.2 ¿Estamos usando los modelos correctos?

nombres = {'datos':'preparacion_P1.zip','CNN':'CNN_A_resultados.zip','ResNet18':'ResNet18_B_resultados.zip'}
archivos = {}
for clave, nombre in nombres.items():
    ruta = next((d/nombre for d in (RAIZ,CACHE,LOCAL) if (d/nombre).is_file()), None)
    if ruta is None: raise FileNotFoundError(nombre)
    archivos[clave] = ruta
    print(clave, ruta)

def firma(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

firmas = {k:firma(p) for k,p in archivos.items()}
with zipfile.ZipFile(archivos['datos']) as z:
    cfg = json.loads(z.read('config.json'))
    df = pd.read_csv(z.open('manifiesto.csv'),keep_default_na=False)
    resumen = pd.read_csv(z.open('resumen.csv')).set_index('clase')

clases = sorted(cfg['clases'],key=cfg['clases'].get)
C = len(clases)
assert C == 12 and [cfg['clases'][c] for c in clases] == list(range(C))
exp = {}
for nombre in ['CNN','ResNet18']:
    with zipfile.ZipFile(archivos[nombre]) as z:
        e = json.loads(z.read('experimento.json'))
    assert not e['rapido'] and e['mejor_epoca']>=1, f'Revise la ejecución de {nombre}'
    assert e['zip_sha256']==firmas['datos'] and e['clases']==clases, 'Las particiones o las clases difieren'
    assert e['resolucion']==cfg['resolucion']==224
    exp[nombre] = e
    print(nombre, '| época',e['mejor_epoca'], '| F1 de validación', round(e['validacion']['f1'],4))
for clave in ('media','desv'):
    assert exp['CNN'][clave] == exp['ResNet18'][clave]

# A.3 Separar las dos pruebas

assert df.ruta.is_unique and df.clase.map(cfg['clases']).eq(df.id).all()
for campo in ['grupo','sha256']:
    assert df.groupby(campo)[['dominio','split']].nunique().max().max()==1
pruebas = {}
for dom, total, prefijo in [('PV',2150,'PV/raw/color/'),('PD',99,'PD/test/')]:
    t = df[(df.dominio==dom) & (df.split=='test')].reset_index(drop=True)
    assert len(t)==(24 if DEMO else total) and set(t.id)==set(range(C))
    assert all(r.startswith(prefijo) and '..' not in Path(r).parts for r in t.ruta)
    assert t.clase.value_counts().reindex(clases).eq(resumen.loc[clases,dom+'_test']).all()
    pruebas[dom] = t
    print(dom, '| fotos',len(t),'| grupos',t.grupo.nunique())
display(resumen.loc[clases,['PV_test','PD_test']])

# Parte B — Cargar las imágenes

from comun import localizar

ubicacion = {}
for dom,t in pruebas.items():
    ubicacion.update(localizar(dom,t))
print('Fotos localizadas',len(ubicacion))

# B.2 Mantener el preprocesamiento de validación

transform_test = transforms.Compose([
    transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize(exp['CNN']['media'],exp['CNN']['desv'])
])

class HojasPrueba(Dataset):
    def __init__(self, tabla):
        self.tabla = tabla.reset_index(drop=True)
    def __len__(self):
        return len(self.tabla)
    def __getitem__(self,i):
        fila = self.tabla.iloc[i]
        with Image.open(ubicacion[fila.ruta]) as foto:
            im = ImageOps.exif_transpose(foto).convert('RGB')
        huella = hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
        if huella != fila.sha256:
            raise ValueError(f'Los píxeles difieren del paso 1. Revise archivo y versión de Pillow para {fila.ruta}')
        return transform_test(im),int(fila.id),fila.ruta

loaders = {dom:DataLoader(HojasPrueba(t),batch_size=16,shuffle=False,
                          num_workers=0,pin_memory=device.type=='cuda') for dom,t in pruebas.items()}
for dom, loader in loaders.items():
    print(dom, len(loader.dataset), 'imágenes en', len(loader), 'lotes')

# Parte C — Recuperar los modelos A y B

from cnn_hojas import CNNHojas

modelos = {'CNN':CNNHojas(C),'ResNet18':resnet18(weights=None,num_classes=C)}
for nombre, fichero in [('CNN','cnn_mejor.pt'),('ResNet18','resnet18_mejor.pt')]:
    with zipfile.ZipFile(archivos[nombre]) as z:
        estado = torch.load(io.BytesIO(z.read(fichero)),map_location='cpu',weights_only=True)
    red = modelos[nombre]
    red.load_state_dict(estado,strict=True)
    red.requires_grad_(False).eval().to(device)
    print(nombre, '| parámetros',sum(p.numel() for p in red.parameters()),'| modo evaluación',not red.training)
del estado

# C.2 Dos redes × dos dominios

@torch.inference_mode()
def evaluar_dominio(dom, loader):
    partes = []
    for x, y, rutas in tqdm(loader,desc='Prueba '+dom):
        x = x.to(device)
        for nombre, red in modelos.items():
            logits = red(x).cpu()
            assert logits.shape==(len(y),C) and torch.isfinite(logits).all()
            confianza, pred = logits.softmax(dim=1).max(dim=1)
            lote = pd.DataFrame({'dominio':dom,'modelo':nombre,'ruta':list(rutas),
                                 'real':y.numpy(),'pred':pred.numpy(),'confianza':confianza.numpy()})
            for j in range(C):
                lote[f'logit_{j}'] = logits[:,j].numpy()
            partes.append(lote)
    return pd.concat(partes,ignore_index=True)

predicciones = pd.concat([evaluar_dominio(d,l) for d,l in loaders.items()],ignore_index=True)
predicciones['clase_real'] = predicciones.real.map(dict(enumerate(clases)))
predicciones['clase_predicha'] = predicciones.pred.map(dict(enumerate(clases)))
predicciones['acierto'] = predicciones.real.eq(predicciones.pred)
for (m,d), g in predicciones.groupby(['modelo','dominio']):
    assert g.ruta.tolist()==pruebas[d].ruta.tolist()
    assert g.real.tolist()==pruebas[d].id.tolist()
assert len(predicciones)==2*sum(map(len,pruebas.values()))
display(predicciones.groupby(['modelo','dominio']).acierto.agg(['size','sum']).rename(columns={'size':'fotos','sum':'aciertos'}))

# Parte D — Cuantificar la generalización

globales, detalle, matrices = [], [], {}
for (m,d), g in predicciones.groupby(['modelo','dominio']):
    y, p = g.real,g.pred
    cm = confusion_matrix(y,p,labels=range(C))
    matrices[m,d] = cm
    acc = accuracy_score(y,p)
    f1 = f1_score(y,p,labels=range(C),average='macro',zero_division=0)
    prec, rec, fc, n = precision_recall_fscore_support(y,p,labels=range(C),zero_division=0)
    assert np.isclose(fc.mean(),f1) and np.isclose(cm.trace()/cm.sum(),acc)
    globales.append(dict(modelo=m,dominio=d,fotos=len(g),aciertos=int(cm.trace()),
                          errores=int(len(g)-cm.trace()),exactitud=acc,f1_macro=f1))
    for i,c in enumerate(clases):
        detalle.append(dict(modelo=m,dominio=d,clase=c,fotos=n[i],precision=prec[i],
                            sensibilidad=rec[i],f1=fc[i],FN=n[i]-cm[i,i],FP=cm[:,i].sum()-cm[i,i]))
metricas = pd.DataFrame(globales)
por_clase = pd.DataFrame(detalle)
display(metricas)
display(por_clase.query("dominio=='PD'").pivot(index='clase',columns='modelo',values='f1').reindex(clases).round(4))

# D.2 ¿Cuántos puntos se pierden en campo?

filas = []
for m in modelos:
    t = metricas[metricas.modelo==m].set_index('dominio')
    for met in ['exactitud','f1_macro']:
        a,b = t.loc['PV',met], t.loc['PD',met]
        filas.append(dict(modelo=m,metrica=met,PV_pct=100*a,PD_pct=100*b,brecha_pp=100*(a-b)))
brechas = pd.DataFrame(filas)
display(brechas.round(2))
fig, axes = plt.subplots(1,2,figsize=(11,4.5),sharey=True)
for ax, (met,titulo) in zip(axes,[('exactitud','Exactitud'),('f1_macro','F1 macro')]):
    t = brechas[brechas.metrica==met]
    for i,(d,color) in enumerate([('PV','#15576d'),('PD','#c65927')]):
        barras = ax.bar(np.arange(len(t))+(i-.5)*.35,t[d+'_pct'],.35,label=d,color=color)
        ax.bar_label(barras,fmt='%.2f',padding=3)
    ax.set_xticks(range(len(t)),t.modelo)
    ax.set(title=titulo,ylim=(0,112),yticks=range(0,101,20))
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('Porcentaje')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2)
fig.tight_layout(rect=(0,.08,1,1))
fig.savefig(OUT/'brechas.png',dpi=180,bbox_inches='tight')
plt.close()

# Parte E — Interpretar las confusiones fuera de dominio

cortas = ['Manzana · sarna','Maíz · mancha gris','Uva · podredumbre negra',
          'Papa · temprano','Papa · tardío','Calabaza · oídio','Tomate · mancha bact.',
          'Tomate · temprano','Tomate · tardío','Tomate · moho','Tomate · septoria','Tomate · mosaico']
assert clases==['manzana_sarna','maiz_mancha_gris','uva_podredumbre_negra','papa_tizon_temprano',
                'papa_tizon_tardio','calabaza_oidio','tomate_mancha_bacteriana','tomate_tizon_temprano',
                'tomate_tizon_tardio','tomate_moho','tomate_septoria','tomate_mosaico']
for (m,d), cm in matrices.items():
    n = cm.sum(axis=1)
    pct = 100*cm/n[:,None]
    for tipo, valores in [('conteos',cm),('porcentajes',pct)]:
        pd.DataFrame(valores,index=clases,columns=clases).to_csv(OUT/f'{m}_{d}_{tipo}.csv',index_label='real')
    if d!='PD':
        continue
    fig,ax = plt.subplots(figsize=(11,9))
    mapa = ax.imshow(pct,cmap='Blues',vmin=0,vmax=100)
    ax.set_xticks(range(C),cortas,rotation=55,ha='right')
    ax.set_yticks(range(C),[f'{c} (n={k})' for c,k in zip(cortas,n)])
    ax.set(title=f'{m} en PlantDoc · {cm.trace()} aciertos de {cm.sum()}',xlabel='Predicción',ylabel='Clase real')
    for i,j in zip(*np.nonzero(cm)):
        ax.text(j,i,f'{cm[i,j]}\n{pct[i,j]:.0f}%',ha='center',va='center',fontsize=8,
                color='white' if pct[i,j]>=55 else '#122838')
    fig.colorbar(mapa,ax=ax,shrink=.75,label='Porcentaje de la fila')
    fig.tight_layout()
    fig.savefig(OUT/f'{m}_PD_matriz.png',dpi=180,bbox_inches='tight')
    plt.close()

# E.2 Comentar los errores con evidencia

campo = predicciones[predicciones.dominio=='PD']
errores = (campo[~campo.acierto].groupby(['modelo','clase_real','clase_predicha']).size()
           .reset_index(name='casos').sort_values(['modelo','casos','clase_real','clase_predicha'],
                                                   ascending=[True,False,True,True]))
errores['soporte'] = errores.clase_real.map(resumen.PD_test)
errores['porcentaje_fila'] = 100*errores.casos/errores.soporte
comentarios = []
for m in modelos:
    t = errores[errores.modelo==m]
    b = brechas.query("modelo == @m and metrica == 'f1_macro'").iloc[0]
    comentarios.append(f'{m} obtuvo F1 macro de {b.PV_pct:.2f}% en PV y {b.PD_pct:.2f}% en PD. '
                       f'La brecha PV menos PD fue de {b.brecha_pp:.2f} puntos porcentuales.')
    if t.empty:
        comentarios.append('No hubo errores en esta muestra externa.')
    else:
        display(t.head(5).round(2))
        r = t.iloc[0]
        comentarios.append(f'Una de las confusiones más frecuentes fue clasificar {r.clase_real} como '
                           f'{r.clase_predicha} en {r.casos} de {r.soporte} fotos de esa clase ({r.porcentaje_fila:.1f}%).')
    papa = por_clase.query("modelo == @m and dominio == 'PD' and clase == 'papa_tizon_tardio'").iloc[0]
    comentarios.append(f'Para tizón tardío de la papa se registraron {papa.FN} falsos negativos '
                       f'entre {papa.fotos} casos y {papa.FP} falsos positivos.')
cruce = campo.pivot(index='ruta',columns='modelo',values='acierto')
assert len(cruce)==(24 if DEMO else 99) and not cruce.isna().any().any()
comentarios.append(f'Ambos fallaron en {(~cruce.CNN & ~cruce.ResNet18).sum()} fotos. '
                   f'Solo acertó la CNN en {(cruce.CNN & ~cruce.ResNet18).sum()} y solo ResNet-18 '
                   f'en {(~cruce.CNN & cruce.ResNet18).sum()}.')
comentarios.append(f'La prueba externa contiene {len(cruce)} imágenes. '
                   'Las diferencias pueden reflejar cambios de captura, composición de clases o ruido de etiquetas.')
texto = '\n\n'.join(comentarios)
print(texto)

# Parte F — Exportar resultados

tablas = {'metricas':metricas,'por_clase':por_clase,'brechas':brechas,
          'predicciones':predicciones,'confusiones_PD':errores}
for nombre, tabla in tablas.items():
    tabla.to_csv(OUT/(nombre+'.csv'),index=False)
(OUT/'comentario.txt').write_text(texto,encoding='utf-8')
protocolo = dict(clases=clases,entradas_sha256=firmas,epocas={m:e['mejor_epoca'] for m,e in exp.items()},
                 particion='test', k=0, fotos={d:len(t) for d,t in pruebas.items()},resolucion=224,
                 media=exp['CNN']['media'],desv=exp['CNN']['desv'],pytorch=str(torch.__version__),
                 torchvision=str(torchvision.__version__),regla='argmax',brecha='100 * (PV - PD)')
(OUT/'protocolo.json').write_text(json.dumps(protocolo,ensure_ascii=False,indent=2),encoding='utf-8')
lista = [n+'.csv' for n in tablas]+['comentario.txt','protocolo.json','brechas.png']
lista += [f'{m}_PD_matriz.png' for m in modelos]
lista += [f'{m}_{d}_{tipo}.csv' for m,d in matrices for tipo in ['conteos','porcentajes']]
paquete = CACHE/'Evaluacion_Dominios_resultados.zip'
with zipfile.ZipFile(paquete,'w',zipfile.ZIP_DEFLATED) as z:
    for nombre in lista:
        z.write(OUT/nombre,nombre)
with zipfile.ZipFile(paquete) as z:
    assert z.testzip() is None and len(z.namelist())==18
if RAIZ!=CACHE:
    shutil.copyfile(paquete,RAIZ/paquete.name)
print('Paquete verificado',RAIZ/paquete.name)
