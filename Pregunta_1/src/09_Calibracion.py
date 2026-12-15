from comun import BASE_LOCAL, DEMO, display

# Laboratorio 09 — ¿Podemos confiar en la confianza del modelo?

# Parte A — Recuperar el experimento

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
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp
from sklearn.metrics import accuracy_score, f1_score
N_BINS = 10
import matplotlib.pyplot as plt

from tqdm import tqdm

LOCAL = BASE_LOCAL
RAIZ = LOCAL/'Parcial_P1'
CACHE = LOCAL/'Parcial_P1'
OUT = CACHE/'Calibracion_AB'
for carpeta in (RAIZ, CACHE, OUT):
    carpeta.mkdir(parents=True, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Dispositivo', device, '| PyTorch',torch.__version__, '| torchvision',torchvision.__version__)

# A.2 Verificar los archivos de los pasos 1 a 4

nombres = {'pruebas':'Evaluacion_Dominios_resultados.zip','datos':'preparacion_P1.zip','CNN':'CNN_A_resultados.zip','ResNet18':'ResNet18_B_resultados.zip'}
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
with zipfile.ZipFile(archivos['pruebas']) as z:
    protocolo = json.loads(z.read('protocolo.json'))
assert protocolo['entradas_sha256']=={k:firmas[k] for k in ('datos','CNN','ResNet18')}
assert protocolo['clases']==clases and protocolo['k']==0 and protocolo['particion']=='test'
val = df.query("dominio=='PV' and split=='val'").reset_index(drop=True)
assert len(val)==(24 if DEMO else 2139) and val.ruta.is_unique and set(val.id)==set(range(C))
assert val.ruta.str.startswith('PV/raw/color/').all()
assert all('..' not in Path(r).parts for r in val.ruta)
assert df.clase.map(cfg['clases']).eq(df.id).all()
for campo in ['grupo','sha256','ruta']:
    assert set(val[campo]).isdisjoint(df.loc[df.split!='val',campo])
print('Imágenes reservadas para temperatura',len(val))

# Parte B — Obtener los puntajes de validación

from comun import localizar

clave = hashlib.sha256(json.dumps(firmas,sort_keys=True).encode()).hexdigest()[:16]
cache_val = RAIZ/f'validacion_logits_{clave}.npz'
if not cache_val.exists():
    ubicacion = localizar('PV',val)
else:
    print('Se reutilizarán los puntajes de validación guardados.')

# B.2 Mantener el preprocesamiento del laboratorio 04

transform_test = transforms.Compose([
    transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize(exp['CNN']['media'],exp['CNN']['desv'])
])

class HojasValidacion(Dataset):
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

# B.3 Reconstruir y congelar ambas redes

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

# B.4 Guardar y comprobar los logits

if not cache_val.exists():
    partes = {m:[] for m in modelos}
    loader = DataLoader(HojasValidacion(val),batch_size=16,shuffle=False,num_workers=0)
    with torch.inference_mode():
        for x,_,_ in tqdm(loader,desc='Validación PV'):
            x = x.to(device)
            for m,red in modelos.items():
                partes[m].append(red(x).cpu().numpy())
    datos_val = {m:np.concatenate(v) for m,v in partes.items()}
else:
    with np.load(cache_val,allow_pickle=False) as datos:
        assert np.array_equal(datos['rutas'],val.ruta.to_numpy())
        datos_val = {m:datos[m] for m in modelos}

yv = val.id.to_numpy(dtype=int)
for m,Z in datos_val.items():
    assert Z.shape==(len(val),C) and np.isfinite(Z).all()
    p = Z.argmax(axis=1)
    resultados = [accuracy_score(yv,p),f1_score(yv,p,average='macro')]
    esperado = exp[m]['validacion']
    print(m,'| exactitud y F1',np.round(resultados,6))
    assert np.allclose(resultados,[esperado['acc'],esperado['f1']],atol=1e-6), 'Revise la caché, los pesos y las transformaciones'
if not cache_val.exists():
    tmp = cache_val.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,rutas=val.ruta.to_numpy(dtype=str),**datos_val)
    tmp.replace(cache_val)

# Parte C — Temperature Scaling

def nll(Z,y,T):
    escalado = np.asarray(Z,dtype=np.float64)/T
    return float(np.mean(logsumexp(escalado,axis=1)-escalado[np.arange(len(y)),y]))

def ajustar_temperatura(Z,y):
    opt = minimize_scalar(lambda u:nll(Z,y,np.exp(u)),method='bounded',
                          bounds=(np.log(.01),np.log(100)),options={'xatol':1e-8})
    assert opt.success and np.isfinite(opt.fun)
    T = float(np.exp(opt.x))
    if T<.0101 or T>99.9:
        print('Aviso. El óptimo está cerca de un límite de búsqueda.')
    assert nll(Z,y,T)<=nll(Z,y,1.)+1e-8
    return T

temperaturas = {m:ajustar_temperatura(Z,yv) for m,Z in datos_val.items()}
ajuste = pd.DataFrame([dict(modelo=m,T=temperaturas[m],n=len(yv),
             NLL_original=nll(Z,yv,1.),NLL_ajustada=nll(Z,yv,temperaturas[m])) for m,Z in datos_val.items()])
display(ajuste.round(6))
ajuste.to_csv(OUT/'temperaturas.csv',index=False)

# Parte D — Medir la calibración

def agrupar(conf,ok):
    conf = np.asarray(conf,dtype=float)
    ok = np.asarray(ok,dtype=float)
    assert len(conf)==len(ok)>0 and np.all((conf>=0)&(conf<=1))
    cortes = np.linspace(0,1,N_BINS+1)
    idx = np.searchsorted(cortes[1:-1],conf,side='right')
    filas = []
    for b in range(N_BINS):
        sel = idx==b
        n = int(sel.sum())
        c = conf[sel].mean() if n else np.nan
        a = ok[sel].mean() if n else np.nan
        filas.append(dict(intervalo=b,desde=cortes[b],hasta=cortes[b+1],n=n,
                          confianza=c,exactitud=a,aporte_pp=100*n*abs(c-a)/len(ok) if n else 0.))
    t = pd.DataFrame(filas)
    assert t.n.sum()==len(conf)
    return t

assert np.isclose(agrupar([.8]*5,[1,1,1,1,0]).aporte_pp.sum(),0.)
assert np.isclose(agrupar([.9,.9],[1,0]).aporte_pp.sum(),40.)
assert agrupar([1.],[1]).iloc[-1].n==1
print('Pruebas del cálculo de ECE superadas')

# D.2 Abrir las pruebas con las temperaturas ya fijadas

with zipfile.ZipFile(archivos['pruebas']) as z:
    pruebas = pd.read_csv(z.open('predicciones.csv'))
assert len(pruebas)==(96 if DEMO else 4498) and not pruebas.duplicated(['modelo','ruta']).any()
columnas = [f'logit_{j}' for j in range(C)]
filas, intervalos, individuales = [],[],[]
for m in modelos:
    for dom,n in [('PV',2150),('PD',99)]:
        g = pruebas[(pruebas.modelo==m)&(pruebas.dominio==dom)].reset_index(drop=True)
        ref = df[(df.dominio==dom)&(df.split=='test')].set_index('ruta')
        assert len(g)==len(ref)==(24 if DEMO else n) and set(g.ruta)==set(ref.index)
        y = g.real.to_numpy(dtype=int)
        assert np.array_equal(y,ref.loc[g.ruta,'id'])
        Z = g[columnas].to_numpy(dtype=np.float64)
        assert np.isfinite(Z).all() and np.array_equal(Z.argmax(1),g.pred)
        base = g[['modelo','dominio','ruta','real','pred','acierto']].copy()
        for etapa,T in [('original',1.),('calibrada',temperaturas[m])]:
            probs = softmax(Z/T,axis=1)
            pred = probs.argmax(1)
            conf = probs.max(1)
            ok = pred==y
            assert np.array_equal(pred,g.pred) and np.array_equal(ok,g.acierto)
            if etapa=='original':
                assert np.allclose(conf,g.confianza,atol=2e-6)
            base['confianza_'+etapa] = conf
            bins = agrupar(conf,ok)
            intervalos.append(bins.assign(modelo=m,dominio=dom,etapa=etapa))
            filas.append(dict(modelo=m,dominio=dom,etapa=etapa,T=T,n=len(g),
                              exactitud_pct=100*ok.mean(),confianza_pct=100*conf.mean(),
                              sesgo_pp=100*(conf.mean()-ok.mean()),ECE_pp=bins.aporte_pp.sum(),
                              NLL=nll(Z,y,T),intervalos_ocupados=int((bins.n>0).sum())))
        individuales.append(base)
metricas = pd.DataFrame(filas)
bins = pd.concat(intervalos,ignore_index=True)
individual = pd.concat(individuales,ignore_index=True)
assert metricas.groupby(['modelo','dominio']).exactitud_pct.nunique().eq(1).all()
display(metricas.round(4))
cambios = metricas.pivot(index=['modelo','dominio'],columns='etapa',values='ECE_pp')
cambios['reduccion_ECE_pp'] = cambios.original-cambios.calibrada
display(cambios.round(3))
print('Reducción positiva = menor ECE. Un valor negativo indica que el ECE aumentó.')

# Parte E — Diagramas de confiabilidad

from matplotlib.ticker import PercentFormatter
colores = {'original':'#b94a28','calibrada':'#116982'}
for m in modelos:
    fig,axes = plt.subplots(2,2,figsize=(11,7.8),gridspec_kw={'height_ratios':[3,1]},sharex='col')
    for j,dom in enumerate(['PV','PD']):
        ax,hist = axes[:,j]
        ax.plot([0,1],[0,1],'--',color='gray',lw=1.3,label='Calibración ideal')
        for i,etapa in enumerate(colores):
            b = bins[(bins.modelo==m)&(bins.dominio==dom)&(bins.etapa==etapa)]
            t = b[b.n>0]
            color = colores[etapa]
            etiqueta = f'{etapa.capitalize()} · ECE {b.aporte_pp.sum():.2f} pp'
            ax.scatter(t.confianza,t.exactitud,s=38+170*np.sqrt(t.n/b.n.sum()),
                       color=color,alpha=.8,edgecolors='white',marker=['o','D'][i],label=etiqueta)
            hist.bar((t.desde+t.hasta)/2+(i-.5)*.04,t.n,width=.038,color=color)
        ax.set(title=('PlantVillage' if dom=='PV' else 'PlantDoc')+f' · n = {b.n.sum()}',
               xlim=(-.025,1.025),ylim=(-.035,1.04),ylabel='Exactitud observada')
        ax.legend(loc='upper left',fontsize=8)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.18)
        hist.set_yscale('log')
        hist.set_ylim(.7,b.n.max()*2+2)
        hist.set(xlabel='Confianza',ylabel='Fotos (log)')
        hist.set_xticks(np.linspace(0,1,6))
        hist.xaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle(f'{m} · Confiabilidad antes y después de calibrar · T = {temperaturas[m]:.3f}')
    fig.tight_layout()
    fig.savefig(OUT/f'confiabilidad_{m}.png',dpi=180,bbox_inches='tight')
    plt.close()
    plt.close(fig)

# E.2 Exportar la evidencia

for nombre,tabla in [('metricas',metricas),('intervalos',bins),('confianza_por_imagen',individual),
                     ('cambios',cambios.reset_index())]:
    tabla.to_csv(OUT/(nombre+'.csv'),index=False)
config = dict(entradas=firmas,clases=clases,ajuste='PlantVillage val',criterio='NLL',
              limites_T=[.01,100],T=temperaturas,intervalos=N_BINS,torch=str(torch.__version__),
              torchvision=str(torchvision.__version__),n_validacion=len(val))
(OUT/'protocolo.json').write_text(json.dumps(config,indent=2,ensure_ascii=False))
paquete = CACHE/'Calibracion_resultados.zip'
with zipfile.ZipFile(paquete,'w',zipfile.ZIP_DEFLATED) as z:
    for nombre in ['temperaturas.csv','metricas.csv','intervalos.csv','confianza_por_imagen.csv',
                   'cambios.csv','protocolo.json','confiabilidad_CNN.png','confiabilidad_ResNet18.png']:
        z.write(OUT/nombre,nombre)
    z.write(cache_val,'logits_validacion.npz')
with zipfile.ZipFile(paquete) as z:
    assert len(z.namelist())==9 and z.testzip() is None
if RAIZ!=CACHE:
    shutil.copyfile(paquete,RAIZ/paquete.name)
print('Paquete comprobado',RAIZ/paquete.name)
