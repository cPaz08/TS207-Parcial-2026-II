from comun import BASE_LOCAL, DEMO, display

# Laboratorio 06 — ¿Dónde se concentra Grad-CAM?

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
import torch.nn.functional as F
LOTE = 8
UMBRAL = 20
import matplotlib.pyplot as plt

from tqdm import tqdm

LOCAL = BASE_LOCAL
RAIZ = LOCAL/'Parcial_P1'
CACHE = LOCAL/'Parcial_P1'
OUT = CACHE/'GradCAM_P1'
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

# A.3 Seleccionar ejemplos comparables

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
objetivos = ['papa_tizon_tardio','tomate_tizon_temprano']
ejemplos = {(d,c):t[t.clase==c].sort_values('ruta').sample(n=2,random_state=42).ruta.tolist()
            for d,t in pruebas.items() for c in objetivos}
elegidas = {r for lista in ejemplos.values() for r in lista}
assert len(elegidas)==8

# Parte B — Preparar las máscaras de hoja

from comun import localizar

seg = pruebas['PV'].segmentada
assert seg.str.startswith('PV/raw/segmented/').all() and seg.is_unique
assert all('..' not in Path(p).parts for p in seg)
assert all(Path(a).stem.lower()==Path(b).stem.lower().removesuffix('_final_masked')
           for a,b in zip(pruebas['PV'].ruta,seg))
rutas_pv = pd.DataFrame({'ruta':pd.concat([pruebas['PV'].ruta,seg],ignore_index=True)})
ubicacion = localizar('PV',rutas_pv)
ubicacion.update(localizar('PD',pruebas['PD']))
print('Archivos localizados',len(ubicacion))

# B.2 Verificar la alineación antes de medir

transform_test = transforms.Compose([
    transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize(exp['CNN']['media'],exp['CNN']['desv'])
])

def leer(ruta):
    with Image.open(ubicacion[ruta]) as im:
        return ImageOps.exif_transpose(im).convert('RGB')

def preparar(fila):
    im = leer(fila.ruta)
    if hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()!=fila.sha256:
        raise ValueError('Foto distinta a la del paso 1: '+fila.ruta)
    mask = np.zeros((224,224),dtype=bool)
    if fila.dominio=='PV':
        seg = leer(fila.segmentada)
        assert im.size==seg.size
        binaria = np.max(np.asarray(seg),axis=2)>UMBRAL
        mask = np.asarray(Image.fromarray(binaria.astype('uint8')).resize((224,224),Image.Resampling.NEAREST))>0
    return transform_test(im),mask

def rgb(x):
    return (x.permute(1,2,0)*torch.tensor(exp['CNN']['desv'])+torch.tensor(exp['CNN']['media'])).clamp(0,1).numpy()

fig,axes = plt.subplots(3,4,figsize=(13,10))
for ax,clase in zip(axes.flat,clases):
    fila = pruebas['PV'].query('clase == @clase').iloc[0]
    x,mask = preparar(fila)
    ax.imshow(rgb(x))
    ax.contour(mask.astype(float),levels=[.5],colors='cyan',linewidths=1)
    ax.set_title(f'{clase} · {mask.mean():.0%}',fontsize=9)
    ax.axis('off')
fig.tight_layout()
fig.savefig(OUT/'control_mascaras.png',dpi=150)
plt.close()

# Parte C — Implementar Grad-CAM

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

# C.2 De los gradientes al mapa

capas = {'CNN':modelos['CNN'].features[-1], 'ResNet18':modelos['ResNet18'].layer4}

@torch.enable_grad()
def gradcam(nombre,x):
    red = modelos[nombre]
    red.eval()
    memoria = {}
    def capturar(modulo,entrada,salida):
        memoria['A'] = salida.requires_grad_(True)
    hook = capas[nombre].register_forward_hook(capturar)
    try:
        logits = red(x)
        pred = logits.argmax(dim=1)
        score = logits.gather(1,pred[:,None]).sum()
        A = memoria['A']
        grad, = torch.autograd.grad(score,A)
        pesos = grad.mean(dim=(2,3),keepdim=True)
        mapa = (pesos*A.detach()).sum(dim=1,keepdim=True).relu()
        mapa = F.interpolate(mapa,size=x.shape[-2:],mode='bilinear',align_corners=False)[:,0]
        assert torch.isfinite(mapa).all()
        conf = logits.detach().softmax(1).amax(1)
        return pred.cpu().numpy(),conf.cpu().numpy(),mapa.cpu().numpy()
    finally:
        hook.remove()

lote = torch.stack([preparar(f)[0] for f in pruebas['PV'].head(2).itertuples()]).to(device)
for nombre,red in modelos.items():
    pred,conf,mapas = gradcam(nombre,lote)
    with torch.no_grad():
        normal = red(lote).argmax(1).cpu().numpy()
    assert np.array_equal(pred,normal) and mapas.shape==(2,224,224)
    assert all(p.grad is None for p in red.parameters())
    print(nombre, '· predicciones sin cambios · mapas',mapas.shape)

# Parte D — Medir la activación dentro de la hoja

class Fotos(Dataset):
    def __init__(self,t):
        self.tabla = t
    def __len__(self):
        return len(self.tabla)
    def __getitem__(self,i):
        x,m = preparar(self.tabla.iloc[i])
        return i,x,m

def medir(cam,mask,dom):
    masa = cam.sum(dtype=np.float64)
    if dom!='PV':
        return np.nan,np.nan,'sin_mascara'
    area = mask.mean()
    if not 0<area<1:
        return area,np.nan,'mascara_invalida'
    if masa<=0:
        return area,np.nan,'mapa_nulo'
    return area,float(cam[mask].sum(dtype=np.float64)/masa),'valida'

m = np.array([[True,False],[True,False]])
assert medir(np.ones((2,2)),m,'PV')[1]==.5
assert medir(m.astype(float),m,'PV')[1]==1
assert medir(np.zeros((2,2)),m,'PV')[2]=='mapa_nulo'

filas,visuales = [],{}
for dom,t in pruebas.items():
    loader = DataLoader(Fotos(t),batch_size=LOTE,shuffle=False,num_workers=0)
    for indices,x,mascaras in tqdm(loader,desc='Grad-CAM '+dom):
        entrada = x.to(device)
        for nombre in modelos:
            pred,conf,cams = gradcam(nombre,entrada)
            for j,i in enumerate(indices.tolist()):
                f = t.iloc[i]
                mask = mascaras[j].numpy()
                area,r,estado = medir(cams[j],mask,dom)
                filas.append(dict(modelo=nombre,dominio=dom,ruta=f.ruta,grupo=f.grupo,real=f.clase,
                    predicha=clases[pred[j]],acierto=bool(f.id==pred[j]),confianza=float(conf[j]),
                    area=area,dentro=r,fuera=1-r,exceso_pp=100*(r-area),estado=estado,
                    revisar_area=bool(dom=='PV' and (area<.05 or area>.95))))
                if f.ruta in elegidas:
                    visuales[nombre,f.ruta] = (rgb(x[j]),mask,cams[j])
resultados = pd.DataFrame(filas)
assert len(resultados)==2*sum(map(len,pruebas.values()))
assert not resultados.duplicated(['modelo','ruta']).any()
display(pd.crosstab([resultados.modelo,resultados.dominio],resultados.estado))
print('Fotos con área extrema',resultados.loc[resultados.revisar_area,'ruta'].nunique())
control = resultados.groupby(['modelo','dominio']).acierto.sum().to_dict()
print('Aciertos por modelo y dominio',control)

# D.2 Comparar ambas redes

validas = resultados.query("estado=='valida'").copy()
assert set(validas.modelo)==set(modelos), 'Revise el control de máscaras y los mapas nulos'
def resumir(datos,campos):
    tabla = datos.groupby(campos).agg(n=('dentro','size'),dentro_pct=('dentro','mean'),
        fuera_pct=('fuera','mean'),mediana_pct=('dentro','median'),desv_pp=('dentro','std'),
        area_pct=('area','mean'),exceso_pp=('exceso_pp','mean')).reset_index()
    for col in ['dentro_pct','fuera_pct','mediana_pct','desv_pp','area_pct']:
        tabla[col] *= 100
    return tabla

globales = resumir(validas,['modelo'])
detalle = resumir(validas,['modelo','real'])
pares = validas.pivot(index='ruta',columns='modelo',values='dentro').dropna()
assert len(pares)>0
pares['ResNet_menos_CNN_pp'] = 100*(pares.ResNet18-pares.CNN)
display(globales.round(2))
print('Fotos comparables',len(pares),'| Diferencia media ResNet menos CNN (pp)',round(pares.ResNet_menos_CNN_pp.mean(),2))
v = detalle.pivot(index='real',columns='modelo',values='exceso_pp').reindex(clases)
display(v.round(2))
ax = v.plot.barh(figsize=(10,6),color=['#195d73','#c5622e'])
ax.axvline(0,color='black',lw=.8)
ax.set(xlabel='Activación dentro de la hoja menos área de hoja (pp)',ylabel='',title='PlantVillage · contraste con una distribución uniforme')
plt.tight_layout()
plt.savefig(OUT/'concentracion.png',dpi=170,bbox_inches='tight')
plt.close()

# Parte E — Comparación visual

indice = resultados.set_index(['modelo','ruta'])
figuras = []
for clase in objetivos:
    fig,axes = plt.subplots(4,3,figsize=(13,15))
    fig.suptitle('Clase real · '+clase.replace('_',' '),fontsize=16)
    for i,dom in enumerate(['PV','PV','PD','PD']):
        ruta = ejemplos[dom,clase][i%2]
        axes[i,0].imshow(visuales['CNN',ruta][0])
        axes[i,0].set_title(('PlantVillage' if dom=='PV' else 'PlantDoc')+f' · foto {i%2+1}')
        for k,nombre in enumerate(modelos,1):
            foto,mask,cam = visuales[nombre,ruta]
            f = indice.loc[(nombre,ruta),:]
            ax = axes[i,k]
            ax.imshow(foto)
            if cam.max()>0:
                intensidad = cam/cam.max()
                ax.imshow(intensidad,cmap='inferno',vmin=0,vmax=1,alpha=.75*intensidad)
            if dom=='PV' and 0<mask.mean()<1:
                ax.contour(mask.astype(float),levels=[.5],colors='cyan',linewidths=.9)
            nota = f' · hoja {f.dentro:.1%}' if pd.notna(f.dentro) else ''
            if cam.max()==0:
                nota = ' · mapa nulo'
            ax.set_title(f'{nombre} · {f.predicha}\nConfianza {f.confianza:.1%}{nota}',fontsize=10)
        for ax in axes[i]:
            ax.axis('off')
    fig.tight_layout(rect=(0,0,1,.97))
    nombre_fig = 'gradcam_'+clase+'.png'
    figuras.append(nombre_fig)
    fig.savefig(OUT/nombre_fig,dpi=150,bbox_inches='tight')
    plt.close()
    plt.close(fig)

# E.2 Conservar las mediciones

archivos_csv = {'por_imagen':resultados,'resumen':globales,'por_clase':detalle,
                'pares':pares.reset_index(),'ejemplos':pd.DataFrame([
                    dict(clase=c,dominio=d,fila_figura=i+1+(2 if d=='PD' else 0),ruta=r)
                    for (d,c),lista in ejemplos.items() for i,r in enumerate(lista)])}
for nombre,tabla in archivos_csv.items():
    tabla.to_csv(OUT/(nombre+'.csv'),index=False)
protocolo = dict(entradas=firmas,objetivo='clase predicha, antes de softmax',umbral_rgb=UMBRAL,
                 capas={'CNN':'features[-1]','ResNet18':'layer4'},semilla=42,clases=clases,
                 torch=str(torch.__version__),torchvision=str(torchvision.__version__),lote=LOTE)
(OUT/'protocolo.json').write_text(json.dumps(protocolo,indent=2,ensure_ascii=False))
lista = [n+'.csv' for n in archivos_csv]+figuras+['protocolo.json','control_mascaras.png','concentracion.png']
paquete = CACHE/'GradCAM_resultados.zip'
with zipfile.ZipFile(paquete,'w',zipfile.ZIP_DEFLATED) as z:
    for nombre in lista:
        z.write(OUT/nombre,nombre)
with zipfile.ZipFile(paquete) as z:
    assert z.testzip() is None and len(z.namelist())==10
if RAIZ!=CACHE:
    shutil.copyfile(paquete,RAIZ/paquete.name)
print('ZIP verificado',RAIZ/paquete.name)
