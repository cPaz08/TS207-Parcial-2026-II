from comun import BASE_LOCAL, DEMO, display

# Laboratorio 08 — Ajuste con pocos ejemplos de campo

# Parte A — Fijar el protocolo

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
OUT = CACHE/'FewShot_P1'
for carpeta in (RAIZ, CACHE, OUT):
    carpeta.mkdir(parents=True, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Dispositivo', device, '| PyTorch',torch.__version__, '| torchvision',torchvision.__version__)
import copy
SEMILLA = 42
EPOCAS, LOTE, LR = 5, 16, 0.001
torch.manual_seed(SEMILLA)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# A.2 Verificar los archivos

nombres = {'datos':'preparacion_P1.zip','ResNet18':'ResNet18_B_resultados.zip'}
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

with zipfile.ZipFile(archivos['ResNet18']) as z:
    exp = json.loads(z.read('experimento.json'))
    estado = torch.load(io.BytesIO(z.read('resnet18_mejor.pt')),map_location='cpu',weights_only=True)
assert exp['zip_sha256']==firmas['datos'] and exp['clases']==clases
assert exp['mejor_epoca']>=1 and not exp['rapido']
with zipfile.ZipFile(archivos['datos']) as z:
    reserva = pd.read_csv(z.open('reserva_plantdoc.csv'),keep_default_na=False)
print('Modelo B · época',exp['mejor_epoca'],'| clases',C)

# A.3 Construir muestras anidadas

reserva = reserva.sort_values(['id','orden']).reset_index(drop=True)
test = df.query("dominio=='PD' and split=='test'").reset_index(drop=True)
assert len(test)==(24 if DEMO else 99) and len(reserva)==240 and reserva.grupo.is_unique
assert reserva.ruta.str.startswith('PD/train/').all() and test.ruta.str.startswith('PD/test/').all()
assert reserva.groupby('id').orden.apply(list).tolist()==[list(range(1,21))]*C
assert df.ruta.is_unique and df.clase.map(cfg['clases']).eq(df.id).all()
campos = ['ruta','grupo','sha256','id','clase','dominio','split']
oficial = df.query("dominio=='PD' and split=='train'")
assert len(reserva.merge(oficial,on=campos,validate='one_to_one'))==240
for col in ['ruta','grupo','sha256']:
    assert set(reserva[col]).isdisjoint(test[col])
assert all('..' not in Path(r).parts for r in list(test.ruta)+list(reserva.ruta))
display(pd.DataFrame({'k=5':reserva.query('orden<=5').clase.value_counts(),
                      'k=20':reserva.clase.value_counts(),'prueba':test.clase.value_counts()}).loc[clases])

# Parte B — Preparar PlantDoc

from comun import localizar

ubicacion = localizar('PD',pd.concat([reserva,test],ignore_index=True))
assert len(ubicacion)==(264 if DEMO else 339)

# B.2 Transformaciones deterministas

transform_test = transforms.Compose([
    transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize(exp['media'],exp['desv'])
])

class HojasCampo(Dataset):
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

# Parte C — Transfer Learning

red = resnet18(weights=None,num_classes=C)
red.load_state_dict(estado,strict=True)
inicial = copy.deepcopy(red.fc)
red.fc = nn.Identity()
red.requires_grad_(False).eval().to(device)

@torch.no_grad()
def representar(tabla):
    loader = DataLoader(HojasCampo(tabla),batch_size=LOTE,shuffle=False,num_workers=0)
    xs, ys = [], []
    for x,y,_ in tqdm(loader,desc='Extracción'):
        xs.append(red(x.to(device)).cpu())
        ys.append(y)
    X,Y = torch.cat(xs),torch.cat(ys)
    assert X.shape==(len(tabla),512) and torch.isfinite(X).all()
    assert np.array_equal(Y.numpy(),tabla.id)
    return X,Y

X,Y = representar(reserva)
print('Entradas para ajuste',X.shape,'| parámetros de fc',sum(p.numel() for p in inicial.parameters()))

# C.2 Ajustar E y F de forma independiente

def ajustar(k):
    fc = copy.deepcopy(inicial)
    registros = []
    if k==0:
        return fc.eval(),registros
    idx = torch.from_numpy((reserva.orden<=k).to_numpy())
    conjunto = torch.utils.data.TensorDataset(X[idx],Y[idx])
    assert len(conjunto)==C*k
    loader = DataLoader(conjunto,batch_size=LOTE,shuffle=True,
                        generator=torch.Generator().manual_seed(SEMILLA))
    fc.train()
    optimizador = torch.optim.SGD(fc.parameters(),lr=LR,momentum=.9,weight_decay=5e-4)
    criterio = nn.CrossEntropyLoss()
    for epoca in range(1,EPOCAS+1):
        total = 0.
        for x,y in loader:
            optimizador.zero_grad(set_to_none=True)
            perdida = criterio(fc(x),y)
            assert torch.isfinite(perdida)
            perdida.backward()
            optimizador.step()
            total += perdida.item()*len(y)
        registros.append(dict(k=k,epoca=epoca,perdida=total/len(conjunto),lotes=len(loader)))
    return fc.eval(),registros

cabezas, historial = {},[]
for k in [0,5,20]:
    cabezas[k],registros = ajustar(k)
    historial.extend(registros)
    if k:
        torch.save(cabezas[k].state_dict(),OUT/f'fc_k{k}.pt')
assert all(torch.equal(v,cabezas[0].state_dict()[n]) for n,v in inicial.state_dict().items())
historial = pd.DataFrame(historial)
display(historial.pivot(index='epoca',columns='k',values='perdida'))

# Parte D — Evaluación externa

Xt,Yt = representar(test)
filas, predicciones, detalle = [],[],[]
with torch.no_grad():
    for k,fc in cabezas.items():
        logits = fc(Xt)
        confianza,p = logits.softmax(1).max(1)
        pred,real = p.numpy(),Yt.numpy()
        f1 = f1_score(real,pred,labels=range(C),average='macro',zero_division=0)
        filas.append(dict(k=k,fotos_ajuste=k*C,aciertos=int((pred==real).sum()),
                          exactitud=accuracy_score(real,pred),f1_macro=f1))
        predicciones.append(test[['ruta','id','clase']].assign(k=k,pred=pred,
            predicha=np.array(clases)[pred],confianza=confianza.numpy(),acierto=pred==real))
        prec,rec,f,n = precision_recall_fscore_support(real,pred,labels=range(C),zero_division=0)
        detalle.extend(dict(k=k,clase=c,precision=prec[i],sensibilidad=rec[i],f1=f[i],n=n[i])
                       for i,c in enumerate(clases))
tabla = pd.DataFrame(filas)
with zipfile.ZipFile(RAIZ/'Evaluacion_Dominios_resultados.zip') as z:
    control = pd.read_csv(z.open('predicciones.csv')).query("modelo=='ResNet18' and dominio=='PD'")
assert np.array_equal(control.set_index('ruta').loc[test.ruta,'pred'],predicciones[0].pred)
for met in ['exactitud','f1_macro']:
    tabla[met+'_cambio_pp'] = 100*(tabla[met]-tabla[met].iloc[0])
display(tabla.round(4))
detalle = pd.DataFrame(detalle)
display(detalle.pivot(index='clase',columns='k',values='f1').loc[clases].round(3))

# D.2 Dibujar la curva de aprendizaje

fig,ax = plt.subplots(figsize=(8,4.6))
for met,nombre,color,dy in [('exactitud','Exactitud','#15576d',10),('f1_macro','F1 macro','#bc5126',-16)]:
    ax.plot(tabla.k,tabla[met]*100,'o-',color=color,label=nombre,lw=2)
    for k,v in zip(tabla.k,tabla[met]*100):
        ax.annotate(f'{v:.2f}%',(k,v),xytext=(0,dy),textcoords='offset points',ha='center',color=color)
ax.set(xticks=[0,5,20],xlim=(-2,22),ylim=(-5,110),yticks=range(0,101,20),
       xlabel='Imágenes de PlantDoc por clase',ylabel='Porcentaje',title='ResNet-18 · Evaluación en 99 fotografías de campo')
ax.legend(loc='upper center',ncol=2,bbox_to_anchor=(.5,-.16))
ax.grid(alpha=.2)
fig.tight_layout()
fig.savefig(OUT/'curva.png',dpi=180,bbox_inches='tight')
plt.close()

# Parte E — Guardar la evidencia

tablas = {'metricas':tabla,'por_clase':detalle,'historial':historial,
          'predicciones':pd.concat(predicciones,ignore_index=True),
          'seleccion':reserva[['ruta','grupo','clase','id','orden']]}
for nombre,t in tablas.items():
    t.to_csv(OUT/(nombre+'.csv'),index=False)
config = dict(entradas=firmas,clases=clases,semilla=SEMILLA,epocas=EPOCAS,lr=LR,lote=LOTE,
              k=[0,5,20],optimizador='SGD',momentum=.9,weight_decay=.0005,ajuste='fc',torch=str(torch.__version__))
(OUT/'protocolo.json').write_text(json.dumps(config,indent=2,ensure_ascii=False))
paquete = CACHE/'FewShot_resultados.zip'
with zipfile.ZipFile(paquete,'w',zipfile.ZIP_DEFLATED) as z:
    for nombre in [n+'.csv' for n in tablas]+['curva.png','fc_k5.pt','fc_k20.pt','protocolo.json']:
        z.write(OUT/nombre,nombre)
with zipfile.ZipFile(paquete) as z:
    assert z.testzip() is None and len(z.namelist())==9
if RAIZ!=CACHE:
    shutil.copyfile(paquete,RAIZ/paquete.name)
print('Resultados',RAIZ/paquete.name)
