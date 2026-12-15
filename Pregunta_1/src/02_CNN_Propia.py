from comun import BASE_LOCAL, DEMO, display

# Laboratorio 02 — Una CNN propia para clasificar hojas

# Parte A — Reproducir el experimento

from pathlib import Path
import random, hashlib, json, zipfile, shutil, time, os
import numpy as np
import pandas as pd
import torch, torchvision
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageOps
from sklearn.metrics import f1_score, classification_report
import matplotlib.pyplot as plt
from tqdm import tqdm

RAPIDO = False
REANUDAR = False
LOTE, EPOCAS, LR = 16, (1 if DEMO else 20), 0.01
LOCAL = BASE_LOCAL
BASE = LOCAL

RAIZ = BASE/'Parcial_P1'
OUT = RAIZ/('CNN_ensayo' if RAPIDO else 'CNN_A')
OUT.mkdir(parents=True, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('PyTorch', torch.__version__, '| torchvision', torchvision.__version__, '|', device)
if device.type == 'cpu':
    print('Para las 20 épocas conviene activar una GPU en Entorno de ejecución.')

# A.2 Leer la preparación y verificar las particiones

archivo = next((p/'preparacion_P1.zip' for p in [RAIZ, LOCAL, LOCAL/'Parcial_P1']
                if (p/'preparacion_P1.zip').is_file()), None)
if archivo is None: raise FileNotFoundError('Ejecute la preparación')
firma = hashlib.sha256(archivo.read_bytes()).hexdigest()
with zipfile.ZipFile(archivo) as z:
    cfg = json.loads(z.read('config.json'))
    df = pd.read_csv(z.open('manifiesto.csv'), keep_default_na=False)
    resumen = pd.read_csv(z.open('resumen.csv')).set_index('clase')

clases = sorted(cfg['clases'], key=cfg['clases'].get)
C = len(clases)
assert C == 12 and cfg['resolucion'] == 224
assert [cfg['clases'][c] for c in clases] == list(range(C))
assert df.ruta.is_unique and df.clase.map(cfg['clases']).eq(df.id).all()
for campo in ['grupo','sha256']:
    assert df.groupby(campo)[['split','dominio']].nunique().max().max() == 1
hojas = df.loc[df.hoja.ne(''), ['hoja','split']].copy()
hojas['hoja'] = hojas.hoja.str.split('|', regex=False)
assert hojas.explode('hoja').groupby('hoja').split.nunique().max() == 1
pv = df.query("dominio == 'PV'")
train = pv.query("split == 'train'").reset_index(drop=True)
val = pv.query("split == 'val'").reset_index(drop=True)
for parte, filas in [('train',train), ('val',val)]:
    assert set(filas.id) == set(range(C))
    assert filas.clase.value_counts().reindex(clases).eq(resumen.loc[clases,'PV_'+parte]).all()
print('Entrenamiento', len(train), '| Validación', len(val), '| PV sin ID de hoja', pv.hoja.eq('').sum())
display(resumen.loc[clases,['PV_train','PV_val']])
resumen.loc[clases,'PV_train'].sort_values().plot.barh(color='#147d73', figsize=(8,4))
plt.xlabel('Fotos de entrenamiento')
plt.tight_layout()
plt.close()

# A.3 Recuperar las fotos para entrenar

DATOS = RAIZ/'datos'

# Parte B — De fotografías a tensores

SEMILLA = int(cfg['semilla'])
def fijar_semilla(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

fijar_semilla(SEMILLA)
media, desv = [.485,.456,.406], [.229,.224,.225]
normalizar = transforms.Normalize(media, desv)
transform_train = transforms.Compose([transforms.Resize((224,224)), transforms.RandomHorizontalFlip(),
                                      transforms.ToTensor(), normalizar])
transform_val = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), normalizar])

class Hojas(Dataset):
    def __init__(self, filas, transform):
        self.filas = filas.reset_index(drop=True)
        self.transform = transform
    def __len__(self):
        return len(self.filas)
    def __getitem__(self, i):
        fila = self.filas.iloc[i]
        with Image.open(DATOS/fila.ruta) as im:
            x = self.transform(ImageOps.exif_transpose(im).convert('RGB'))
        return x, int(fila.id)

def cargar(filas, entrenar, epoca=0):
    generador = torch.Generator().manual_seed(SEMILLA + epoca)
    if RAPIDO:
        filas = filas.sample(n=min(2*LOTE,len(filas)), random_state=SEMILLA)
    return DataLoader(Hojas(filas, transform_train if entrenar else transform_val),
                      batch_size=LOTE, shuffle=entrenar, generator=generador,
                      num_workers=0, pin_memory=device.type == 'cuda')

val_loader = cargar(val, False)
x, y = next(iter(cargar(train, True)))
assert x.shape[1:] == (3,224,224) and torch.isfinite(x).all()
print('Entrada [N, C, H, W]', x.shape, '| Etiquetas', y.shape)
fig, axes = plt.subplots(2,3, figsize=(10,6))
for i, ax in enumerate(axes.flat):
    rgb = (x[i].permute(1,2,0)*torch.tensor(desv) + torch.tensor(media)).clamp(0,1)
    ax.imshow(rgb)
    ax.set_title(clases[y[i].item()], fontsize=10)
    ax.axis('off')
plt.tight_layout()
plt.close()

# Parte C — Diseño de la CNN

from cnn_hojas import CNNHojas
codigo_modelo = Path(__file__).with_name('cnn_hojas.py').read_text()
(OUT/'cnn_hojas.py').write_text(codigo_modelo)

fijar_semilla(SEMILLA)
model = CNNHojas(C).to(device)
print(model)
print('Parámetros entrenables', sum(p.numel() for p in model.parameters() if p.requires_grad))

# C.2 Comprobar el recorrido de un lote

import copy
criterion = nn.CrossEntropyLoss()
prueba = copy.deepcopy(model).train()
logits = prueba(x.to(device))
assert logits.shape == (len(y), C)
loss = criterion(logits, y.to(device))
loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in prueba.parameters())
print('Salida', logits.shape, '| Pérdida', round(loss.item(),4), '| Uniforme', round(np.log(C),4))
del prueba, logits, loss

# Parte D — Entrenamiento y validación

def ejecutar_fase(red, loader, optimizer=None):
    entrenar = optimizer is not None
    red.train(entrenar)
    total_loss, reales, pred = 0., [], []
    with torch.set_grad_enabled(entrenar):
        for inputs, labels in tqdm(loader, desc='Entrenamiento' if entrenar else 'Validación', leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            if entrenar:
                optimizer.zero_grad(set_to_none=True)
            outputs = red(inputs)
            loss = criterion(outputs, labels)
            if not torch.isfinite(loss):
                raise ValueError('Pérdida no finita. Revise entradas y tasa de aprendizaje.')
            if entrenar:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()*labels.size(0)
            reales.extend(labels.tolist())
            pred.extend(outputs.detach().argmax(1).tolist())
    metricas = dict(loss=total_loss/len(reales), acc=float(np.mean(np.equal(reales,pred))),
                    f1=float(f1_score(reales,pred,labels=list(range(C)),average='macro',zero_division=0)))
    return metricas, reales, pred

# D.2 Seleccionar el mejor modelo

def guardar(objeto, ruta):
    temporal = ruta.with_suffix('.tmp')
    torch.save(objeto, temporal)
    os.replace(temporal, ruta)

def entrenar():
    fijar_semilla(SEMILLA)
    red = CNNHojas(C).to(device)
    optimizer = optim.SGD(red.parameters(),lr=LR,momentum=.9,weight_decay=5e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=.1)
    politica = dict(zip_sha256=firma, semilla=SEMILLA, lote=LOTE, lr=LR, rapido=RAPIDO,
                    modelo=hashlib.sha256(codigo_modelo.encode()).hexdigest(), clases=clases,
                    media=media, desv=desv, resolucion=224, momentum=.9, weight_decay=5e-4,
                    step_size=5, gamma=.1, epochs=1 if RAPIDO else EPOCAS)
    historial, mejor, pesos = [], -1., None
    ruta = OUT/'continuar.pt'
    if REANUDAR and ruta.exists():
        estado = torch.load(ruta, map_location='cpu', weights_only=True)
        assert estado['politica'] == politica, 'Configuración diferente. Use otra carpeta de salida.'
        red.load_state_dict(estado['red'])
        optimizer.load_state_dict(estado['opt'])
        scheduler.load_state_dict(estado['scheduler'])
        historial, mejor, pesos = estado['historial'], estado['mejor'], estado['pesos']
        print('Épocas ya guardadas',len(historial))
    for ep in range(len(historial)+1, politica['epochs']+1):
        fijar_semilla(SEMILLA+ep)
        inicio = time.time()
        lr = optimizer.param_groups[0]['lr']
        tr, _, _ = ejecutar_fase(red,cargar(train,True,ep),optimizer)
        va, _, _ = ejecutar_fase(red,val_loader)
        fila = dict(epoca=ep, lr=lr, segundos=round(time.time()-inicio,2))
        for nombre, valores in [('train',tr),('val',va)]:
            fila.update({nombre+'_'+k:v for k,v in valores.items()})
        historial.append(fila)
        if va['f1'] > mejor:
            mejor = va['f1']
            pesos = {k:v.detach().cpu().clone() for k,v in red.state_dict().items()}
        scheduler.step()
        guardar(dict(politica=politica, red=red.state_dict(), opt=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), historial=historial, mejor=mejor, pesos=pesos),ruta)
        print(f"Época {ep:02d} | loss {tr['loss']:.4f} | val loss {va['loss']:.4f} | "
              f"val acc {va['acc']:.2%} | val F1 {va['f1']:.4f} | mejor {mejor:.4f}")
    return pd.DataFrame(historial), pesos, politica

historia, pesos, politica = entrenar()
historia.to_csv(OUT/'historial.csv',index=False)
guardar(pesos,OUT/'cnn_mejor.pt')
ganadora = historia.loc[historia.val_f1.idxmax()]
display(ganadora.to_frame('Mejor época por F1 macro'))

# Parte E — Interpretación y exportación

fig, axes = plt.subplots(1,3,figsize=(15,4))
for ax, clave, titulo in zip(axes,['loss','acc','f1'],['Pérdida','Exactitud','F1 macro']):
    for parte, nombre, color in [('train','Entrenamiento','#186784'),('val','Validación','#c45725')]:
        ax.plot(historia.epoca,historia[parte+'_'+clave],'.-',color=color,label=nombre)
    ax.axvline(ganadora.epoca,ls='--',color='gray')
    ax.set(xlabel='Época',title=titulo)
    ax.grid(alpha=.2)
    ax.legend()
plt.tight_layout()
plt.savefig(OUT/'curvas.png',dpi=160,bbox_inches='tight')
plt.close()

# E.2 Cargar de nuevo los mejores pesos

model.load_state_dict(torch.load(OUT/'cnn_mejor.pt',map_location=device,weights_only=True))
metricas, reales, pred = ejecutar_fase(model,val_loader)
assert np.isclose(metricas['f1'],ganadora.val_f1,atol=1e-5)
reporte = pd.DataFrame(classification_report(reales,pred,labels=list(range(C)),target_names=clases,
                                            output_dict=True,zero_division=0)).T.loc[clases]
display(reporte.round(4))
reporte.to_csv(OUT/'validacion_por_clase.csv',index_label='clase')
politica.update(mejor_epoca=int(ganadora.epoca),validacion=metricas,
                pytorch=str(torch.__version__),torchvision=str(torchvision.__version__),
                n_train=len(cargar(train,True).dataset),n_val=len(val_loader.dataset))
(OUT/'experimento.json').write_text(json.dumps(politica,indent=2,ensure_ascii=False))

# E.3 Conservar los resultados

paquete = RAIZ/(OUT.name+'_resultados.zip')
with zipfile.ZipFile(paquete,'w',zipfile.ZIP_DEFLATED) as z:
    for nombre in ['cnn_hojas.py','cnn_mejor.pt','experimento.json','historial.csv',
                   'curvas.png','validacion_por_clase.csv']:
        z.write(OUT/nombre,nombre)
with zipfile.ZipFile(paquete) as z:
    assert z.testzip() is None
print('Resultados',paquete)
