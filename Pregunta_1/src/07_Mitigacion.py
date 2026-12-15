from comun import BASE_LOCAL, DEMO, display

# Laboratorio 07 — ¿Mejora el rendimiento en campo al retirar el fondo?

# Parte A — Diseñar una comparación controlada

from pathlib import Path
import random, hashlib, json, zipfile, shutil, time, os
import numpy as np
import pandas as pd
# Cargamos la lógica simbólica antes de inicializar PyTorch.
import sympy
import sympy.logic.boolalg
from sympy.logic.boolalg import BooleanAtom
import torch
import torchvision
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
LOTE = 16
N_FIJA, N_AJUSTE = (1, 1) if DEMO else (2, 10)
LR_FIJA, LR_AJUSTE = 0.01, 0.001
LOCAL = BASE_LOCAL
BASE = LOCAL

RAIZ = BASE/'Parcial_P1'
OUT = RAIZ/('ResNet18_D_ensayo' if RAPIDO else 'ResNet18_D')
OUT.mkdir(parents=True, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('PyTorch', torch.__version__, '| torchvision', torchvision.__version__, '|', device)
if device.type == 'cpu':
    print('Para las 12 épocas conviene activar una GPU en Entorno de ejecución.')
CACHE = LOCAL/'Parcial_P1'
CACHE.mkdir(parents=True,exist_ok=True)
DATOS = CACHE/'datos'

# A.2 Mantener los grupos y sustituir únicamente el entrenamiento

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
assert train.segmentada.ne('').all() and train.segmentada.is_unique
assert all(Path(a).stem.lower()==Path(b).stem.lower().removesuffix('_final_masked')
           for a,b in zip(train.ruta,train.segmentada))
train['original'] = train.ruta
train['ruta'] = train.segmentada
assert train.ruta.str.startswith('PV/raw/segmented/').all()
assert val.ruta.str.startswith('PV/raw/color/').all()
print('Pares de entrenamiento',len(train),'| validación en color',len(val))

# A.3 Preparar las fotografías

from comun import localizar

def preparar_local(dom,tabla):
    assert all(r.startswith(dom+'/') and '..' not in Path(r).parts for r in tabla.ruta)
    ubicacion = localizar(dom,tabla)
    for r,src in tqdm(ubicacion.items(),desc='Caché '+dom):
        p = DATOS/r
        if src!=p:
            p.parent.mkdir(parents=True,exist_ok=True)
            temp = p.with_suffix('.part')
            shutil.copyfile(src,temp)
            temp.replace(p)
    print('Imágenes disponibles',len(ubicacion))

def seleccion(filas):
    if RAPIDO:
        return filas.sample(n=min(2*LOTE,len(filas)),random_state=42)
    return filas

preparar_local('PV',pd.concat([seleccion(train),seleccion(val)]))

# Parte B — Verificar entradas y transformaciones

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

# Parte C — Transfer Learning con ResNet-18

from resnet_hojas import crear_resnet
codigo_modelo = Path(__file__).with_name('resnet_hojas.py').read_text()
(OUT/'resnet_hojas.py').write_text(codigo_modelo)

def configurar_fase(red, fija):
    red.requires_grad_(not fija)
    red.fc.requires_grad_(True)
    red.train(not fija)
    red.fc.train()
    return sum(p.numel() for p in red.parameters() if p.requires_grad)

fijar_semilla(SEMILLA)
model = crear_resnet(C, preentrenada=True).to(device)
print('Clasificador', model.fc)
print('Parámetros en ajuste fino', configurar_fase(model, False))
print('Parámetros con extractor fijo', configurar_fase(model, True))
assert model.fc.in_features == 512 and not model.bn1.training

# C.2 ¿Qué parámetros reciben gradientes?

criterion = nn.CrossEntropyLoss()
media_antes = model.bn1.running_mean.clone()
logits = model(x.to(device))
assert logits.shape == (len(y), C)
loss = criterion(logits, y.to(device))
loss.backward()
assert {n for n,p in model.named_parameters() if p.grad is not None} == {'fc.weight','fc.bias'}
assert torch.equal(media_antes, model.bn1.running_mean)
print('Salida', logits.shape, '| Pérdida inicial', round(loss.item(),4))
model.zero_grad(set_to_none=True)
del logits, loss

# Parte D — Entrenamiento y validación

def ejecutar_fase(red, loader, optimizer=None, fija=False):
    entrenar = optimizer is not None
    red.train(entrenar and not fija)
    if entrenar and fija:
        red.fc.train()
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

# D.2 Dos fases, un único criterio de selección

def guardar(objeto, ruta):
    temporal = ruta.with_suffix('.tmp')
    torch.save(objeto, temporal)
    os.replace(temporal, ruta)

def entrenar():
    fijar_semilla(SEMILLA)
    red = crear_resnet(C, preentrenada=True).to(device)
    politica = dict(experimento="D", entrenamiento="PV segmentada", validacion_entrada="PV color", zip_sha256=firma, semilla=SEMILLA, lote=LOTE, rapido=RAPIDO,
                    modelo=hashlib.sha256(codigo_modelo.encode()).hexdigest(), clases=clases,
                    media=media, desv=desv, resolucion=224, momentum=.9, weight_decay=5e-4,
                    pesos_iniciales='ResNet18_Weights.IMAGENET1K_V1', lr_fija=LR_FIJA,
                    lr_ajuste=LR_AJUSTE, n_fija=N_FIJA, n_ajuste=N_AJUSTE)
    historial, mejor, pesos = [], -1., None
    ruta = OUT/'continuar.pt'
    estado = None
    if REANUDAR and ruta.exists():
        estado = torch.load(ruta, map_location='cpu', weights_only=True)
        assert estado['politica'] == politica, 'Configuración diferente. Cambie la carpeta de salida.'
        red.load_state_dict(estado['red'])
        historial, mejor, pesos = estado['historial'], estado['mejor'], estado['pesos']
        print('Épocas ya guardadas',len(historial))
    optimizer = None
    for ep in range(len(historial)+1, N_FIJA+N_AJUSTE+1):
        fija = ep <= N_FIJA
        fase = 'Extractor fijo' if fija else 'Ajuste fino'
        lr = LR_FIJA if fija else LR_AJUSTE
        cambio = ep == N_FIJA+1
        if cambio:
            red.load_state_dict(pesos)
        if optimizer is None or cambio:
            n = configurar_fase(red, fija)
            print(fase, '| parámetros entrenables', n)
            optimizer = optim.SGD([p for p in red.parameters() if p.requires_grad],
                                  lr=lr, momentum=.9, weight_decay=5e-4)
            if estado is not None and not cambio:
                optimizer.load_state_dict(estado['opt'])
            estado = None
        fijar_semilla(SEMILLA+ep)
        inicio = time.time()
        tr, _, _ = ejecutar_fase(red,cargar(train,True,ep),optimizer,fija)
        va, _, _ = ejecutar_fase(red,val_loader)
        fila = dict(epoca=ep, fase=fase, lr=lr, segundos=round(time.time()-inicio,2))
        for nombre, valores in [('train',tr),('val',va)]:
            fila.update({nombre+'_'+k:v for k,v in valores.items()})
        historial.append(fila)
        if va['f1'] > mejor:
            mejor = va['f1']
            pesos = {k:v.detach().cpu().clone() for k,v in red.state_dict().items()}
        guardar(dict(politica=politica, red=red.state_dict(), opt=optimizer.state_dict(),
                     historial=historial, mejor=mejor, pesos=pesos),ruta)
        print(f"Época {ep:02d} | loss {tr['loss']:.4f} | val loss {va['loss']:.4f} | "
              f"val acc {va['acc']:.2%} | val F1 {va['f1']:.4f} | mejor {mejor:.4f}")
    return pd.DataFrame(historial), pesos, politica

historia, pesos, politica = entrenar()
historia.to_csv(OUT/'historial.csv',index=False)
guardar(pesos,OUT/'resnet18_mejor.pt')
ganadora = historia.loc[historia.val_f1.idxmax()]
display(historia.loc[historia.groupby('fase',sort=False).val_f1.idxmax()])
print('Modelo elegido',ganadora.fase,'| época',ganadora.epoca)

# Parte E — Interpretación y exportación

fig, axes = plt.subplots(1,3,figsize=(15,4))
for ax, clave, titulo in zip(axes,['loss','acc','f1'],['Pérdida','Exactitud','F1 macro']):
    for parte, nombre, color in [('train','Entrenamiento','#186784'),('val','Validación','#c45725')]:
        ax.plot(historia.epoca,historia[parte+'_'+clave],'.-',color=color,label=nombre)
    ax.axvline(N_FIJA+.5,ls=":",color="black")
    ax.axvline(ganadora.epoca,ls='--',color='gray')
    ax.set(xlabel='Época',title=titulo)
    ax.grid(alpha=.2)
    ax.legend()
plt.tight_layout()
plt.savefig(OUT/'curvas.png',dpi=160,bbox_inches='tight')
plt.close()

# E.2 Cargar de nuevo los mejores pesos

model.load_state_dict(torch.load(OUT/'resnet18_mejor.pt',map_location=device,weights_only=True))
metricas, reales, pred = ejecutar_fase(model,val_loader)
assert np.isclose(metricas['f1'],ganadora.val_f1,atol=1e-5)
reporte = pd.DataFrame(classification_report(reales,pred,labels=list(range(C)),target_names=clases,
                                            output_dict=True,zero_division=0)).T.loc[clases]
display(reporte.round(4))
reporte.to_csv(OUT/'validacion_por_clase.csv',index_label='clase')
politica.update(fase=ganadora.fase,mejor_epoca=int(ganadora.epoca),validacion=metricas,
                pytorch=str(torch.__version__),torchvision=str(torchvision.__version__),
                n_train=len(cargar(train,True).dataset),n_val=len(val_loader.dataset))
(OUT/'experimento.json').write_text(json.dumps(politica,indent=2,ensure_ascii=False))

# E.3 Evaluar una vez fijados los pesos

from sklearn.metrics import accuracy_score
# Resultados de B de Evaluacion_Dominios_resultados.zip, con precisión completa.
with zipfile.ZipFile(RAIZ/'Evaluacion_Dominios_resultados.zip') as z:
    control = pd.read_csv(z.open('metricas.csv')).query("modelo=='ResNet18'")
referencia = control.set_index('dominio')[['exactitud','f1_macro']].to_dict('index')
class PruebaColor(Dataset):
    def __init__(self,tabla):
        self.tabla = tabla.reset_index(drop=True)
    def __len__(self):
        return len(self.tabla)
    def __getitem__(self,i):
        f = self.tabla.iloc[i]
        with Image.open(DATOS/f.ruta) as img:
            im = ImageOps.exif_transpose(img).convert('RGB')
        assert hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()==f.sha256, f.ruta
        return transform_val(im), int(f.id)

extras = []
if RAPIDO:
    print('Ensayo sin pruebas externas. Para el informe ejecute con RAPIDO=False.')
else:
    metricas_d, predicciones = {}, []
    for dom,total,prefijo in [('PV',2150,'PV/raw/color/'),('PD',99,'PD/test/')]:
        t = df[(df.dominio==dom)&(df.split=='test')].reset_index(drop=True)
        assert len(t)==(24 if DEMO else total) and t.ruta.str.startswith(prefijo).all()
        assert set(t.id)==set(range(C))
        preparar_local(dom,t)
        loader = DataLoader(PruebaColor(t),batch_size=LOTE,shuffle=False,num_workers=0)
        met,real,pred = ejecutar_fase(model,loader)
        assert np.array_equal(t.id,real)
        metricas_d[dom] = {'exactitud':accuracy_score(real,pred),'f1_macro':met['f1']}
        predicciones.append(t[['dominio','ruta','clase','id']].assign(pred=pred,acierto=np.equal(real,pred)))
    comparacion = []
    for clave in ['exactitud','f1_macro']:
        a,b = [100*referencia[d][clave] for d in ('PV','PD')]
        u,v = [100*metricas_d[d][clave] for d in ('PV','PD')]
        comparacion.append(dict(metrica=clave,PV_B_pct=a,PV_D_pct=u,PD_B_pct=b,PD_D_pct=v,
            efecto_PV_pp=u-a,efecto_PD_pp=v-b,brecha_B_pp=a-b,brecha_D_pp=u-v))
    tabla = pd.DataFrame(comparacion)
    display(tabla.round(2))
    tabla.to_csv(OUT/'efecto_mitigacion.csv',index=False)
    pd.concat(predicciones).to_csv(OUT/'predicciones_D.csv',index=False)
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax,f in zip(axes,comparacion):
        for i,nombre in enumerate(['B','D']):
            barras = ax.bar(np.arange(2)+.36*(i-.5),[f['PV_'+nombre+'_pct'],f['PD_'+nombre+'_pct']],
                            width=.36,label=['B · Color','D · Segmentada'][i],color=['#165975','#c55924'][i])
            ax.bar_label(barras,fmt='%.2f',padding=2)
        ax.set_xticks([0,1],['PlantVillage','PlantDoc'])
        ax.set(ylim=(0,110),title=f['metrica'],ylabel='Porcentaje')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2)
    fig.tight_layout(rect=[0,.1,1,1])
    fig.savefig(OUT/'efecto_mitigacion.png',dpi=180)
    plt.close()
    extras = ['efecto_mitigacion.csv','predicciones_D.csv','efecto_mitigacion.png']

# E.4 Guardar resultados

paquete = RAIZ/(OUT.name+'_resultados.zip')
with zipfile.ZipFile(paquete,'w',zipfile.ZIP_DEFLATED) as z:
    for nombre in ['resnet_hojas.py','resnet18_mejor.pt','experimento.json','historial.csv',
                   'curvas.png','validacion_por_clase.csv']:
        z.write(OUT/nombre,nombre)
    for nombre in extras:
        z.write(OUT/nombre,nombre)
with zipfile.ZipFile(paquete) as z:
    assert z.testzip() is None
print('Resultados',paquete)
