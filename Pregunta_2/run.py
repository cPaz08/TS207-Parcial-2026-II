"""Reproduce el entrenamiento y la evaluación de la pregunta 2."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from tqdm.auto import tqdm

TAMANO = (256, 256)

class KvasirDataset(Dataset):
    def __init__(self, raiz, identificadores):
        self.raiz = raiz
        self.identificadores = identificadores

    def __len__(self):
        return len(self.identificadores)

    def __getitem__(self, indice):
        nombre = self.identificadores[indice] + '.jpg'
        with Image.open(self.raiz / 'images' / nombre) as archivo:
            imagen = archivo.convert('RGB').resize(TAMANO, Image.Resampling.BILINEAR)
        with Image.open(self.raiz / 'masks' / nombre) as archivo:
            binaria = archivo.convert('L').point(lambda valor: 255 if valor >= 128 else 0)
            mascara = binaria.resize(TAMANO, Image.Resampling.NEAREST)

        rgb = torch.from_numpy(np.array(imagen, dtype=np.float32)).permute(2, 0, 1) / 255
        objetivo = torch.from_numpy(np.array(mascara, dtype=np.float32)).unsqueeze(0) / 255
        return rgb, objetivo


from PIL import ImageDraw

class KvasirCajasDataset(Dataset):
    def __init__(self, raiz, identificadores, cajas):
        self.raiz = raiz
        self.identificadores = identificadores
        self.cajas = cajas

    def __len__(self):
        return len(self.identificadores)

    def __getitem__(self, indice):
        identificador = self.identificadores[indice]
        with Image.open(self.raiz / 'images' / (identificador + '.jpg')) as archivo:
            tamano_original = archivo.size
            imagen = archivo.convert('RGB').resize(TAMANO, Image.Resampling.BILINEAR)

        pseudo = Image.new('L', tamano_original, 0)
        dibujo = ImageDraw.Draw(pseudo)
        for caja in self.cajas[identificador]:
            x0, y0, x1, y1 = (int(caja[k]) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
            # PIL incluye el extremo final. Usamos el intervalo [mínimo, máximo).
            dibujo.rectangle((x0, y0, x1 - 1, y1 - 1), fill=255)
        pseudo = pseudo.resize(TAMANO, Image.Resampling.NEAREST)

        rgb = torch.from_numpy(np.array(imagen, dtype=np.float32)).permute(2, 0, 1) / 255
        objetivo = torch.from_numpy(np.array(pseudo, dtype=np.float32)).unsqueeze(0) / 255
        return rgb, objetivo

class ClinicDBDataset(Dataset):
    def __init__(self, imagenes, mascaras):
        self.imagenes = imagenes
        self.mascaras = mascaras
        self.identificadores = sorted(imagenes)

    def __len__(self):
        return len(self.identificadores)

    def __getitem__(self, indice):
        identificador = self.identificadores[indice]
        with Image.open(self.imagenes[identificador]) as archivo:
            tamano_original = archivo.size
            imagen = archivo.convert('RGB').resize(TAMANO, Image.Resampling.BILINEAR)
        with Image.open(self.mascaras[identificador]) as archivo:
            if archivo.size != tamano_original:
                raise ValueError(f'Dimensiones distintas en ClinicDB: {identificador}')
            arr = np.asarray(archivo.convert('L'))
            binaria = arr > 0 if arr.max() <= 1 else arr >= 128
            mascara = Image.fromarray(binaria.astype(np.uint8) * 255)
            mascara = mascara.resize(TAMANO, Image.Resampling.NEAREST)
        rgb = torch.from_numpy(np.array(imagen, dtype=np.float32)).permute(2, 0, 1) / 255
        objetivo = torch.from_numpy(np.array(mascara, dtype=np.float32)).unsqueeze(0) / 255
        return rgb, objetivo

def bloque_conv(entrada, salida):
    return nn.Sequential(
        nn.Conv2d(entrada, salida, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(salida, salida, kernel_size=3, padding=1),
        nn.ReLU(),
    )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        filtros = (32, 64, 128, 256)
        self.encoder = nn.ModuleList(
            bloque_conv(entrada, salida)
            for entrada, salida in zip((3,) + filtros, filtros)
        )
        self.reducir = nn.MaxPool2d(2)
        self.cuello = bloque_conv(256, 512)

        canales = (256, 128, 64, 32)
        self.ampliar = nn.ModuleList(
            nn.ConvTranspose2d(entrada, salida, kernel_size=2, stride=2)
            for entrada, salida in zip((512,) + canales, canales)
        )
        self.decoder = nn.ModuleList(bloque_conv(2 * c, c) for c in canales)
        self.salida = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        conexiones = []
        for bloque in self.encoder:
            x = bloque(x)
            conexiones.append(x)
            x = self.reducir(x)
        x = self.cuello(x)
        for ampliar, bloque, lateral in zip(self.ampliar, self.decoder, reversed(conexiones)):
            x = bloque(torch.cat((ampliar(x), lateral), dim=1))
        return self.salida(x)

bce = nn.BCEWithLogitsLoss()

def perdida_combinada(logits, objetivo):
    probabilidades = logits.sigmoid()
    interseccion = (probabilidades * objetivo).sum(dim=(1, 2, 3))
    suma = (probabilidades + objetivo).sum(dim=(1, 2, 3))
    dice = (2 * interseccion + 1e-6) / (suma + 1e-6)
    return 0.5 * bce(logits, objetivo) + 0.5 * (1 - dice.mean())

def indexar(carpeta):
    indice = {}
    for ruta in sorted(carpeta.iterdir()):
        if ruta.is_file() and not ruta.name.startswith('.') and ruta.suffix.lower() in {
            '.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp'
        }:
            if ruta.stem in indice:
                raise ValueError(f'Identificador duplicado: {ruta.stem}')
            indice[ruta.stem] = ruta
    return indice

def entrenar_regimen(regimen, dataset, validacion, salida, dispositivo, semilla, hash_particiones, epocas):
    LOTE = 8
    LR = 1e-3
    salidas = salida / f'regimen_{regimen}'
    salidas.mkdir(exist_ok=True)
    ultimo = salidas / 'ultimo.pt'
    mejor = salidas / 'mejor.pt'

    barajado = torch.Generator().manual_seed(semilla)
    train_loader = DataLoader(dataset,
                              batch_size=LOTE, shuffle=True, generator=barajado,
                              num_workers=2 if dispositivo.type == 'cuda' else 0,
                              pin_memory=dispositivo.type == 'cuda')
    val_loader = DataLoader(validacion,
                            batch_size=LOTE, num_workers=2 if dispositivo.type == 'cuda' else 0,
                              pin_memory=dispositivo.type == 'cuda')
    torch.manual_seed(semilla)
    modelo = UNet().to(dispositivo)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=LR)
    scaler = torch.amp.GradScaler(dispositivo.type, enabled=dispositivo.type == 'cuda')
    config = {
        'particiones_sha256': hash_particiones,
        'regimen': regimen,
        'lote': LOTE,
        'lr': LR,
    }
    historial = []
    if ultimo.exists():
        estado = torch.load(ultimo, map_location='cpu', weights_only=True)
        if estado['config'] != config:
            raise ValueError('La configuración difiere del checkpoint. Usa otra carpeta de salida.')
        modelo.load_state_dict(estado['modelo'])
        optimizador.load_state_dict(estado['optimizador'])
        scaler.load_state_dict(estado['scaler'])
        barajado.set_state(estado['barajado'])
        historial = estado['historial']

    print('Épocas guardadas', len(historial))

    def guardar_checkpoint(estado, destino):
        temporal = destino.with_suffix('.tmp')
        torch.save(estado, temporal)
        temporal.replace(destino)


    @torch.no_grad()
    def validar():
        modelo.eval()
        suma_loss = 0.0
        suma_dice = 0.0
        for imagenes, mascaras in val_loader:
            imagenes, mascaras = imagenes.to(dispositivo), mascaras.to(dispositivo)
            logits = modelo(imagenes)
            suma_loss += perdida_combinada(logits, mascaras).item() * imagenes.size(0)
            pred = logits >= 0
            real = mascaras.bool()
            inter = (pred & real).flatten(1).sum(1)
            total = pred.flatten(1).sum(1) + real.flatten(1).sum(1)
            suma_dice += ((2 * inter + 1e-6) / (total + 1e-6)).sum().item()
        n = len(val_loader.dataset)
        return suma_loss / n, suma_dice / n


    mejor_dice = max((fila['val_dice'] for fila in historial), default=-1.0)
    for epoca in range(len(historial) + 1, epocas + 1):
        modelo.train()
        suma_loss = 0.0
        for imagenes, mascaras in tqdm(train_loader, desc=f'Época {epoca}/{epocas}', leave=False):
            imagenes, mascaras = imagenes.to(dispositivo), mascaras.to(dispositivo)
            optimizador.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dispositivo.type, enabled=dispositivo.type == 'cuda'):
                logits = modelo(imagenes)
            loss = perdida_combinada(logits.float(), mascaras)
            scaler.scale(loss).backward()
            scaler.step(optimizador)
            scaler.update()
            suma_loss += loss.item() * imagenes.size(0)

        val_loss, val_dice = validar()
        fila = dict(epoca=epoca, train_loss=suma_loss / len(train_loader.dataset),
                    val_loss=val_loss, val_dice=val_dice)
        historial.append(fila)
        print(f"Época {epoca:02d} · train loss {fila['train_loss']:.4f} · "
              f"val loss {val_loss:.4f} · val Dice {val_dice:.4f}")

        estado = dict(modelo=modelo.state_dict(), optimizador=optimizador.state_dict(),
                      scaler=scaler.state_dict(), barajado=barajado.get_state(),
                      historial=historial, config=config)
        if val_dice > mejor_dice:
            guardar_checkpoint(estado, mejor)
            mejor_dice = val_dice
        guardar_checkpoint(estado, ultimo)

    with (salidas / 'historial.csv').open('w', newline='', encoding='utf-8') as archivo:
        tabla = csv.DictWriter(archivo, fieldnames=['epoca', 'train_loss', 'val_loss', 'val_dice'])
        tabla.writeheader()
        tabla.writerows(historial)

    epocas = [fila['epoca'] for fila in historial]
    fig, (ax_loss, ax_dice) = plt.subplots(1, 2, figsize=(11, 4))
    ax_loss.plot(epocas, [fila['train_loss'] for fila in historial], label='Entrenamiento')
    ax_loss.plot(epocas, [fila['val_loss'] for fila in historial], label='Validación')
    ax_loss.set(xlabel='Época', ylabel='BCE + Dice')
    ax_loss.legend()
    ax_dice.plot(epocas, [fila['val_dice'] for fila in historial], marker='o')
    ax_dice.set(xlabel='Época', ylabel='Dice de validación', ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(salidas / 'curvas.png', dpi=150)
    plt.close(fig)

    fila_mejor = max(historial, key=lambda fila: fila['val_dice'])
    print(f'Mejor Dice de validación: {fila_mejor["val_dice"]:.4f} (época {fila_mejor["epoca"]})')
    print('Archivos en', salidas)


@torch.inference_mode()
def evaluar(modelo, conjunto, dominio, regimen, device):
    loader = DataLoader(conjunto, batch_size=8, shuffle=False,
                        num_workers=2 if device.type == 'cuda' else 0,
                        pin_memory=device.type == 'cuda')
    filas = []
    posicion = 0
    for x, y in tqdm(loader, desc=f'{regimen} · {dominio}', leave=False):
        pred = (modelo(x.to(device)) >= 0).flatten(1)
        real = y.to(device).bool().flatten(1)
        tp = (pred & real).sum(1).cpu().tolist()
        fp = (pred & ~real).sum(1).cpu().tolist()
        fn = (~pred & real).sum(1).cpu().tolist()
        for t, f, n in zip(tp, fp, fn):
            union = t + f + n
            filas.append({
                'regimen': regimen, 'dominio': dominio, 'indice': posicion,
                'id_imagen': conjunto.identificadores[posicion],
                'tp': t, 'fp': f, 'fn': n,
                'dice': 2 * t / (2 * t + f + n) if union else 1.0,
                'iou': t / union if union else 1.0,
            })
            posicion += 1
    assert posicion == len(conjunto)
    return filas

def extraer_zip(ruta, destino):
    with ZipFile(ruta) as archivo:
        miembros = [p for p in archivo.namelist()
                    if all(not parte.startswith('.') and parte != '__MACOSX'
                           for parte in Path(p).parts)]
        archivo.extractall(destino, members=miembros)


def preparar_datos(args, temporal):
    kvasir = temporal / 'kvasir'
    extraer_zip(args.kvasir, kvasir)
    ruta_json, = kvasir.rglob('*bboxes.json')
    raiz = ruta_json.parent
    particiones = json.loads(args.particiones.read_text(encoding='utf-8'))
    if hashlib.sha256(ruta_json.read_bytes()).hexdigest() != particiones['sha256_anotaciones']:
        raise ValueError('El JSON del ZIP no corresponde a las particiones fijadas.')
    imagenes = indexar(raiz / 'images')
    mascaras = indexar(raiz / 'masks')
    a, v, p = (set(particiones[k]) for k in ('entrenamiento', 'validacion', 'prueba'))
    b, c = (set(particiones[k]) for k in ('mascaras_B_C', 'cajas_C'))
    if ((len(a), len(v), len(p), len(b), len(c)) != (800, 100, 100, 160, 640)
            or a & v or a & p or v & p or b & c or b | c != a
            or a | v | p != imagenes.keys() or imagenes.keys() != mascaras.keys()):
        raise ValueError('Los identificadores o los tamaños de las particiones no coinciden.')
    anotaciones = json.loads(ruta_json.read_text(encoding='utf-8'))
    cajas = {Path(k).stem: ficha['bbox'] for k, ficha in anotaciones.items()}
    return raiz, particiones, cajas


def cargar_cvc(args, temporal):
    carpeta = temporal / 'cvc'
    if args.cvc_zip:
        extraer_zip(args.cvc_zip, carpeta)
        fuente = str(args.cvc_zip)
    else:
        from huggingface_hub import snapshot_download
        carpeta = Path(snapshot_download(
            repo_id='berkaytrhn/cvc-clinicdb', repo_type='dataset',
            allow_patterns=['CVC-ClinicDB/Original/*.png', 'CVC-ClinicDB/Ground Truth/*.png'],
        )) / 'CVC-ClinicDB'
        fuente = f'berkaytrhn/cvc-clinicdb (PNG), revisión {carpeta.parent.name}'
    original, = (p for p in carpeta.rglob('*') if p.is_dir() and p.name.casefold() == 'original')
    verdad, = (p for p in original.parent.iterdir()
               if p.is_dir() and p.name.casefold().replace('_', ' ') == 'ground truth')
    imagenes, mascaras = indexar(original), indexar(verdad)
    if imagenes.keys() != mascaras.keys() or len(imagenes) != 612:
        raise ValueError('Se requieren los 612 pares de CVC-ClinicDB.')
    return ClinicDBDataset(imagenes, mascaras), fuente


def evaluar_modelos(checkpoints, conjuntos, salidas, device, config_hash, fuente_cvc):
    salidas.mkdir(parents=True, exist_ok=True)
    filas = []
    modelo = UNet().to(device).eval()
    for regimen, ruta in checkpoints.items():
        estado = torch.load(ruta, map_location='cpu', weights_only=True)
        if estado['config']['particiones_sha256'] != config_hash:
            raise ValueError(f'Las particiones de Drive no corresponden al checkpoint {regimen}.')
        modelo.load_state_dict(estado['modelo'])
        del estado
        for dominio, conjunto in conjuntos.items():
            filas.extend(evaluar(modelo, conjunto, dominio, regimen, device))

    por_imagen = pd.DataFrame(filas)
    metricas = []
    for (regimen, dominio), grupo in por_imagen.groupby(['regimen', 'dominio'], sort=False):
        tp, fp, fn = grupo[['tp', 'fp', 'fn']].sum()
        metricas.append({
            'regimen': regimen, 'dominio': dominio, 'imagenes': len(grupo),
            'dice': grupo['dice'].mean(), 'iou': grupo['iou'].mean(),
            'precision': tp / (tp + fp) if tp + fp else 0.0,
            'recall': tp / (tp + fn) if tp + fn else 0.0,
        })
    resumen = pd.DataFrame(metricas)
    por_imagen.to_csv(salidas / 'metricas_por_imagen.csv', index=False)
    resumen.to_csv(salidas / 'metricas_resumen.csv', index=False)

    columnas = ['dice', 'iou', 'precision', 'recall']
    kvasir = resumen[resumen.dominio == 'Kvasir-SEG'].set_index('regimen')[columnas]
    clinic = resumen[resumen.dominio == 'CVC-ClinicDB'].set_index('regimen')[columnas]
    brecha = ((kvasir - clinic) * 100).add_suffix('_pp')
    brecha.to_csv(salidas / 'brecha_dominios_pp.csv')
    recuperacion = []
    for dominio, grupo in resumen.groupby('dominio'):
        valores = grupo.set_index('regimen')
        for metrica in ('dice', 'iou'):
            a, b, c = (valores.loc[r, metrica] for r in ('A', 'B', 'C'))
            recuperacion.append({
                'dominio': dominio, 'metrica': metrica, 'A_menos_B_pp': 100 * (a - b),
                'C_menos_B_pp': 100 * (c - b), 'A_menos_C_pp': 100 * (a - c),
                'recuperacion_pct': 100 * (c - b) / (a - b) if a > b else None,
            })
    recuperacion = pd.DataFrame(recuperacion)
    recuperacion.to_csv(salidas / 'recuperacion_supervision.csv', index=False)
    (salidas / 'protocolo.json').write_text(json.dumps({
        'fuente_cvc': fuente_cvc, 'particiones_sha256': config_hash,
        'umbral_probabilidad': 0.5, 'tamano_evaluacion': [256, 256],
    }, indent=2), encoding='utf-8')
    print(resumen.round(4).to_string(index=False))

    for dominio, conjunto in conjuntos.items():
        orden = por_imagen[(por_imagen.dominio == dominio) & (por_imagen.regimen == 'A')]
        orden = orden.sort_values(['dice', 'id_imagen']).reset_index(drop=True)
        indices = orden.iloc[[0, 1, len(orden) // 2]]['indice'].tolist()
        fig, ejes = plt.subplots(len(indices), 5, figsize=(14, 8))
        for fila, indice in enumerate(indices):
            x, y = conjunto[indice]
            ejes[fila, 0].imshow(x.permute(1, 2, 0))
            ejes[fila, 0].set_title(conjunto.identificadores[indice], fontsize=8)
            ejes[fila, 1].imshow(y[0], cmap='gray', vmin=0, vmax=1)
            ejes[fila, 1].set_title('Máscara real')

        for columna, (regimen, ruta) in enumerate(checkpoints.items(), start=2):
            estado = torch.load(ruta, map_location='cpu', weights_only=True)
            modelo.load_state_dict(estado['modelo'])
            del estado
            lote = torch.stack([conjunto[indice][0] for indice in indices]).to(device)
            with torch.inference_mode():
                predicciones = (modelo(lote) >= 0).cpu()
            for fila, pred in enumerate(predicciones):
                ejes[fila, columna].imshow(pred[0], cmap='gray', vmin=0, vmax=1)
                ejes[fila, columna].set_title(f'Régimen {regimen}')

        for eje in ejes.flat:
            eje.axis('off')
        fig.suptitle(dominio)
        fig.tight_layout()
        fig.savefig(salidas / f'galeria_{dominio}.png', dpi=150)
        plt.close(fig)

    print('Resultados guardados en', salidas)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    directorio = Path(__file__).resolve().parent
    parser.add_argument('--kvasir', required=True, type=Path, help='ZIP original de Kvasir-SEG')
    parser.add_argument('--cvc-zip', type=Path, help='ZIP opcional con Original y Ground Truth')
    parser.add_argument('--particiones', type=Path, default=directorio / 'particiones_kvasir.json')
    parser.add_argument('--salida', type=Path, default=directorio / 'ejecucion')
    parser.add_argument('--solo-evaluar', action='store_true',
                        help='Usar los mejores checkpoints ya guardados en la carpeta de salida')
    parser.add_argument('--epocas', type=int, default=20)
    parser.add_argument('--dispositivo', choices=('cuda', 'cpu'))
    args = parser.parse_args()
    if args.epocas < 1:
        parser.error('--epocas debe ser mayor o igual a 1')
    device = torch.device(args.dispositivo or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA no está disponible en este entorno.')
    args.salida.mkdir(parents=True, exist_ok=True)
    config_hash = hashlib.sha256(args.particiones.read_bytes()).hexdigest()
    checkpoints = {r: args.salida / f'regimen_{r}' / 'mejor.pt' for r in ('A', 'B', 'C')}
    with TemporaryDirectory(prefix='ts207-p2-') as temporal:
        temporal = Path(temporal)
        raiz, p, cajas = preparar_datos(args, temporal)
        cvc, fuente = cargar_cvc(args, temporal)
        if not args.solo_evaluar:
            reales = KvasirDataset(raiz, p['mascaras_B_C'])
            debiles = KvasirCajasDataset(raiz, p['cajas_C'], cajas)
            datasets = {'A': KvasirDataset(raiz, p['entrenamiento']),
                        'B': reales, 'C': ConcatDataset([reales, debiles])}
            for regimen, dataset in datasets.items():
                entrenar_regimen(regimen, dataset, KvasirDataset(raiz, p['validacion']),
                                 args.salida, device, p['semilla'], config_hash, args.epocas)
        conjuntos = {'Kvasir-SEG': KvasirDataset(raiz, p['prueba']), 'CVC-ClinicDB': cvc}
        evaluar_modelos(checkpoints, conjuntos, args.salida / 'evaluacion_lab05',
                        device, config_hash, fuente)


if __name__ == '__main__':
    main()
