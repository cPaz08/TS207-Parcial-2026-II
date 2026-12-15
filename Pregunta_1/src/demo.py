"""Produce dos ZIP mínimos con etiquetas reales e imágenes aleatorias. Sin valor experimental."""
import ast
import io
import json
import zipfile
import numpy as np
from PIL import Image

def crear(work, script):
    tree = ast.parse(script.read_text())
    pares = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                 and getattr(node.targets[0],'id',None)=='pares')
    rng = np.random.default_rng(42)
    mapa = {}
    def foto(z,nombre,a):
        f = io.BytesIO()
        Image.fromarray(a).save(f,'PNG')
        z.writestr('demo/'+nombre,f.getvalue())
    with zipfile.ZipFile(work/'PV.zip','w') as pv, zipfile.ZipFile(work/'PD.zip','w') as pd:
        for a,b,c in pares:
            for i in range(13):
                img = rng.integers(0,256,(64,64,3),dtype=np.uint8)
                clave = c+str(i)
                mapa[clave]=[a+':::'+str(i)]
                foto(pv,f'raw/color/{a}/demo___{clave}.png',img)
                img[:10]=img[-10:]=img[:,:10]=img[:,-10:]=0
                foto(pv,f'raw/segmented/{a}/demo___{clave}_final_masked.png',img)
            for i in range(23):
                split = 'train' if i<21 else 'test'
                foto(pd,f'{split}/{b}/{i}.png',rng.integers(0,256,(64,64,3),dtype=np.uint8))
        pv.writestr('demo/leaf-map.json',json.dumps(mapa))
