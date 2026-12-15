"""Dibuja los gráficos del informe con las mediciones archivadas."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent
datos=out.parent/'resultados'
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#84919a','axes.labelcolor':'#183647','text.color':'#152f42',
                     'xtick.color':'#334b57','ytick.color':'#334b57','pdf.fonttype':42})
azul='#075c75'
teja='#b24320'
def guardar(fig,nombre):
    fig.savefig(out/(nombre+'.pdf'),bbox_inches='tight',pad_inches=.035)
    plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(6.4,3.05))
fig.subplots_adjust(wspace=.22)
mapa=LinearSegmentedColormap.from_list('aciertos',['#f0f4f6','#81b7c0',azul])
for m,ax in zip(['CNN','ResNet18'],axes):
    mat=pd.read_csv(datos/f'04/{m}_PD_conteos.csv',index_col=0).values
    pct=mat/mat.sum(1,keepdims=True)
    ax.imshow(pct,cmap=mapa,vmin=0,vmax=.8)
    for i in range(12):
        ax.add_patch(plt.Rectangle((i-.48,i-.48),.96,.96,fill=False,color=azul,lw=.65))
        for j in range(12):
            if mat[i,j]:
                ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if pct[i,j]>.51 else '#102538',fontsize=7.4)
    ax.set_xticks(range(12),range(1,13))
    ax.set_yticks(range(12),range(1,13))
    ax.tick_params(length=0,pad=3,labelsize=7)
    ax.set_xlabel('Clase predicha')
    ax.set_title(('CNN propia' if m=='CNN' else 'ResNet-18')+f'  ·  {mat.trace()}/99',fontsize=9,weight='bold')
axes[0].set_ylabel('Clase real')
guardar(fig,'matrices')
fig,ax=plt.subplots(figsize=(5.9,1.94))
d=pd.read_csv(datos/'08/metricas.csv')
for col,color,signo,sim in [('exactitud',azul,1,'o'),('f1_macro',teja,-1,'s')]:
    y=100*d[col]
    ax.plot(d.k,y,color=color,marker=sim,lw=1.7,ms=5,label='Exactitud' if signo==1 else 'F1 macro')
    for x,h in zip(d.k,y):
        ax.annotate(f'{h:.2f}'.replace('.',','),(x,h),xytext=(0,10 if signo==1 else -11),ha='center',textcoords='offset points',color=color)
ax.set(xlim=(-1.3,21.5),ylim=(0,45),xticks=[0,5,20],yticks=[0,10,20,30,40],xlabel='Fotografías de ajuste por clase',ylabel='Prueba externa (%)')
ax.grid(axis='y',color='#dae2e6',lw=.6)
ax.set_axisbelow(True)
ax.legend(loc='upper left',frameon=False,ncol=2)
guardar(fig,'curva')
fig,axes=plt.subplots(1,4,figsize=(6.75,1.87),sharey=True)
fig.subplots_adjust(wspace=.17)
d=pd.read_csv(datos/'09/intervalos.csv')
for j,(m,dom) in enumerate([('CNN','PV'),('CNN','PD'),('ResNet18','PV'),('ResNet18','PD')]):
    ax=axes[j]
    ax.plot([0,100],[0,100],ls='--',color='#718086',lw=.8)
    for etapa,color,marca in [('original',azul,'o'),('calibrada',teja,'x')]:
        t=d[(d.modelo==m)&(d.dominio==dom)&(d.etapa==etapa)&(d.n>0)]
        ax.scatter(t.confianza*100,t.exactitud*100,s=10+22*(t.n/t.n.sum())**.5,marker=marca,
                   facecolors='none' if marca=='o' else color,color=color,lw=1,label=etapa)
    ax.set(xlim=(-5,105),ylim=(-5,105),xticks=[0,50,100],yticks=[0,50,100])
    ax.set_title(('CNN' if j<2 else 'ResNet-18')+' · '+dom,fontsize=8.5,weight='bold')
    ax.tick_params(length=2,labelsize=7)
    ax.set_aspect('equal')
axes[0].set_ylabel('Aciertos (%)')
fig.text(.53,.005,'Confianza media del intervalo (%)',ha='center')
guardar(fig,'fiabilidad')
