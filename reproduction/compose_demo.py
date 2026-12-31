"""Compose the two saved V4 runs into a silent H.264 presentation."""
from pathlib import Path
from functools import lru_cache
import subprocess
import sys
import json
import csv

from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'scratch/movie'
BG='#f4f7f9'
INK='#102b41'
SUB='#466076'
C=['#ae5721','#006e7a']
MINT='#6ae1d1'
FONT=Path('C:/Windows/Fonts')
@lru_cache(None)
def font(n,bold):
    path=FONT/('arialbd.ttf' if bold else 'arial.ttf')
    if not path.exists():
        from matplotlib.font_manager import findfont,FontProperties
        path=findfont(FontProperties(family='DejaVu Sans',weight='bold' if bold else 'normal'))
    return ImageFont.truetype(str(path),n)

def text(d,x,y,s,n=28,c=INK,b=False,a='lm'):
    d.text((x,y),s,fill=c,font=font(n,b),anchor=a)

def hero(k):
    im=Image.new('RGB',(1920,1080),INK)
    im.paste(Image.open(D/f'hero{k:03}.jpg').resize((1176,1080),Image.Resampling.LANCZOS),(870,0))
    d=ImageDraw.Draw(im)
    text(d,70,102,'UNITREE Z1    /    MUJOCO',29,MINT,True)
    for j,v in enumerate(['Adaptive','admittance','control']):
        text(d,65,328+108*j,v,94,'white',True)
    d.line((72,652,207,652),MINT,7)
    text(d,69,740,'Fixed gains vs. asymmetric SAC',40,'white')
    text(d,69,812,'Planar pushing under two loads',33,'#bcd2de')
    text(d,69,982,'Liu Feng    /    Yanshan University',28,MINT)
    return im

def panel(case):
    folders=[D/f'{case}-{key}' for key in ['fixed','sac']]
    data=[json.loads((f/'data.json').read_text()) for f in folders]
    seq=[x['frames'] for x in data]
    last=max(map(len,seq))-1
    fc=max(row[3] for s in seq for row in s)
    ftop=next(t for t in [5,10,20,30,40,60,80,100] if t>=fc)
    for i in range(last+1):
        im=Image.new('RGB',(1920,1080),BG)
        d=ImageDraw.Draw(im)
        d.rectangle((0,0,1920,107),fill=INK)
        title='Heavy load, high friction' if case else 'Light load, low friction'
        text(d,51,54,title,48,'white',True)
        text(d,948,55,('2.20 kg    /    μ = 0.78' if case else '0.30 kg    /    μ = 0.18'),34,MINT,True)
        text(d,1860,54,f'{i*.02:4.2f} s     /     0.25× replay',31,'white',False,'rm')
        for j,s in enumerate(seq):
            pos=min(i,len(s)-1)
            row=s[pos]
            left=48+j*922
            im.paste(Image.open(folders[j]/f'{pos:03}.jpg'),(left,182))
            d.line((left,181,left+901,181),C[j],6)
            text(d,left,145,['Optimized fixed gains','Asymmetric SAC + DR'][j],35,C[j],True)
            status='Complete' if i>=len(s)-1 and data[j]['success'] else row[5].capitalize()
            text(d,left+900,145,status,29,SUB,False,'rm')
            text(d,left,657,'Distance to target',26,SUB)
            text(d,left+900,657,f'{row[4]:.1f} mm',34,INK,True,'rm')
        d.line((48,693,1872,693),'#c5d2da',2)
        for k,(title,limit) in enumerate([('Stiffness (N/m)',1500),('Damping (N·s/m)',180),('Estimated force (N)',ftop)]):
            x=48+k*620
            text(d,x,735,title,29,INK,True)
            for j,s in enumerate(seq):
                val=s[min(i,len(s)-1)][k+1]
                text(d,x+481+j*97,735,f'{val:.1f}' if k>0 else f'{val:.0f}',28,C[j],True,'rm')
            l=x+68
            for tick in (0,.5,1):
                y=953-tick*164
                d.line((l,y,x+575,y),'#c6d4dc',2)
                text(d,l-11,y,f'{tick*limit:g}',21,SUB,False,'rm')
                text(d,l+507*tick,979,f'{3*tick:g} s',21,SUB,False,'mm')
            for j,s in enumerate(seq):
                pts=[(l+507*t/3,953-164*r[k+1]/limit) for r in s[:i+1] for t in [r[0]]]
                if len(pts)>1:d.line(pts,C[j],5,joint='curve')
                a,b=pts[-1]
                d.ellipse((a-6,b-6,a+6,b+6),fill=C[j])
        text(d,48,1036,f'Z1   /   Simulation    •    Test case {case:02}    •    Policy seed 42    •    50 Hz sampling',24,SUB)
        text(d,1872,1036,'Push-axis gains    /    Planar force magnitude',24,SUB,False,'rm')
        yield im

def results():
    im=Image.new('RGB',(1920,1080),INK)
    d=ImageDraw.Draw(im)
    text(d,93,95,'V4     /     48 TEST CASES     /     3 TRAINING SEEDS',28,MINT,True)
    text(d,90,211,'Smoother motion in five of six conditions',71,'white',True)
    text(d,94,317,'Reduction in end-effector jerk RMS vs. optimized fixed gains',36,'#bfd1df')
    with (ROOT/'academic/figures/smooth.csv').open(encoding='utf-8-sig') as f:
        vals={r['regime']:float(r['delta']) for r in csv.DictReader(f)}
    for i,(key,label) in enumerate([('Lateral-Disturbance','Lateral disturbance*'),('Heavy-Rough','Heavy load, high friction'),('Light-Slippery','Light load, low friction'),('Opposing-Disturbance','Opposing disturbance'),('High-Speed-Impact','High-speed impact'),('Friction-Shift','Abrupt friction change')]):
        v=vals[key];y=426+i*76
        text(d,94,y,label,32,'white')
        color=MINT if v>0 else '#ffbd86'
        d.rectangle((min(655,655+v*40),y-15,max(655,655+v*40),y+15),fill=color)
        text(d,1810,y,f'{v:+.2f}%',34,color,True,'rm')
    d.line((655,390,655,841),'#d3dfe4',2)
    text(d,93,924,'* Neither method reached the target in the lateral disturbance tests.',30,'#cdd9e2')
    text(d,93,996,'Jerk RMS fell by 2.82% across the 39 cases completed by all policies in this comparison.',33,MINT,True)
    return im

if __name__=='__main__':
    out=ROOT/'academic/videos/Z1-V4-Adaptive-Admittance.mp4'
    if '--preview' in sys.argv:
        for name,im in [('start',hero(35)),('close',results()),('motion',next(panel(8)))]:
            im.resize((960,540)).save(D/(name+'.png'))
        sys.exit()
    proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','25','-i','-','-an','-c:v','libx264','-crf','17','-threads','4','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    def emit(im,count=1):
        b=im.tobytes()
        for _ in range(count):proc.stdin.write(b)
    try:
        for i in range(80):emit(hero(i))
        for case in (0,8):
            for i,im in enumerate(panel(case)):
                emit(im,2)
                if i==55: im.resize((960,540)).save(D/f'check{case}.png')
            emit(im,28)
        emit(results(),170)
    finally:
        proc.stdin.close()
        if proc.wait():raise RuntimeError("video export failed")
    print(out, out.stat().st_size)
