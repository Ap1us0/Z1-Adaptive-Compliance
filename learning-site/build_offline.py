"""Build the self-contained course from local files with Python 3."""
from pathlib import Path
from base64 import b64encode
import re

d=Path(__file__).resolve().parent
o=d
def read(f):return (d/f).read_text(encoding='utf-8-sig')
html=read('index.html').replace('<link rel="stylesheet" href="style.css">','<style>'+read("style.css")+'</style>')
pref='const assets={};\n'
for f in sorted(d.iterdir()):
 if f.name in ('cases.png','contact.png','demo.mp4','loop.png','training.png','z1.png','lucide-license.txt','unitree-license.txt'):
  mime={'.png':'image/png','.mp4':'video/mp4','.txt':'text/plain;charset=utf-8'}[f.suffix]
  pref+="assets['%s']=URL.createObjectURL(new Blob([Uint8Array.from(atob('%s'),c=>c.charCodeAt(0))],{type:'%s'}));\n"%(f.name,b64encode(f.read_bytes()).decode('ascii'),mime)
def inline(m):
 fn=m.group(1)
 s=read(fn)
 if fn=='app.js':
  s=s.replace('src="${src}.png"','src="${assets[src+\'.png\']}"')
  s=s.replace('src="z1.png"','src="${assets[\'z1.png\']}"')
  s=s.replace('preload="metadata" src="demo.mp4"', 'preload="metadata" src="${assets[\'demo.mp4\']}"')
  s=s.replace('src="demo.mp4"','src="\'+assets["demo.mp4"]+\'"')
  for f in ['lucide-license.txt','unitree-license.txt']:
   s=s.replace('href="'+f+'"','href="${assets[\''+f+'\']}"')
  s=pref+s
 return '<script>'+s.replace('</script','<\\/script')+'</script>'
html=re.sub(r'<script src="(.+?)"></script>',inline,html)
(o/'Z1-Lab.html').write_bytes(html.encode('utf8'))
