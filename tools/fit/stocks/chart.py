"""Render linear Display P3 outputs from tools/lighting.cpp into an sRGB chart."""
from PIL import Image,ImageDraw
import sys
import numpy as np
v=np.loadtxt(sys.argv[1])[:,3:]@np.array([[1.22494,-.22494,0],[-.042057,1.042057,0],[-.01964,-.07864,1.09828]]).T
v=v.clip(0,1)
v=np.where(v<=.0031308,v*12.92,1.055*v**(1/2.4)-.055)
im=Image.new('RGB',(1080,860),'#151515')
d=ImageDraw.Draw(im)
for i in range(4):
 x=32+i%2*520;y=23+i//2*420
 d.text((x,y),['Grain 200','Tungsten 800'][i//2]+'    /    '+['D65','3200 K'][i%2],font_size=25,fill='white')
 for j in range(24):
  a=x+(j%6)*82;b=y+50+j//6*82
  d.rectangle((a,b,a+76,b+76),tuple(np.uint8(255*v[i*24+j]+.5)))
im.save(sys.argv[2])
