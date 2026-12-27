"""uv run --with colour-science --with pillow python tools/fit/stocks/lighting.py /tmp/glab2/light.csv"""
import sys
from pathlib import Path
import colour
import numpy as np
bands=np.loadtxt(Path(__file__).with_name('integration.csv'),delimiter=',')[:81]
w=bands[:,0]
shape=colour.SpectralShape(380,780,5)
d65=colour.SDS_ILLUMINANTS['D65'].copy().align(shape).values
lamp=1/(w**5*np.expm1(1.438777e7/(3200*w)))
xyz=colour.MSDS_CMFS['CIE 1931 2 Degree Standard Observer'].copy().align(shape).values
observer=xyz@colour.RGB_COLOURSPACES['ITU-R BT.2020'].matrix_XYZ_to_RGB.T
patches=np.stack([v.copy().align(shape).values for v in colour.SDS_COLOURCHECKERS['BabelColor Average'].values()])
rows=[]
for i,ref in enumerate([d65,lamp]):
    sens=bands[:,1+i*3:4+i*3]
    for j,light in enumerate([d65,lamp]):
        scaled=light*((ref@xyz)[1]/(light@xyz)[1])
        camera=(patches*scaled)@observer/(ref@observer)
        direct=(patches*scaled)@sens/(ref@sens)
        rows.extend([i,j,k,*a,*b] for k,(a,b) in enumerate(zip(camera,direct)))
np.savetxt(sys.argv[1],rows,fmt='%.9g')
