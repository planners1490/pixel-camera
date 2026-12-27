"""D50 viewing of a transparency or a diffusely reflecting print.

Output XYZ channels are positive and unit normalized for interpolation.
Bradford adapts the perfect diffuser of the actual tabulated interval to
Display P3's D65 white, after the spectral integral.
"""
import colour
import numpy as np

def observer(shape):
    cmf=colour.MSDS_CMFS['CIE 1931 2 Degree Standard Observer'].copy().align(shape).values
    source=colour.SDS_ILLUMINANTS['D50'].copy().align(shape).values
    contribution=source[:,None]*cmf
    w=contribution.sum(0)
    w/=w[1]
    p3=colour.RGB_COLOURSPACES['Display P3']
    cat=colour.adaptation.matrix_chromatic_adaptation_VonKries(
        w,colour.xy_to_XYZ(p3.whitepoint),transform='Bradford')
    to_p3=p3.matrix_XYZ_to_RGB@cat@np.diag(w)
    assert abs(to_p3.sum(1)-1).max()<1e-6
    return contribution/contribution.sum(0),to_p3
