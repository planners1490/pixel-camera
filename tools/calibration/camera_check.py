"""Test measured matrix decoding at the two stock white points with independent
floating-point inversion. Exposure and field shading are tested separately.
"""
from raw_capture import colour,Path,tifffile
if __name__=='__main__':
    for filename in sorted(Path('.lab/resume-inputs').glob('*.dng')):
        with tifffile.TiffFile(filename) as t:
            for tungsten in (False,True):
                wb,ccm=colour(t.pages[0].tags,tungsten)
                print(filename.name, '3200K' if tungsten else 'D65',wb.round(5), 'neutral error',abs(ccm.sum(1)-1).max())
                assert abs(ccm.sum(1)-1).max()<1e-6
