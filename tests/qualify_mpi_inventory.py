"""Large scanner count pass, sequentially simulating all 768 source partitions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'runtime'))
import miphys_otf_pairs as pairs

seg = dict(mode='physical-crystals',axialBlockRings=8,miniBlocksTangential=4,miniBlocksAxial=2,
           crystalsPerMiniTangential=5,crystalsPerMiniAxial=5,crystalSizeTangentialMm=3.2,
           crystalSizeAxialMm=3.2,crystalGapMm=0,miniBlockGapMm=0,axialBlockGapMm=1)
scene = dict(scanner=dict(geometry=dict(type='ring',ring=dict(blocks=38),faceToFaceCm=82,
             detectorDepthCm=2,segmentation=seg)),acquisition=dict(coincidence=dict(
             acceptance=dict(mode='pair-angle',maxAngleDeg=90))))
c = pairs.siddon.scanner(scene)
cfg = pairs._configuration(c,dict(grid=[128,128,263],fovMm=[300,300,263],detectorsPerChunk=16))
nodes = pairs.v2.endpoint_nodes(c['centers'],c['boreNormals'][c['blocks']],c['crystalSizeMm'])
chunks = []
for rank in range(768):
    start,stop = 3800*rank//768,3800*(rank+1)//768
    owned = {i//5 for i in range(start,stop)}
    generate = pairs._enumerate(c,cfg,nodes,None,1,owned=owned)
    for i in range(start,stop):
        ch,data = generate(16*i)
        assert ch['pairs']==len(data)
        chunks.append(ch)
total = sum(ch['pairs'] for ch in chunks)
assert len(nodes)==60800 and len(chunks)==3800 and total==572915200
print('PASS',len(nodes),'crystals,',len(chunks),'logical chunks,',total,'pairs')
