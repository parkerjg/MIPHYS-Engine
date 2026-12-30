"""Frozen spectrum generator from the v95 energy test."""
import json
import miphys_energy_efficiency_v95 as E

def model():
 m=dict(contract=E.CONTRACT,method='isolated-crystal-photon-mc-v95',geometry=dict(material='lso',crystalSizeMm=[4,4,10],reference='crystal-center-cross-section',boundary='isolated-crystal-escape-lost'),settings=dict(histories=1000,bins=64,seed=9501),coefficientId='a'*64,energies=E.ENERGIES.tolist(),cosines=E.COSINES.tolist(),azimuths=E.AZIMUTHS.tolist(),counts=[])
 for ie in range(13):
  for im in range(6):
   for iz in range(5):
    n=200+20*ie+10*im+5*iz;row=[1000-n]+[0]*64+[n];m['counts'].append(row)
 return m

def freeze(root,window=[0,650],resolution=0):
 m=model();p=root/'energy.json';p.write_text(json.dumps(m));return dict(contract=E.CONTRACT,path=str(p),sha256=E.digest(p),modelId=E.digest(p),name='Test response',geometry=m['geometry'],settings=m['settings'],energyWindowKeV=window,energyResolutionFwhmPercentAt511=resolution,units='native source scale')

