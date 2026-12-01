"""Isolated native ACVD/MeshFix worker; deliberately does not import Torch.
Run --input surface.npz --output remesh.npz or --self-test.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,trimesh
from src.preprocess.extract_patient_anchors import check_closed
from src.registration.phase2_common import surface_chamfer
def uniform_remesh(mesh):
    """ACVD area-uniform resampling + manifold repair, before topology freeze."""
    import pyvista as pv,pyacvd,pymeshfix
    poly=pv.PolyData(mesh.vertices,np.column_stack([np.full(len(mesh.faces),3),mesh.faces]).ravel())
    for count in (2500,3500,4500):
        clustering=pyacvd.Clustering(poly);clustering.subdivide(2);clustering.cluster(count)
        uniform=clustering.create_mesh();repair=pymeshfix.MeshFix(uniform,verbose=False)
        repair.repair(joincomp=False,remove_smallest_components=False)
        result=trimesh.Trimesh(np.asarray(repair.points).copy(),np.asarray(repair.faces).copy(),process=True)
        if result.volume<0:result.faces=result.faces[:,::-1]
        try:check_closed(result)
        except ValueError:continue
        ratio=abs(result.volume)/abs(mesh.volume)
        if result.euler_number!=mesh.euler_number or not .85<ratio<1.15 or len(result.faces)>10000:continue
        distance=surface_chamfer(mesh,result)
        if distance>2.:continue
        return result,{'method':'ACVD area-uniform clusters + MeshFix closed-manifold repair','clusters_requested':count,'faces':len(result.faces),'volume_ratio':ratio,'surface_chamfer_mm':distance,'euler_preserved':True}
    raise ValueError('No uniform remesh passed volume, topology and 2mm surface-distance gates')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input');p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:
        m=trimesh.creation.icosphere(subdivisions=3,radius=25);r,report=uniform_remesh(m);assert r.is_watertight;print(json.dumps(report));sys.exit(0)
    data=np.load(a.input);mesh=trimesh.Trimesh(data['vertices'],data['faces'],process=False)
    mesh,report=uniform_remesh(mesh);np.savez_compressed(a.output,vertices=mesh.vertices,faces=mesh.faces,report=json.dumps(report))
