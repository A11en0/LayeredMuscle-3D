"""Build a real, single-reference segmentation-derived atlas before freezing topology.
PCA/UV and bone-proximity landmarks are geometric proxies, not anatomical truth.
CLI: python scripts/build_real_atlas.py [--self-test].
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,trimesh
from scipy import sparse
from scipy.sparse.linalg import spsolve
from src.preprocess.extract_patient_anchors import extract_patient_anchors,check_closed
from src.registration.phase2_common import ray_scene,query_scene,write_obj,signatures,penetration_report,surface_chamfer
from src.registration.stage2_diff_refine import local_clearance_projection
from src.preprocess.prepare_atlas import FOLDERS
ROOT=Path(__file__).resolve().parents[1]

def layer(name):return 0 if not name.startswith(('gluteus','iliopsoas')) else 3 if 'maximus'in name else 2 if 'medius'in name else 1

def names(name):
    side='左'if name.endswith('_left')else'右';en='Left'if name.endswith('_left')else'Right'
    for key,zh,label in [('gluteus_minimus','臀小肌','gluteus minimus'),('gluteus_medius','臀中肌','gluteus medius'),('gluteus_maximus','臀大肌','gluteus maximus'),('iliopsoas','髂腰肌','iliopsoas'),('hip','髋骨','hip bone'),('femur','股骨','femur')]:
        if name.startswith(key):return f'{en} {label}',side+zh
    return ('Sacrum','骶骨')if name=='sacrum'else(f'Lumbar vertebra {name[-1]}',f'第{name[-1]}腰椎')

def find_anchors(mesh,name,bones):
    side='left'if name.endswith('left')else'right'
    allowed=[n for n in bones if n in ['sacrum',f'hip_{side}',f'femur_{side}','vertebrae_L4','vertebrae_L5']]
    nearest=[];points=[]
    for n in allowed:
        q=query_scene(ray_scene(bones[n]),mesh.vertices)[0];nearest.append(np.linalg.norm(mesh.vertices-q,axis=1));points.append(q)
    distances=np.array(nearest);which=distances.argmin(0);distance=distances.min(0);eligible=np.flatnonzero(distance<3.5)
    if len(eligible)<4:raise ValueError(f'{name}: fewer than four bone-proximal candidates <3.5 mm')
    centered=mesh.vertices-mesh.vertices.mean(0);_,_,vt=np.linalg.svd(centered,full_matrices=False);axis=vt[0]
    projected=centered@axis;rank=eligible[np.argsort(projected[eligible])];count=min(8,len(rank)//2)
    origin,insertion=rank[:count],rank[-count:]
    indices=np.r_[origin,insertion]
    return {'origin_vertex_indices':origin.tolist(),'insertion_vertex_indices':insertion.tolist(),'bone_proximity_candidate_indices':eligible.tolist(),
        'anchor_bones':{str(i):allowed[which[i]]for i in indices},'atlas_bone_surface_points':{str(i):points[which[i]][i].tolist()for i in indices},'anchor_distance_mm':{str(i):float(distance[i])for i in indices},
        'anchor_status':'PCA-endpoint bone-proximity candidates, not independently annotated anatomical origin/insertion','pca_fiber_axis_ras':axis.tolist()}

def parameterize(mesh,entry):
    center=mesh.vertices.mean(0);_,_,basis=np.linalg.svd(mesh.vertices-center,full_matrices=False)
    q=(mesh.vertices-center)@basis.T
    u=(np.arctan2(q[:,2],q[:,1])+np.pi)/(2*np.pi);v=(q[:,0]-q[:,0].min())/max(np.ptp(q[:,0]),1e-8)
    if entry['layer']:
        origin=np.array(entry['origin_vertex_indices']);insertion=np.array(entry['insertion_vertex_indices']);fixed=np.r_[origin,insertion]
        edges=mesh.edges_unique;n=len(v);adj=sparse.csr_matrix((np.ones(2*len(edges)),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(n,n));lap=sparse.diags(np.asarray(adj.sum(1)).ravel())-adj
        h=(lap.T@lap+sparse.eye(n)*.03).tocsc();free=np.setdiff1d(np.arange(n),fixed);values=np.r_[np.zeros(len(origin)),np.ones(len(insertion))]
        v[fixed]=values;v[free]=spsolve(h[free][:,free],.03*v[free]-h[free][:,fixed]@values);v=np.clip(v,0,1)
    mesh.visual=trimesh.visual.texture.TextureVisuals(uv=np.column_stack([u,v]).astype(np.float32).astype(float))
    return mesh

def uniform_remesh(mesh):
    """Isolate pykdtree/ACVD OpenMP from Torch's runtime, with checked IO."""
    import subprocess,tempfile
    with tempfile.TemporaryDirectory(prefix='clinical-remesh-')as directory:
        source=Path(directory)/'source.npz';target=Path(directory)/'target.npz'
        np.savez_compressed(source,vertices=mesh.vertices,faces=mesh.faces)
        subprocess.run([sys.executable,str(ROOT/'scripts/remesh_real_surface.py'),'--input',str(source),'--output',str(target)],check=True,timeout=45)
        data=np.load(target);result=trimesh.Trimesh(data['vertices'],data['faces'],process=False)
        check_closed(result)
        return result,json.loads(str(data['report']))


def build(reference=ROOT/'data/raw_patient/s_atlas_ref',anchors=ROOT/'data/output/s_atlas_ref_anchors',output=ROOT/'data/atlas_real'):
    reference,anchors,output=map(Path,[reference,anchors,output])
    if (output/'atlas_metadata.json').exists():return output/'atlas_metadata.json'
    provenance=json.loads((reference/'sample_provenance.json').read_text())
    if provenance.get('synthetic')is not False:raise ValueError('Reference must be a provenance-verified real subject')
    if not (anchors/'anchors_report.json').exists():extract_patient_anchors(reference,anchors,target_faces=5000,smooth_iterations=0,generate_if_empty=False,clinical_repair=True)
    extraction=json.loads((anchors/'anchors_report.json').read_text());meshes={};entries=[];conditioning={}
    for name,record in extraction['structures'].items():
        mesh=trimesh.load(anchors/record['obj'],force='mesh',process=False);before=mesh.copy()
        import subprocess
        try:mesh,remeshing=uniform_remesh(mesh)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
            if layer(name)>0:raise
            remeshing={'method':'validated pre-extracted surface fallback; native uniform repair failed/timed out','reason':type(error).__name__,'faces':len(mesh.faces),'uniform_remeshing_succeeded':False}
        volume=abs(mesh.volume)
        candidate=mesh.copy();trimesh.smoothing.filter_taubin(candidate,lamb=.35,nu=.36,iterations=4)
        if candidate.volume>0:
            candidate.vertices=(candidate.vertices-candidate.center_mass)*(volume/abs(candidate.volume))**(1/3)+candidate.center_mass
            try:check_closed(candidate,name);mesh=candidate
            except ValueError:pass
        en,zh=names(name);entry={'id':name,'name_en':en,'name_zh':zh,'layer':layer(name),'mesh':f'{FOLDERS[layer(name)]}/{name}.obj','patient_mesh':None,'source_reference_mesh':str(anchors/record['obj'])}
        print(json.dumps({'stage':'uniform_remesh','structure':name,**remeshing}),flush=True)
        meshes[name]=mesh;entries.append(entry);conditioning[name]={'remeshing':remeshing,'volume_before_mm3':volume,'volume_after_taubin_mm3':abs(mesh.volume),'taubin_passes':4,'faces':len(mesh.faces),'edge_length_quantiles_mm':np.percentile(mesh.edges_unique_length,[5,50,95]).tolist()}
    bones={n:m for n,m in meshes.items()if layer(n)==0};attachments={}
    for e in entries:
        if e['layer']:
            e.update(find_anchors(meshes[e['id']],e['id'],bones));indices=e['origin_vertex_indices']+e['insertion_vertex_indices'];attachments[e['id']]={'indices':indices,'target_ras_mm':[e['atlas_bone_surface_points'][str(i)]for i in indices]}
        meshes[e['id']]=parameterize(meshes[e['id']],e)
    meta={'schema_version':1,'coordinate_system':'RAS+_mm','synthetic':False,'not_an_anatomical_atlas':False,'atlas_type':'single-real-reference segmentation-derived atlas, not sculpted Z-Anatomy','source_case_id':provenance['source_case_id'],'reference_provenance':provenance,'structures':entries,
          'uv_note':'PCA cylindrical U has a declared wrap seam; harmonic V fixes geometric proximity anchor candidates at 0 and 1. UV ends illustrate candidate attachment zones and do not establish true tendon anatomy. A closed manifold cannot have a globally continuous single cylindrical chart.',
          'conditioning':conditioning,'remeshing_note':'ACVD area-uniform resampling, MeshFix repair, Taubin volume correction; Euler/manifold/volume and surface-distance gates; performed before immutable topology is established.'}
    before=penetration_report(meshes,meta)
    cleaned,cleanup=local_clearance_projection(meshes,meta,meshes,attachments,iterations=100,margin_mm=.2)
    after=penetration_report(cleaned,meta)
    # Topology is frozen only here, after reference cleanup and UV construction.
    for e in entries:
        n=e['id'];mesh=cleaned[n];check_closed(mesh,n)
        if e['layer']:
            # Re-evaluate actual distances following the explicit cleanup.
            e.update(find_anchors(mesh,n,{k:v for k,v in cleaned.items()if layer(k)==0}));mesh=parameterize(mesh,e)
        write_obj(mesh,output/e['mesh']);e['topology']=signatures(mesh)
    meta['static_cleanup']={'method':'local signed-surface feasibility correction before topology freeze','before':before,'after':after,'details':cleanup,'zero_vertex_penetration':after['any_penetration_ratio']==0,'claim_scope':'measured vertex test, not a proof of triangle disjointness'}
    (output/'atlas_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps({'stage':'real_atlas','structures':len(entries),'initial_penetration_ratio':before['any_penetration_ratio'],'final_penetration_ratio':after['any_penetration_ratio'],'output':str(output)}),flush=True)
    return output/'atlas_metadata.json'

def self_test():
    mesh=trimesh.creation.icosphere(subdivisions=2);entry={'layer':0};parameterize(mesh,entry);assert np.all((mesh.visual.uv>=0)&(mesh.visual.uv<=1));check_closed(mesh);print(json.dumps({'uv_range':'passed','closed':'passed'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,default=ROOT/'data/raw_patient/s_atlas_ref');p.add_argument('--anchors',type=Path,default=ROOT/'data/output/s_atlas_ref_anchors');p.add_argument('--output',type=Path,default=ROOT/'data/atlas_real');p.add_argument('--self-test',action='store_true');a=p.parse_args();self_test()if a.self_test else build(a.reference,a.anchors,a.output)
