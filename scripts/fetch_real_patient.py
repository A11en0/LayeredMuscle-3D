"""Strict HTTP-206 selective ZIP reader for the official TotalSegmentator v2 data.
Run --self-test or --reference s0614 --patient s0001. Never downloads a whole ZIP.
"""
from __future__ import annotations
import argparse, gzip, hashlib, io, json, os, time, urllib.request, urllib.error, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BONES=['sacrum','hip_left','hip_right','femur_left','femur_right','vertebrae_L4','vertebrae_L5']
MUSCLES=['gluteus_minimus_left','gluteus_minimus_right','iliopsoas_left','iliopsoas_right','gluteus_medius_left','gluteus_medius_right','gluteus_maximus_left','gluteus_maximus_right']
STRUCTURES=BONES+MUSCLES
class RangeZIP(io.RawIOBase):
    def __init__(self,url,size,cache,budget=256*1024**2):
        self.url,self.size,self.cache,self.budget=url,int(size),Path(cache),budget
        self.cache.mkdir(parents=True,exist_ok=True);self.pos=0;self.transferred=0;self.requests=[];self.windows=[]
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        value=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        if value<0:raise ValueError('Negative ZIP seek')
        self.pos=value;return value
    def read(self,n=-1):
        n=min(n if n>=0 else self.size-self.pos,self.size-self.pos)
        if n<=0:return b''
        start=self.pos;stop=start+n
        for a,data in self.windows[-8:]:
            if a<=start and stop<=a+len(data):self.pos=stop;return data[start-a:stop-a]
        end=min(self.size,max(stop,start+65536));count=end-start
        if count>100*1024**2:raise ValueError('Oversized ZIP member/range; choose a smaller case')
        key=hashlib.sha256(f'{self.url}:{self.size}:{start}:{end}'.encode()).hexdigest();path=self.cache/(key+'.bin')
        if path.exists() and path.stat().st_size==count:data=path.read_bytes()
        else:
            if self.transferred+count>self.budget:raise ValueError('Selective download budget exceeded')
            req=urllib.request.Request(self.url+('?range=' if '?' not in self.url else '&range=')+f'{start}-{end-1}',headers={'Range':f'bytes={start}-{end-1}','Accept-Encoding':'identity','User-Agent':'LayeredMuscle-3D selective research downloader'})
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req,timeout=60) as response:
                        expected=f'bytes {start}-{end-1}/{self.size}'
                        if response.status!=206 or response.headers.get('Content-Range')!=expected:raise ValueError('Server ignored/misserved Range; refusing full archive transfer')
                        data=response.read(count+1)
                        if len(data)!=count:raise ValueError('Truncated/oversized range')
                    break
                except (urllib.error.URLError,TimeoutError) as error:
                    if attempt==3:raise
                    time.sleep(min(20,2**attempt*2))
            self.transferred+=len(data);temporary=path.with_suffix('.partial');temporary.write_bytes(data);os.replace(temporary,path)
            self.requests.append({'start':start,'end_inclusive':end-1,'bytes':count,'status':206})
            print(json.dumps({'stage':'http_range','bytes':count,'network_total_mb':round(self.transferred/1024**2,3)}),flush=True)
        self.windows.append((start,data));self.windows=self.windows[-8:];self.pos=stop;return data[:n]

def validate_case(directory):
    import nibabel as nib
    import numpy as np
    ct=nib.load(directory/'ct.nii.gz');bounds=[];counts={};boundary={}
    if ct.header.get_xyzt_units()[0]!='mm':raise ValueError('Real CT must declare verified mm units')
    for name in STRUCTURES:
        image=nib.load(directory/'segmentations'/f'{name}.nii.gz');mask=np.asarray(image.dataobj)
        if image.shape!=ct.shape or not np.allclose(image.affine,ct.affine,atol=1e-6,rtol=0):raise ValueError(f'{name}: grid mismatch')
        points=np.argwhere(mask>0);counts[name]=len(points)
        if len(points)<100:raise ValueError(f'{name}: empty or insufficient pelvic field of view')
        boundary[name]=bool(np.any(points.min(0)==0)|np.any(points.max(0)==np.asarray(ct.shape)-1))
        if name in ['hip_left','hip_right','sacrum']:bounds.append(nib.affines.apply_affine(ct.affine,points))
    width=float(np.ptp(np.vstack(bounds)[:,0]))
    if not 220<=width<=340:raise ValueError(f'Pelvic RAS width {width:.2f} mm outside requested 220–340 mm QC window')
    return {'ct_shape':ct.shape,'affine_ras_mm':ct.affine.tolist(),'pelvis_width_ras_mm':width,'foreground_voxels':counts,'touches_fov':boundary}

def fetch(reference='s0614',patient='s0001',record='8367088',root=ROOT,*,cases=None,log_directory=None):
    if reference==patient:raise ValueError('Reference and target must be distinct subjects')
    root=Path(root);cache=root/'data/download_cache/totalsegmentator';cache.mkdir(parents=True,exist_ok=True)
    metadata_path=cache/f'record_{record}.json'
    if metadata_path.exists():metadata=json.loads(metadata_path.read_text())
    else:
        with urllib.request.urlopen(f'https://zenodo.org/api/records/{record}',timeout=40) as response:metadata=json.load(response)
        metadata_path.write_text(json.dumps(metadata,indent=2))
    if metadata['metadata'].get('license',{}).get('id')!='cc-by-4.0':raise ValueError('Unexpected dataset license; inspect provenance')
    archive=next(f for f in metadata['files'] if f['key'].endswith('.zip'))
    reader=RangeZIP(archive['links']['self'],archive['size'],cache/'ranges');z=zipfile.ZipFile(reader)
    rows=[]
    requested=cases if cases is not None else [(reference,'s_atlas_ref'),(patient,'real_case_01')]
    for source,alias in requested:
        if not source.startswith('s') or not source[1:].isdigit() or Path(alias).name!=alias or alias.startswith('.'):
            raise ValueError('Invalid clinical case identifier or destination alias')
        destination=root/'data/raw_patient'/alias
        if (destination/'sample_provenance.json').exists():
            prov=json.loads((destination/'sample_provenance.json').read_text())
            if prov.get('source_case_id')!=source or prov.get('synthetic') is not False:raise ValueError('Existing clinical case provenance differs')
            for asset in prov['files']:
                if hashlib.sha256((destination/asset['path']).read_bytes()).hexdigest()!=asset['sha256']:raise ValueError('Existing clinical data hash differs')
            rows.append(prov);continue
        if destination.exists():raise FileExistsError(destination)
        staging=destination.with_name('.'+alias+'.partial');staging.mkdir(parents=True,exist_ok=True);(staging/'segmentations').mkdir(exist_ok=True)
        files=[]
        for relative in [*(f'segmentations/{n}.nii.gz' for n in STRUCTURES),'ct.nii.gz']:
            member=z.getinfo(f'{source}/{relative}')
            if member.compress_size>80*1024**2 or member.file_size>100*1024**2:raise ValueError('Case member exceeds lightweight budget')
            path=staging/relative
            data=z.read(member) # zipfile verifies the selected member CRC32.
            source_hash=hashlib.sha256(data).hexdigest();raw=bytearray(gzip.decompress(data));source_units=raw[123]&7
            if source_units==0:
                # Known TotalSegmentator mm convention, checked against pelvic
                # size below. Preserve original byte stream and change ONLY the
                # NIfTI spatial-unit declaration; no affine/data resampling.
                original=cache/'original_members'/source/relative;original.parent.mkdir(parents=True,exist_ok=True);original.write_bytes(data)
                raw[123]=(raw[123]&248)|2;data=gzip.compress(bytes(raw),mtime=0)
            elif source_units!=2:raise ValueError('Unexpected source spatial units')
            path.write_bytes(data)
            files.append({'path':relative,'zip_member':member.filename,'sha256':hashlib.sha256(data).hexdigest(),'source_sha256':source_hash,'source_spatial_units_code':source_units,'normalization':'declare mm under dataset convention; original bytes retained; only header byte 123 changes' if source_units==0 else 'none','crc32':f'{member.CRC:08x}','compressed_bytes':member.compress_size,'bytes':len(data)})
            print(json.dumps({'stage':'selected_member','case':source,'member':relative,'bytes':len(data)}),flush=True)
        import nibabel as nib
        import numpy as np
        from nibabel.processing import resample_from_to
        ct=nib.load(staging/'ct.nii.gz')
        for asset in files:
            path=staging/asset['path'];image=nib.load(path)
            if asset['path']!='ct.nii.gz' and (image.shape!=ct.shape or not np.allclose(image.affine,ct.affine,atol=1e-6,rtol=0)):
                asset['native_grid_resampling']={'method':'explicit nearest-neighbor through source/CT world affines','source_shape':image.shape,'source_affine':image.affine.tolist(),'target_affine':ct.affine.tolist()}
                aligned=resample_from_to(image,(ct.shape,ct.affine),order=0)
                nib.save(aligned,path)
            asset['sha256']=hashlib.sha256(path.read_bytes()).hexdigest();asset['bytes']=path.stat().st_size
        validation=validate_case(staging)
        prov={'synthetic':False,'case_id':alias,'source_case_id':source,'record':record,'doi':metadata.get('doi'),'source_url':f'https://zenodo.org/records/{record}','archive':archive['key'],'license':'CC-BY-4.0','attribution':'Wasserthal et al., TotalSegmentator public dataset','selection':'First requested IDs, independent of registration scores; reject if required masks absent or pelvic width outside QC window','files':files,'validation':validation}
        (staging/'sample_provenance.json').write_text(json.dumps(prov,indent=2));staging.rename(destination);rows.append(prov)
    report={'record':record,'archive_size_bytes':reader.size,'cached_range_payload_bytes':sum(p.stat().st_size for p in (cache/'ranges').glob('*.bin')),'rejected_candidate_notes':[] if cases is not None else ['s0000 rejected before registration: L4 and L5 empty; selected s0614 as replacement reference'],'network_bytes_this_run':reader.transferred,'range_requests':reader.requests,'whole_archive_downloaded':False,'cases':rows}
    logs=Path(log_directory) if log_directory else root/'data/output/phase5_logs';logs.mkdir(parents=True,exist_ok=True);(logs/'download_provenance.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'stage':'clinical_download_complete','network_mb_this_run':reader.transferred/1024**2,'cases':[{k:p[k]for k in ['case_id','source_case_id','validation']}for p in rows]}),flush=True)
    return report

def self_test():
    import tempfile
    from unittest.mock import patch
    class Response:
        status=200;headers={}
        def __enter__(self):return self
        def __exit__(self,*a):pass
    with tempfile.TemporaryDirectory() as d:
        reader=RangeZIP('https://invalid.example/archive',100000,d)
        with patch('urllib.request.urlopen',return_value=Response()):
            try:reader.read(5)
            except ValueError:pass
            else:raise AssertionError('HTTP 200 full archive was not rejected')
        assert reader.transferred==0
        reader.seek(-20,2);assert reader.tell()==99980
    print(json.dumps({'range_refuses_full_download':True,'seek':'passed'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',default='s0614');p.add_argument('--patient',default='s0001');p.add_argument('--record',default='8367088');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    self_test() if a.self_test else fetch(a.reference,a.patient,a.record)
