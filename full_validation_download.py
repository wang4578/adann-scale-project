import concurrent.futures,hashlib,json,os,threading,time
from pathlib import Path
import requests

root=Path(__file__).resolve().parent
manifest=json.loads((root/'full-validation-manifest.json').read_text(encoding='utf-8'))
cache=Path(os.environ.get('ADAPTIVE_FULL_DATA',str(root/'full-validation-data')))
cache.mkdir(exist_ok=True)

def download_shard(record,workers=12):
    dest=cache/Path(record['path']).name
    size=record['size']
    if dest.exists() and dest.stat().st_size==size:
        print('CACHED',dest.name,flush=True)
        return dest
    partial=dest.with_suffix('.partial')
    state=dest.with_suffix('.parts.json')
    block=8*1024*1024
    total=(size+block-1)//block
    done=set(json.loads(state.read_text(encoding='utf-8'))) if state.exists() and partial.exists() else set()
    if not partial.exists():
        with partial.open('wb') as f:
            f.truncate(size)
    lock=threading.Lock()
    started=time.monotonic()
    def fetch(i):
        begin=i*block
        end=min(size,begin+block)-1
        url=f'https://huggingface.co/datasets/{manifest["repository"]}/resolve/{manifest["revision"]}/{record["path"]}'
        for attempt in range(6):
            r=None
            try:
                attempt_started=time.monotonic()
                r=requests.get(url,headers={'Range':f'bytes={begin}-{end}'},timeout=(15,15),stream=True)
                if r.status_code!=206:
                    r.close()
                    raise RuntimeError(('HTTP',r.status_code))
                assert r.headers.get('Content-Range','').startswith(f'bytes {begin}-{end}/')
                chunks=[]
                for chunk_bytes in r.iter_content(256*1024):
                    chunks.append(chunk_bytes)
                    if time.monotonic()-attempt_started>40:
                        raise TimeoutError("Segment exceeded 40 seconds; retrying")
                data=b"".join(chunks)
                r.close()
                assert len(data)==end-begin+1
                with partial.open('r+b') as f:
                    f.seek(begin)
                    f.write(data)
                with lock:
                    done.add(i)
                    temp=state.with_suffix('.tmp')
                    temp.write_text(json.dumps(sorted(done)),encoding='utf-8')
                    temp.replace(state)
                    if len(done)%8==0 or len(done)==total:
                        print('DOWNLOAD',dest.name,len(done),'/',total,'elapsed',round(time.monotonic()-started,1),flush=True)
                return
            except Exception as error:
                if r is not None:
                    r.close()
                print('RETRY',dest.name,i,attempt,type(error).__name__,flush=True)
                if attempt==5:
                    raise
    pending=[i for i in range(total) if i not in done]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch,pending))
    with partial.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    assert not record.get('sha256') or digest==record['sha256'],(dest.name,digest,record.get('sha256'))
    partial.replace(dest)
    print('VERIFIED',dest.name,digest,flush=True)
    return dest

if __name__=='__main__':
    import pyarrow.parquet as pq
    first=download_shard(manifest['files'][0])
    pf=pq.ParquetFile(first)
    print('SCHEMA',pf.schema_arrow,flush=True)
    table=pf.read(columns=['label'])
    print('LABELS',table.to_pylist()[:12],flush=True)
    first_row=next(pf.iter_batches(batch_size=1)).to_pylist()[0]
    print('IMAGE_STRUCTURE',type(first_row['image']),str(first_row['image'])[:160],flush=True)
