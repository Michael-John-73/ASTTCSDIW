"""Audit checksums and reproduce the statistical results in a disposable directory."""
import argparse, hashlib, json, math, os, shutil, subprocess, sys, tempfile, csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def require(ok,why):
    if not ok:raise ValueError(why)
def compare(a,b,path=''):
    if isinstance(a,dict):
        require(set(a)==set(b),path+' fields')
        return sum(compare(a[k],b[k],path+'/'+str(k)) for k in a)
    if isinstance(a,list):
        require(len(a)==len(b),path+' length')
        return sum(compare(x,y,path+'/'+str(i)) for i,(x,y) in enumerate(zip(a,b)))
    if isinstance(a,(int,float)) and not isinstance(a,bool):
        require(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-12),f'{path}: {a} differs from {b}')
        return 1
    require(a==b,path+' values')
    return 0
def checks():
    rows=(ROOT/'SHA256SUMS').read_text(encoding='utf8').splitlines()
    for l in rows:
        h,s=l.split('  ',1)
        p=(ROOT/s).resolve()
        require(ROOT in p.parents and p.is_file() and sha(p)==h,'missing or changed '+s)
    return len(rows)
def invoke(p):
    r=subprocess.run([sys.executable,'-B','-X','utf8',p.name],cwd=p.parent,
                     env={**os.environ,'MPLBACKEND':'Agg','PYTHONOPTIMIZE':'0'},capture_output=True)
    if r.returncode:
        raise RuntimeError(p.name+'\n'+r.stderr.decode('utf8','replace')[-1700:])
    return r.stdout.decode('utf8')
def main(dest=None,hashonly=False):
    require(__debug__,'Run Python with assertions enabled')
    print(f'Checksums: {checks()} files')
    if hashonly:return
    if dest is not None:
        dest=Path(dest).resolve()
        require(dest!=ROOT and not dest.exists(),'Choose a new output directory')
        dest.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix='paired_audit_')as tmp:
        temp=Path(tmp);a=temp/'analysis';s=temp/'strength'
        shutil.copytree(ROOT/'analysis',a);shutil.copytree(ROOT/'strength',s)
        n=0
        for tag in ['reproduce','paired_intervals','route_detail','engineering','sensitivity',
                    'secondary_checks','routing_audit','uniform_check','repeatability','plot_repeat','analyze']:
            folder=s if tag=='analyze' else a
            text=invoke(folder/(tag+'.py'))
            if tag=='repeatability':
                require('PASS:' in text,'Training order audit')
                print(text.strip().splitlines()[-1])
                if dest:(dest/'repeatability.txt').write_text(text,encoding='utf8')
            elif tag!='plot_repeat':
                expected={'engineering':'repeat/engineering.json','reproduce':'derived.json',
                          'analyze':'results.json'}.get(tag,tag+'.json')
                data=json.loads(text)
                count=compare(data,read(folder/expected),tag)
                print(f'{tag}: {count} numeric values')
                if dest:(dest/(tag+'.json')).write_text(text,encoding='utf8')
                n+=count
        for f in ['paired.pdf','route.pdf','repeat.pdf']:
            p=a/'figures'/f
            require(p.read_bytes().startswith(b'%PDF-') and p.stat().st_size>1000,f)
            if dest:shutil.copyfile(p,dest/f)
        with (a/'repeat/effects.csv').open(encoding='utf-8-sig')as h:
            primary={row['effect']:row for row in csv.DictReader(h) if row['s']=='0'}
        for code in 'JRVWT':
            v=primary[code]
            print(f"{code}: {float(v['estimate_pp']):+.3f} [{float(v['lower_pp']):.3f}, {float(v['upper_pp']):.3f}] pp")
        for route,v in data['routes'].items():
            print(f"{route}: {v['mean_pp']:+.3f} [{v['lower_pp']:.3f}, {v['upper_pp']:.3f}] pp")
        print('Strength decision:',data['decision'])
        print(f'PASS: {n} numeric comparisons plus the paired archive checks. Figures 2 to 4 rebuilt.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,help='Save regenerated tables and figures in a new folder')
    p.add_argument('--checksums-only',action='store_true')
    args=p.parse_args()
    main(args.output,args.checksums_only)
