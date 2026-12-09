"""Download ELP through its public word-query form, without email delivery."""
from pathlib import Path
import urllib.request, urllib.parse, ssl, json, concurrent.futures, re, time
from html.parser import HTMLParser
import pandas as pd
P=Path(__file__).resolve().parent
FIELDS=['Length','Freq_HAL','SUBTLWF','SUBTLCD','Ortho_N','Phono_N','OLD','NPhon','NSyll','NMorph','POS','I_Mean_RT','I_Zscore','I_SD','Obs','I_Mean_Accuracy','Age_Of_Acquisition','Concreteness_Rating']
class Rows(HTMLParser):
    def __init__(self):super().__init__();self.rows=[];self.row=[];self.cell=None
    def handle_starttag(self,tag,attrs):
        if tag=='tr':self.row=[]
        if tag in ['td','th']:self.cell=''
    def handle_data(self,data):
        if self.cell is not None:self.cell+=data
    def handle_endtag(self,tag):
        if tag in ['td','th'] and self.cell is not None:self.row.append(self.cell.strip());self.cell=None
        if tag=='tr' and len(self.row)==len(FIELDS)+1:self.rows.append(self.row);self.row=[]
def get(job):
    length,lo,hi=job
    constraints={'minLength':str(length),'maxLength':str(length)}
    if lo is not None:constraints.update(minFreqHal=str(lo),maxFreqHal=str(hi))
    data=[('scope','RESELP'),('dist','browser'),('constraints',json.dumps(constraints))]+[('field',x) for x in FIELDS]
    key=f'{length}_{lo}_{hi}';path=P/'queries'/f'{key}.html';path.parent.mkdir(exist_ok=True)
    if path.exists():s=path.read_text()
    else:
        req=urllib.request.Request('https://elexicon.wustl.edu/query13/query13do',data=urllib.parse.urlencode(data).encode())
        with urllib.request.urlopen(req,context=ssl._create_unverified_context(),timeout=90) as r:s=r.read().decode()
        path.write_text(s)
    if 'large set of results' in s:return job,None
    parser=Rows();parser.feed(s)
    if not parser.rows and 'returned' not in s and not re.search(r'no (items|results|records)|not return|not match|zero',s,re.I):raise RuntimeError('Unexpected response '+key)
    return job,parser.rows
jobs=[(n,None,None) for n in range(1,36)];allrows=[];manifest=[];header=None
while jobs:
    nextjobs=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for job,rows in pool.map(get,jobs):
            length,lo,hi=job
            if rows is None:
                if lo is None:
                    edges=[0,100,500,2000,10000,1000000000]
                    nextjobs.extend((length,edges[i],edges[i+1]-1) for i in range(len(edges)-1))
                else:
                    if hi<=lo:raise RuntimeError('Cannot subdivide '+str(job))
                    mid=(lo+hi)//2
                    nextjobs.extend([(length,lo,mid),(length,mid+1,hi)])
            else:
                if rows and rows[0][0]=='Word':
                    if header is None:header=rows[0]
                    assert header==rows[0]
                    rows=rows[1:]
                allrows.extend(rows);manifest.append({'query':job,'rows':len(rows)})
    print('Downloaded rows',len(allrows),'remaining queries',len(nextjobs),flush=True);jobs=nextjobs
assert set(header)==set(['Word']+FIELDS)
df=pd.DataFrame(allrows,columns=header)
assert not df.Word.duplicated().any()
for col in FIELDS:
    if col!='POS':df[col]=pd.to_numeric(df[col].str.replace(',','',regex=False),errors='coerce')
df.sort_values('Word').to_csv(P/'elp_official.csv',index=False)
(P/'download_manifest.json').write_text(json.dumps(manifest,indent=2))
print('COMPLETE',df.shape,df.isna().sum().to_dict(),flush=True)
