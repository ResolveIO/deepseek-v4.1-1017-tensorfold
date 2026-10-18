import urllib.request,json,time,hashlib,sys,concurrent.futures
from pathlib import Path
base,model,label=sys.argv[1:4]
assert label and all(c.isalnum() or c in '-_' for c in label), 'Use a simple result label'
prompts={'prose':'Write a clear, original 350-word essay explaining how a small construction company can use daily equipment inspections to reduce downtime. Use continuous natural prose, not lists or code.','code':'Write a TypeScript function that takes dated maintenance records with string equipment IDs and returns total hours per equipment for an inclusive date range. Include strict input validation, correct date comparisons and a short usage example.'}
def run(kind,n=400):
 b={'model':model,'messages':[{'role':'user','content':prompts[kind]}],'temperature':0,'max_tokens':n,'stream':True,'stream_options':{'include_usage':True},'chat_template_kwargs':{'enable_thinking':False,'thinking':False},'reasoning_effort':'none'}
 t=time.monotonic();first=last=None;usage=None;done=False;text='';err=None
 with urllib.request.urlopen(urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'}),timeout=240) as f:
  for raw in f:
   if not raw.startswith(b'data: '):continue
   payload=raw[6:].strip()
   if payload==b'[DONE]':done=True;break
   d=json.loads(payload)
   if d.get('error'):raise RuntimeError(str(d['error'])[:300])
   if d.get('usage'):usage=d['usage']
   for c in d.get('choices',[]):
    s=c.get('delta',{}).get('content') or ''
    if s:first=first or time.monotonic();last=time.monotonic();text+=s
 assert done and first and last and usage,'incomplete streaming/usage proof'
 tok=usage['completion_tokens'];return {'kind':kind,'tokens':tok,'ttft_s':round(first-t,3),'decode_tok_s':round((tok-1)/(last-first),2),'elapsed_s':round(time.monotonic()-t,3),'output_sha256':hashlib.sha256(text.encode()).hexdigest(),'complete':done}
r={'label':label,'endpoint':base,'model':model,'solo':[run('prose'),run('code')]}
t=time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as p:r['concurrent']=[f.result() for f in [p.submit(run,k,256) for k in ['prose','code','prose','code']]]
r['concurrent_wall_s']=round(time.monotonic()-t,3);r['concurrent_end_to_end_aggregate_tok_s']=round(sum(x['tokens'] for x in r['concurrent'])/r['concurrent_wall_s'],2);(Path(__file__).resolve().parents[1]/'results').mkdir(exist_ok=True);(Path(__file__).resolve().parents[1]/'results'/('benchmark-'+label+'.json')).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
