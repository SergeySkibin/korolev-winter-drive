import os,json,hashlib,sys
from pathlib import Path
os.chdir(Path(__file__).parent)
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import torch
from PIL import Image
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
torch.set_num_threads(5)
torch.manual_seed(58)
cache=Path('../work/features58');cache.mkdir(exist_ok=True)
question='Study the main building. Does it have a curved facade, rounded bays, projecting podium or prominent mirrored curtain wall that needs custom 3D geometry? Ignore ordinary balconies, perspective, cars and trees. Reply A for ordinary planar walls or B for special geometry.'
model=None
def embed(path,height=0):
 global model,proc,ids
 key=hashlib.sha256(Path(path).read_bytes()+str(height).encode()+question.encode()).hexdigest()
 f=cache/(key+'.pt')
 if f.exists():return torch.load(f,weights_only=True)
 if model is None:
  proc=AutoProcessor.from_pretrained('base',local_files_only=True)
  ids=[proc.tokenizer.encode(x,add_special_tokens=False)[0] for x in 'AB']
  model=Qwen3VLForConditionalGeneration.from_pretrained('base',local_files_only=True,dtype=torch.float32,low_cpu_mem_usage=True).eval()
 im=Image.open(path).convert('RGB')
 if height:im=im.crop((0,0,im.width,height))
 im.thumbnail((448,320))
 msg=[dict(role='user',content=[dict(type='image'),dict(type='text',text=question)])]
 inputs=proc(text=[proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)],images=[im],return_tensors='pt')
 with torch.no_grad():
  x=model.model(**inputs,use_cache=False).last_hidden_state[0,-1].clone()
  base=model.lm_head.weight[ids]@x
 torch.save((x,base),f)
 return x,base
data=[]
for i,h in enumerate([595,534,547,532,627,590,587,637,572,563,551,584],1):
 data.append((f'../work/study57/{i}.png',h,int(i not in [2,3,8]),i in [2,8,9,10,12]))
for i in [91566081,91566529,91568734,91568745,187392180,187395743]:
 data.append((f'../work/commons51/{i}.jpg',0,0,i==187395743))
for v in json.loads(Path('../outputs/Korolev/profiles50.json').read_text(encoding='utf8')):
 if v['path'].endswith(('ref40-yard12.jpg','ref40-twelveCorner.jpg','5761b173-01ef-4725-9a88-67c5c8c36669.png')):
  data.append((str((Path('../outputs/Korolev')/v['path']).resolve()),612 if v['j']==8882 else 0,0,False))
if __name__=='__main__' and '--cache' in sys.argv:
 for p,h,y,t in data:print(p,embed(p,h)[1].tolist(),flush=True)
def logits(X,L,w):
 return L+w['bias']+((X-w['mean'])/w['scale'])@w['A']@w['B']
def save(name,obj):
 f=Path(name+'.tmp')
 f.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
 f.replace(name)
def train():
 labels=Path('labels58.json')
 reviewed=json.loads(labels.read_text(encoding='utf-8-sig')) if labels.exists() else {}
 for idx,(p,h,y,t) in enumerate(data):
  correction=reviewed.get(hashlib.sha256(Path(p).read_bytes()).hexdigest(),{}).get('label')
  if not t and correction in (0,1):data[idx]=(p,h,correction,False)
 seen={hashlib.sha256(Path(p).read_bytes()).hexdigest() for p,h,y,t in data}
 for digest,r in reviewed.items():
  p=Path(r['path']).resolve()
  if digest in seen or not p.is_relative_to(Path.cwd().parent) or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:continue
  if r['label'] in [0,1]:data.append((str(p),0,r['label'],False))
 X,L=map(torch.stack,zip(*(embed(p,h) for p,h,_,_ in data)))
 Y=torch.tensor([y for _,_,y,_ in data])
 test=torch.tensor([t for *_,t in data])
 mean=X[~test].mean(0)
 scale=(X[~test]-mean).norm(dim=1).mean().clamp_min(1e-5)
 A=(torch.randn(X.shape[1],2)*.02).requires_grad_()
 B=torch.zeros(2,2,requires_grad=True)
 bias=torch.zeros(2,requires_grad=True)
 w=dict(bias=bias,mean=mean,scale=scale,A=A,B=B)
 opt=torch.optim.AdamW([A,B,bias],lr=.04,weight_decay=.1)
 for step in range(90):
  opt.zero_grad()
  loss=torch.nn.functional.cross_entropy(logits(X[~test],L[~test],w),Y[~test],label_smoothing=.05)
  loss.backward();opt.step()
 with torch.no_grad():
  def scores(z):
   return [int(((z.argmax(1)==Y)&test&(Y==i)).sum()) for i in [0,1]]
  active=Path('active58.pt')
  old=scores(logits(X,L,torch.load(active,weights_only=True))) if active.exists() else scores(L)
  now=scores(logits(X,L,w))
  passed=min(now)>=2 and sum(now)>sum(old) and sum(now)>=5
  torch.save(w,'candidate58.pt')
  if passed:Path('candidate58.pt').replace(active)
  report=dict(train=int((~test).sum()),holdout=int(test.sum()),base=scores(L),previous=old,candidate=now,promoted=passed,active=active.exists(),feedback=len(reviewed))
  save('metrics58.json',report);print(report)
if __name__=='__main__' and '--train' in sys.argv:train()


if __name__=='__main__' and '--infer' in sys.argv:
 w=torch.load('active58.pt',weights_only=True)
 out={}
 for f in sys.argv[2:]:
  x,l=embed(f)
  out[f]=float(logits(x,l,w).softmax(-1)[1])
 print(json.dumps(out))

