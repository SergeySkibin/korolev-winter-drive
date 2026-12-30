const fs=require('fs'),path=require('path'),cp=require('child_process'),crypto=require('crypto')
const dir=path.resolve('../../KorolevAI'),labels=dir+'/labels58.json',metric=dir+'/metrics58.json'
const read=f=>JSON.parse(fs.readFileSync(f)),digest=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex')
const run=(...args)=>cp.execFileSync(dir+'/.venv/Scripts/python.exe',['-B','architect58.py',...args],{cwd:dir,windowsHide:true,encoding:'utf8',timeout:600000})
function mark(id,label){
 const p=read('profiles50.json').find(v=>fs.existsSync(v.path)&&digest(v.path).slice(0,32)===id)
 if(!p)return 'Кадр изменился, открой свежий отчёт.'
 if(path.basename(p.path)==='187395743.jpg')return 'Контрольный кадр исключён из обучения.'
 const d=digest(p.path),data=fs.existsSync(labels)?read(labels):{}
 if(data[d]?.label===label)return 'Этот ответ уже записан.'
 data[d]={label,path:path.resolve(p.path),house:p.j}
 fs.writeFileSync(labels+'.tmp',JSON.stringify(data));fs.renameSync(labels+'.tmp',labels)
 return 'Разметка кадра сохранена. Проверю адаптер при следующей сборке.'
}
function infer(jobs){
 if(!jobs.length||!fs.existsSync(dir+'/active58.pt'))return {}
 try{return JSON.parse(run('--infer',...jobs.map(o=>path.resolve(o.v.path))))}catch{return {}}
}
function report(){
 const m=read(metric),score=a=>a[0]+a[1]
 return 'Qwen · выбор геометрии фасада. Обучение — '+m.train+' кадров. Контроль — '+m.holdout+'. Исходная модель — '+score(m.base)+', кандидат — '+score(m.candidate)+'. '+(m.promoted?'Адаптер подключён.':m.active?'Оставлен прежний адаптер.':'Порог не пройден, работает исходная модель.')
}
if(require.main===module&&fs.existsSync(labels)){
 const rev=digest(labels),flag=dir+'/trained58'
 if(!fs.existsSync(flag)||fs.readFileSync(flag,'utf8')!==rev){
 run('--train');fs.writeFileSync(flag,rev);fs.writeFileSync(dir+'/notify58',report())
 }
}
module.exports={infer,mark,digest,report}
