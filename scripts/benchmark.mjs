import {readFileSync,writeFileSync} from 'node:fs';
import assert from 'node:assert/strict';

const rows = readFileSync('market_file.csv','utf8').trim().split(/\r?\n/).slice(1).map(line=>{
  const r = line.split(',');
  assert.equal(r.length,13);
  assert(['Снизилась','Прежний уровень'].includes(r[1]));
  const x = [12,9,7,4,10,11].map(i=>Number(r[i] || NaN));
  assert(x.every(Number.isFinite));
  return {id:r[0],x,y:Number(r[1]==='Снизилась')};
});
assert.equal(new Set(rows.map(r=>r.id)).size,1300);
assert.equal(rows.length,1300);

let seed = 42;
function shuffle(a) {
  for(let i=a.length-1;i>0;--i){
    seed=(Math.imul(1664525,seed)+1013904223)>>>0;
    const j=Math.floor(seed/2**32*(i+1));
    [a[i],a[j]]=[a[j],a[i]];
  }
  return a;
}
const folds=Array.from({length:5},()=>[]);
for(const y of [0,1]) shuffle(rows.filter(r=>r.y===y)).forEach((r,i)=>folds[i%5].push(r));

function evaluate(index) {
  const [test,validation,...rest]=folds.slice(index).concat(folds.slice(0,index));
  const train=rest.flat();
  const mean=a=>a.reduce((v,x)=>v+x,0)/a.length;
  const mu=train[0].x.map((_,j)=>mean(train.map(r=>r.x[j])));
  const sd=mu.map((m,j)=>Math.sqrt(mean(train.map(r=>(r.x[j]-m)**2))));
  const features=x=>[1,...x.map((v,j)=>(v-mu[j])/sd[j])];
  const w=Array(mu.length+1).fill(0);
  const predict=z=>1/(1+Math.exp(-z.reduce((s,x,j)=>s+x*w[j],0)));
  const samples=train.map(({x,y})=>[features(x),y]);
  for(let step=0;step<1200;step++){
    const grad=w.map((v,j)=>j?v:0);
    for(const [z,y] of samples){
      const err=predict(z)-y;
      z.forEach((v,j)=>grad[j]+=err*v);
    }
    w.forEach((v,j)=>w[j]=v-0.25*grad[j]/train.length);
  }
  function metrics(a,t){
    let tp=0,tn=0,fp=0,fn=0;
    for(const [p,y] of a) if(p>=t) y?tp++:fp++; else y?fn++:tn++;
    return {tp,tn,fp,fn,f1:2*tp/(2*tp+fp+fn),precision:tp/(tp+fp||1),recall:tp/(tp+fn)};
  }
  const scores=a=>a.map(r=>[predict(features(r.x)),r.y]);
  const val=scores(validation);
  const threshold=val.map(([p])=>p).sort((a,b)=>b-a).reduce((a,b)=>metrics(val,b).f1>metrics(val,a).f1?b:a,1);
  const pairs=scores(test);
  const pos=pairs.filter(r=>r[1]),neg=pairs.filter(r=>!r[1]);
  const auc=mean(pos.map(([p])=>mean(neg.map(([n])=>p===n?0.5:Number(p>n)))));
  const result={mu,sd,w,threshold,split:[train.length,val.length,test.length],auc,
    brier:mean(pairs.map(([p,y])=>(p-y)**2)),...metrics(pairs,threshold),
    allPositiveF1:metrics(pairs,0).f1};
  assert.equal(result.tp+result.fp+result.tn+result.fn,test.length);
  assert.deepEqual(metrics([[1,1],[0,0]],.5),{tp:1,tn:1,fp:0,fn:0,f1:1,precision:1,recall:1});
  return result;
}

const crossCheck=process.argv.includes('--cross-check');
const result=evaluate(0);
const output=JSON.stringify(result,null,2)+'\n';
if(crossCheck || process.argv.includes('--check')) {
  assert.equal(readFileSync('docs/model.json','utf8'),output);
  const html=readFileSync('docs/index.html','utf8');
  const embedded=html.match(/const model\s*=\s*(\{[\s\S]*?\})\s*;/);
  assert.ok(embedded,'Missing browser model');
  assert.deepEqual(JSON.parse(embedded[1]),result,'Browser model differs from the fitted model');
} else {
  writeFileSync('docs/model.json',output);
}

if(crossCheck) {
  // Each customer is tested once. The next fold selects the threshold.
  assert.equal(new Set(folds.flat().map(row=>row.id)).size,rows.length);
  assert.equal(folds.flat().length,rows.length);
  const runs=folds.map((_,i)=>i===0?result:evaluate(i));
  const total=key=>runs.reduce((sum,run)=>sum+run[key],0);
  const tp=total('tp'),fp=total('fp'),fn=total('fn'),tn=total('tn');
  assert.equal(tp+fp+fn+tn,rows.length);
  const summary={
    folds:runs.map(({split,threshold,f1,auc,brier,tp,fp,fn,tn})=>
      ({split,threshold,f1,auc,brier,tp,fp,fn,tn})),
    pooled:{tp,fp,fn,tn,f1:2*tp/(2*tp+fp+fn),precision:tp/(tp+fp),recall:tp/(tp+fn)}
  };
  console.log(JSON.stringify(summary,null,2));
} else {
  console.log(output);
}
