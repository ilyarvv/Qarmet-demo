const path=require('node:path');
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
class N{constructor(){this.children=[];this.attrs={};this.handlers={};this.readyState=4;this.currentTime=0}setAttribute(k,v){this.attrs[k]=v}append(...v){this.children.push(...v)}replaceChildren(...v){this.children=v}addEventListener(k,v){this.handlers[k]=v}pause(){}}
function mount(ppe){
 const m={},doc={querySelector:s=>m[s]??=new N(),createElement:()=>new N(),createElementNS:()=>new N()};
 const ctx=vm.createContext({document:doc,window:{}});
 if(ppe)ctx.window.PPE=ppe;else vm.runInContext(fs.readFileSync(path.join(__dirname,'detections.js'),'utf8'),ctx);
 vm.runInContext(fs.readFileSync(path.join(__dirname,'index.html'),'utf8').split('<script>')[1].split('</script>')[0],ctx);return m;
}
let actual=mount();
const actualButton=actual['#actions'].children[0];assert.equal(actualButton.textContent,'Оба класса');actualButton.onclick();assert.equal(actual.video.currentTime,20.833);
actual.video.handlers.seeked();assert.ok(+actual['#helmet'].textContent>0);assert.ok(+actual['#bare'].textContent>0);
let m=mount({width:640,height:360,frames:[[0,[[0,20,20,40,40,.9]]],[.1,[[0,30,20,40,40,.8],[1,100,20,40,40,.7]]],[.2,[[1,105,20,40,40,.7]]],[.6,[[0,100,20,40,40,.7]]]],both:[.1]});
const b=m['#actions'].children[0];assert.equal(b.textContent,'Оба класса');b.onclick();assert.equal(m.video.currentTime,.1);
m.video.seeking=true;m.video.handlers.seeking();assert.equal(m.svg.children.length,0);assert.equal(m['#bare'].textContent,'—');
m.video.seeking=false;
const f=t=>{m.video.currentTime=t;m.video.handlers.timeupdate()};
f(.035);assert.equal(m.svg.children[0].attrs.x,23.5);
f(.17);assert.equal(+m['#helmet'].textContent,0);assert.equal(+m['#bare'].textContent,1);
f(.4);assert.equal(m['#bare'].textContent,'—');assert.equal(m.svg.children.length,0);
f(.71);assert.equal(m['#helmet'].textContent,'—');
m.video.currentTime=.6;m.video.ended=true;m.video.handlers.ended();assert.equal(m.svg.children.length,0);
console.log('PPE viewer: dual-class frame, current counts, interpolation, seek/reset, error/end and missing gap: pass.');


