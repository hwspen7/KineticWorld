const fs=require('fs'),vm=require('vm'),assert=require('assert');
const path=require('path');
const code=fs.readFileSync(path.join(__dirname,'../src/reality_view/export/local_preview.py'),'utf8').split('<script>')[1].split('</script>')[0];
const wait=ms=>new Promise(r=>setTimeout(r,ms));
async function test(mode){
 const requests=[],elems={};
 const el=id=>elems[id]??=( {value:id==='quality'?'1920':0,textContent:'',hidden:false,addEventListener(n,f){this[n]=f},setPointerCapture(){},matches(){return false}} );
 const c={URLSearchParams,location:{search:'?scene=sample&mode='+mode},document:{getElementById:el,addEventListener(){},documentElement:{requestFullscreen(){}}},performance,clearTimeout,setTimeout,console,URL:{createObjectURL:()=> 'blob:fixture',revokeObjectURL(){}},Image:class{decode(){return Promise.resolve()}},fetch:async(url,opts)=>{
  if(url.startsWith('/api/meta'))return {ok:true,json:async()=>({scene:'sample',label:'Test',times:[0,.05,.1,.15,.2,.25,.3],ticks:[0,1,2,3,4,5,6]})};
  const req=JSON.parse(opts.body);requests.push(req);await wait(12);
  return {ok:true,headers:{get:()=>JSON.stringify(req.camera||{target:[0,0,0],distance:20,yaw:0,pitch:1})},blob:async()=>({})};
 }};
 vm.createContext(c);vm.runInContext(code,c);await wait(60);
 assert(el('picture').src);
 const v=el('view');assert.equal(el('controls').hidden,mode==='atlas');
 if(mode==='replay'){el('play').onclick();await wait(100);}
 v.onpointerdown({pointerId:1,clientX:30,clientY:30,button:0,shiftKey:false});
 for(let i=0;i<10;i++){v.onpointermove({clientX:40+i*10,clientY:50+i*10});await wait(5);}
 v.onpointerup();await wait(90);
 assert(requests.some(r=>r.camera&&r.camera.yaw!==0),'drag must move native camera');
 if(mode==='replay'){assert.equal(el('play').textContent,'Ⅱ');assert(new Set(requests.map(r=>r.index)).size>1);el('play').onclick();assert.equal(el('play').textContent,'▶');}
 await wait(40);
 console.log(mode+' JS interaction PASS: requests='+requests.length);
}
(async()=>{await test('atlas');await test('replay')})().catch(e=>{console.error(e);process.exitCode=1});
