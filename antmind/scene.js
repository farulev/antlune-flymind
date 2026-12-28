'use strict';
const $=id=>document.getElementById(id),T=THREE;
const box=$('viewport'),scene=new T.Scene(),camera=new T.PerspectiveCamera(31,1,.005,240);
const render=new T.WebGLRenderer({antialias:true,alpha:false,powerPreference:'high-performance'});
render.setPixelRatio(Math.min(2,devicePixelRatio));
render.outputEncoding=T.sRGBEncoding;
render.toneMapping=T.ACESFilmicToneMapping;
render.toneMappingExposure=0.92;
render.shadowMap.enabled=true;
render.shadowMap.type=T.PCFSoftShadowMap;
box.append(render.domElement);

// Procedural studio macro PMREM environment for realistic chitin reflections
function buildEnvMap(){
 const pmrem=new T.PMREMGenerator(render);
 pmrem.compileEquirectangularShader();
 const envScene=new T.Scene();
 envScene.background=new T.Color(0x283238);
 const panels=[
  [0,8,4,14,8,0xfff3e2,2.1],
  [-9,4,-2,10,7,0xb8d4e8,1.1],
  [8,3,-6,10,6,0xffd7b0,0.95],
  [0,-6,0,22,22,0x6e6458,0.85]
 ];
 for(const [x,y,z,w,h,col,int] of panels){
  const m=new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({color:new T.Color(col).multiplyScalar(int),side:T.DoubleSide}));
  m.position.set(x,y,z);m.lookAt(0,0,0);envScene.add(m);
 }
 const rt=pmrem.fromScene(envScene,0.04);
 pmrem.dispose();
 return rt.texture;
}
scene.environment=buildEnvMap();
scene.background=new T.Color(0x162228);

const rig=new T.Group();scene.add(rig);

const hemiLight=new T.HemisphereLight(0xf2ebe0,0x5a5248,0.44);
scene.add(hemiLight);

const keyLight=new T.DirectionalLight(0xfff0d8,1.22);
keyLight.position.set(3.5,7.2,4.2);
keyLight.castShadow=true;
keyLight.shadow.mapSize.width=2048;
keyLight.shadow.mapSize.height=2048;
keyLight.shadow.camera.near=0.5;
keyLight.shadow.camera.far=24;
keyLight.shadow.camera.left=-3.2;
keyLight.shadow.camera.right=3.2;
keyLight.shadow.camera.top=3.2;
keyLight.shadow.camera.bottom=-3.2;
keyLight.shadow.bias=-0.0004;
keyLight.shadow.normalBias=0.015;
scene.add(keyLight);
scene.add(keyLight.target);
window.antKeyLight=keyLight;

const fillLight=new T.DirectionalLight(0xbad4ea,0.36);
fillLight.position.set(-5.2,3.2,-2.4);
scene.add(fillLight);

const rimLight=new T.DirectionalLight(0xffc494,0.38);
rimLight.position.set(1.5,2.2,-5.5);
scene.add(rimLight);

let motion=null,externalPaused=false;
window.setExternalPaused=p=>{
 externalPaused=!!p;
 if(motion&&motion.setExternalPaused)motion.setExternalPaused(externalPaused);
};

let tab='',generation=0,dirty=true,span=1,drag,outline,selection,focus,ring,exp,started=0,records;
const busy=t=>{$('info').textContent=t};
const normalTip='Потяните мышью, чтобы повернуть. Колесо меняет масштаб.';
function resize(){
 let W=box.clientWidth,H=box.clientHeight;
 if(W<2||H<2)return;
 render.setSize(W,H);camera.aspect=W/H;camera.updateProjectionMatrix();reset()
}
function reset(){
 if(motion){motion.track();return}
 rig.rotation.set(...(tab==='scan'?[.75,-.35,.04]:tab==='atlas'?[.08,-.16,0]:[0,0,0]));
 camera.position.set(0,0,span*2.08/Math.min(1,camera.aspect));dirty=true
}
new ResizeObserver(resize).observe(box);
const canvas=render.domElement;
canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)};
canvas.onpointerup=canvas.onpointercancel=()=>{drag=null};
canvas.onpointermove=e=>{if(!drag)return;
 if(motion){
  motion.ui.angle-=(e.clientX-drag[0])*.009;
  motion.ui.pitch=T.MathUtils.clamp(motion.ui.pitch+(e.clientY-drag[1])*.007,.13,1.56);
  drag=[e.clientX,e.clientY];motion.track();return
 }
 rig.rotateOnWorldAxis(new T.Vector3(0,1,0),(e.clientX-drag[0])*.009);
 rig.rotateOnWorldAxis(new T.Vector3(1,0,0),(e.clientY-drag[1])*.009);
 drag=[e.clientX,e.clientY];dirty=true};
canvas.ondblclick=e=>motion?.foodAt(e);
canvas.onwheel=e=>{e.preventDefault();if(motion){motion.ui.scale=T.MathUtils.clamp(motion.ui.scale*Math.exp(e.deltaY*.001),.35,motion.ui.full?1.38:3.0);motion.track();return}camera.position.z=T.MathUtils.clamp(camera.position.z*Math.exp(.001*e.deltaY),span*.43,span*6.5);dirty=true};
async function get(path,type='json'){const r=await fetch(path);if(!r.ok)throw Error(path);return r[type]()}
function geom(buf) {
 const [n,f]=new Uint32Array(buf,0,2);if(buf.byteLength!==8+(n+f)*12)throw Error('Размер модели');
 const g=new T.BufferGeometry();
 g.setAttribute('position',new T.BufferAttribute(new Float32Array(buf,8,n*3),3));
 g.setIndex(new T.BufferAttribute(new Uint32Array(buf,8+n*12,f*3),1));g.computeVertexNormals();return g;
}
function mesh(g,m){const obj=new T.Mesh(g,m);rig.add(obj);return obj}
function ball(x,y,r,color){
 const node=mesh(new T.SphereGeometry(r,20,12),new T.MeshStandardMaterial({color,roughness:0.35,metalness:0.05}));
 node.position.set(x,y,0);return node
}
const solid=(color,extra={})=>new T.MeshPhongMaterial({color,shininess:30,side:T.DoubleSide,...extra});
function bars(buf,material){
 const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(buf,3));
 const obj=new T.LineSegments(g,material);rig.add(obj);return obj
}
function row(k,v){return '<div class="row">'+k+'<output>'+v+'</output></div>'}
function clear(){
 motion=null;window.antWorld=null;camera.rotation.set(0,0,0);
 scene.fog=null;scene.background=new T.Color(0x162228);
 keyLight.position.set(3.5,7.2,4.2);keyLight.target.position.set(0,0,0);
 $('controls').hidden=false;$('motion').hidden=true;
 while(rig.children.length){
  const o=rig.children[0];rig.remove(o);o.traverse(child=>{child.geometry?.dispose();if(child.material)for(const m of [].concat(child.material)){if(m.map)m.map.dispose();if(m.bumpMap)m.bumpMap.dispose();if(m.roughnessMap)m.roughnessMap.dispose();m.dispose()}});
 }
 exp=null;started=0;ring=[];records=null;outline=null;selection=null;focus=null
}
function report(species,title,mode,html){
 $('species').textContent=species;$('title').textContent=title;$('mode').textContent=mode;$('panel').innerHTML=html
}
function finish(){reset();busy(normalTip);window.antReady=tab}
async function show(next){
 const seq=++generation;tab=next;clear();
 document.querySelectorAll('nav button').forEach(e=>e.classList.toggle('on',e.dataset.tab===tab));
 busy('Загрузка данных...');
 if(tab==='walk'){await buildAnt(seq);return}
 if(tab==='brain'){
  const [cr,ne]=await Promise.all([get('crantb.bin','arrayBuffer'),get('neurons.bin','arrayBuffer')]);if(seq!==generation)return;
  span=1.65;
  outline=mesh(geom(cr),solid(0x69b2bf,{transparent:true,opacity:.26,depthWrite:false}));
  const colors=[0xffae52,0x5ce8d0,0xff7459],names=['OB-705490 · обонятельная клетка','OB-705568 · клетка усиковой доли','OB-705591 · клетка усиковой доли'];
  let o=0;const list=[];
  for(let i=0;i<3;i++){
   const k=new Uint32Array(ne,o,1)[0];o+=4;const b=new Float32Array(ne,o,k*6);o+=k*24;
   list.push(bars(b,new T.LineBasicMaterial({color:colors[i]})));
  }
  report('Ooceraea biroi','Ветвления в объёме мозга','Открыты оболочка мозга и три реконструированные обонятельные клетки. Полного списка синапсов в открытом доступе нет.',
   row('Оболочка','107 936 граней')+row('Клетки','3')+row('Сегменты','1 182')+'<div id="model"></div><button id="toggle">Скрыть оболочку</button>');
  $('detail').textContent='CRANTb · BANC / Princeton FlyWire · CC BY 4.0';
  $('toggle').onclick=()=>{outline.visible=!outline.visible;$('toggle').textContent=outline.visible?'Скрыть оболочку':'Показать оболочку';dirty=true};
  list.forEach((l,i)=>{const b=document.createElement('div');b.className='row';b.innerHTML='<span>'+names[i]+'</span>';b.style.color='#'+colors[i].toString(16);$('model').append(b)});
 }else if(tab==='scan'){
  const buf=await get('specimen.bin','arrayBuffer');if(seq!==generation)return;
  span=1.55;
  const scanMat=new T.MeshPhysicalMaterial({color:0x662c14,roughness:0.44,metalness:0.04,clearcoat:0.32,clearcoatRoughness:0.35,side:T.DoubleSide});
  mesh(geom(buf),scanMat);
  report('Ooceraea biroi','Полный скан тела','Анатомический микро-КТ скан рабочего муравья с 1 653 682 треугольниками поверхности.',
   '<h2>Микротомография</h2>'+row('Образец','CASENT0741391')+row('Воксель','2,44 мкм')+row('Треугольников','1 653 682')+
   '<p>В этом режиме доступны все треугольники исходной поверхности. Тело и нервная ткань получены из разных наборов данных одного вида.</p>');
  $('detail').textContent='Antscan · KIT Light Source · Katzke et al., 2025 · CC BY 4.0 · DOI 10.35097/mqa73h36p7t704mu';
 }else if(tab==='atlas'){
  const [buf,d]=await Promise.all([get('cataglyphis.bin','arrayBuffer'),get('cataglyphis.json')]);if(seq!==generation)return;
  span=1.38;
  const g=geom(buf),mat=d.regions.map(r=>solid(r.color));
  d.regions.forEach((r,i)=>g.addGroup(r.firstFace*3,r.faceCount*3,i));mesh(g,mat);
  report(d.species,'Атлас пустынного муравья','Анатомический атлас. Нейроны и синапсы в нём не размечены.',
   row('Структур','31')+row('Компонентов',d.regions.length)+row('Треугольников','1 140 056')+'<h2>Область мозга</h2><select id="region" aria-label="Область мозга"></select><p id="desc"></p>');
  const sel=$('region');sel.add(new Option('Все области','-1'));
  d.regions.forEach((r,i)=>sel.add(new Option(r.abbreviation+' · '+r.hemisphere,i)));
  sel.onchange=()=>{
   const k=Number(sel.value);mat.forEach((m,i)=>m.visible=k<0||k===i);
   $('desc').textContent=k<0?'Выберите область, чтобы рассмотреть её отдельно.':d.regions[k].name+' · '+d.regions[k].parent;
   dirty=true
  };sel.onchange();
  $('detail').textContent='Habenstein et al. · Insect Brain Database · SIN-00018 · CC BY 4.0';
 }else if(tab==='pbt'){
  const d=await get('connections.json');if(seq!==generation)return;
  span=2.3;records=d.targets;exp=window.projection=new Projection(d);
  focus=ball(0,0,.22,0xffbf6a);
  const segs=[];
  d.targets.forEach((r,i)=>{
   const a=i/d.targets.length*Math.PI*2,rad=1.05+0.68*(i%3)/2,x=Math.cos(a)*rad,y=Math.sin(a)*rad;
   const o=ball(x,y,.055+Math.min(.09,r.weight*.007),0x486873);o.userData.index=i;ring.push(o);
   segs.push(0,0,0,x,y,0);
  });
  bars(new Float32Array(segs),new T.LineBasicMaterial({color:0x365260,transparent:true,opacity:.65}));
  report(d.species,'Проекция PBt · синапсы','Измеренные синаптические веса для одной реконструированной клетки PBt и её мишеней.',
   row('Источник',d.source)+row('Мишеней',d.targets.length)+row('Время','<span id="time">0 мс</span>')+row('Пик','<span id="peak">0.0000</span>')+
   '<canvas id="graph" width="510" height="152"></canvas>'+
   '<div class="toolbar2" style="display:flex;gap:6px;margin-top:8px"><select id="sign" style="margin:0;width:auto"><option value="1">Возбуждение (+)</option><option value="-1">Торможение (-)</option></select><button id="fire">Импульс</button><button id="inhibit">Заблокировать</button></div>');
  $('fire').onclick=stimulate;
  $('inhibit').onclick=()=>{exp.inhibited=!exp.inhibited;$('inhibit').textContent=exp.inhibited?'Разблокировать':'Заблокировать';dirty=true};
  $('detail').textContent='CRANTb · BANC / Princeton FlyWire · CC BY 4.0';
 }
 finish();
}
const ray=new T.Raycaster();
canvas.addEventListener('click',e=>{
 if(!exp)return;const rect=canvas.getBoundingClientRect();
 ray.setFromCamera(new T.Vector2((e.clientX-rect.left)*2/rect.width-1,1-(e.clientY-rect.top)*2/rect.height),camera);
 const h=ray.intersectObjects(ring)[0];if(!h)return;let r=records[h.object.userData.index];
 busy('Клетка '+r.post+' · '+(r.annotation==='Unknown'?'класс не указан':r.annotation)+' · синапсов '+r.weight)
});
function stimulate(){
 let off=exp.inhibited;exp=window.projection=new Projection(exp.data);exp.inhibited=off;
 exp.impulse(+$('sign').value);started=performance.now();dirty=true
}
function update(now){
 if(!externalPaused){
  motion?.frame(now);
  if(exp&&started){
   const ms=Math.min(260,Math.floor((now-started)*.065));
   while(exp.time<ms)exp.step();
   if(ms===260)started=0;
   focus.material.color.setHex(exp.inhibited?0x344452:0xffbf6a);
   ring.forEach((o,i)=>{const a=exp.v[i];o.material.color.setHex(0x486873).lerp(new T.Color(a>=0?0x64ffb7:0xff7957),Math.min(1,Math.abs(a)*7));o.scale.setScalar(1+Math.abs(a)*1.6)});
   const ctx=$('graph').getContext('2d');ctx.clearRect(0,0,510,152);ctx.strokeStyle='#314753';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(0,76);ctx.lineTo(510,76);ctx.stroke();
   ctx.strokeStyle='#72dfd1';ctx.lineWidth=4;ctx.beginPath();exp.history.forEach((v,i)=>ctx.lineTo(i*510/260,76-380*v));ctx.stroke();
   $('peak').textContent=exp.peak.toFixed(4);$('time').textContent=exp.time+' мс';dirty=true
  }
 }
 if(dirty){render.render(scene,camera);dirty=false}
 requestAnimationFrame(update)
}
$('reset').onclick=reset;
function load(t){show(t).catch(e=>{console.error(e);busy('Ошибка чтения данных. '+e.message)})}
document.querySelectorAll('nav button').forEach(e=>e.onclick=()=>load(e.dataset.tab));
resize();requestAnimationFrame(update);load('walk');
