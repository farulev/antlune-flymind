'use strict';
// Realistic Ooceraea biroi worker built on the Antscan micro-CT scan (CASENT0741391, CC BY 4.0)
// with baked cavity AO, PBR chitin micro-foveolation, cuticular setae, sculpted mandibles,
// 9-segmented clubbed antennae, and organically contoured 6-leg tripod IK.

function makeChitinTextures(){
 const sz=512;
 const bCanvas=document.createElement('canvas');bCanvas.width=sz;bCanvas.height=sz;
 const bc=bCanvas.getContext('2d');
 bc.fillStyle='#888888';bc.fillRect(0,0,sz,sz);
 let s=1337;const rnd=()=>((s=(s*16807)%2147483647)/2147483647);
 // Fine micro-reticulation
 for(let i=0;i<6000;i++){
  const x=rnd()*sz,y=rnd()*sz,r=0.7+rnd()*1.6,v=118+Math.floor(rnd()*34);
  bc.fillStyle='rgb('+v+','+v+','+v+')';bc.beginPath();bc.arc(x,y,r,0,Math.PI*2);bc.fill();
 }
 // Characteristic Ooceraea biroi foveolae (shallow circular cuticular pits)
 for(let i=0;i<420;i++){
  const x=rnd()*sz,y=rnd()*sz,r=3.2+rnd()*4.2;
  const g=bc.createRadialGradient(x,y,r*0.15,x,y,r);
  g.addColorStop(0,'rgba(48,48,48,0.85)');
  g.addColorStop(0.72,'rgba(95,95,95,0.45)');
  g.addColorStop(0.92,'rgba(168,168,168,0.35)');
  g.addColorStop(1,'rgba(136,136,136,0)');
  bc.fillStyle=g;bc.beginPath();bc.arc(x,y,r,0,Math.PI*2);bc.fill();
 }
 const bump=new T.CanvasTexture(bCanvas);
 bump.wrapS=bump.wrapT=T.RepeatWrapping;bump.repeat.set(5,5);
 return {bump};
}

function makePlasterArenaTextures(){
 const sz=512;
 const dCan=document.createElement('canvas');dCan.width=sz;dCan.height=sz;
 const dc=dCan.getContext('2d');
 dc.fillStyle='#847c70';dc.fillRect(0,0,sz,sz);
 const bCan=document.createElement('canvas');bCan.width=sz;bCan.height=sz;
 const bc=bCan.getContext('2d');
 bc.fillStyle='#808080';bc.fillRect(0,0,sz,sz);
 let s=9021;const rnd=()=>((s=(s*16807)%2147483647)/2147483647);
 // Subtle warm mineral blotches
 for(let i=0;i<240;i++){
  const x=rnd()*sz,y=rnd()*sz,r=14+rnd()*36;
  const warm=rnd()>0.5;
  const g=dc.createRadialGradient(x,y,2,x,y,r);
  g.addColorStop(0,warm?'rgba(168,158,142,0.22)':'rgba(128,122,112,0.20)');
  g.addColorStop(1,'rgba(153,145,132,0)');
  dc.fillStyle=g;dc.beginPath();dc.arc(x,y,r,0,Math.PI*2);dc.fill();
 }
 // Fine plaster-of-Paris sand grains and micro-pores
 for(let i=0;i<14000;i++){
  const x=rnd()*sz,y=rnd()*sz,r=0.5+rnd()*1.3;
  const d=Math.floor((rnd()-0.5)*34);
  dc.fillStyle='rgb('+(132+d)+','+(124+d)+','+(112+d)+')';
  dc.fillRect(x,y,r,r);
  const bv=128+d*2;
  bc.fillStyle='rgb('+bv+','+bv+','+bv+')';
  bc.fillRect(x,y,r,r);
 }
 for(let i=0;i<160;i++){
  const x=rnd()*sz,y=rnd()*sz,r=1.2+rnd()*2.8;
  dc.fillStyle='rgba(102,95,85,0.28)';dc.beginPath();dc.arc(x,y,r,0,Math.PI*2);dc.fill();
  bc.fillStyle='rgba(60,60,60,0.45)';bc.beginPath();bc.arc(x,y,r,0,Math.PI*2);bc.fill();
 }
 const map=new T.CanvasTexture(dCan);
 map.encoding=T.sRGBEncoding;map.wrapS=map.wrapT=T.RepeatWrapping;map.repeat.set(16,16);map.anisotropy=8;
 const bump=new T.CanvasTexture(bCan);
 bump.wrapS=bump.wrapT=T.RepeatWrapping;bump.repeat.set(16,16);bump.anisotropy=8;
 return {map,bump};
}

function addSphericalUVAndAO(geometry,aoBuf,baseHex,ridgeHex,pitHex){
 const pos=geometry.attributes.position;
 const n=pos.count;
 const ao=new Float32Array(aoBuf);
 const uvs=new Float32Array(n*2);
 const cols=new Float32Array(n*3);
 const cBase=new T.Color(baseHex).convertSRGBToLinear(),cRidge=new T.Color(ridgeHex).convertSRGBToLinear(),cPit=new T.Color(pitHex).convertSRGBToLinear(),tmp=new T.Color();
 for(let i=0;i<n;i++){
  const x=pos.getX(i),y=pos.getY(i),z=pos.getZ(i);
  uvs[i*2]=x*1.6+z*0.7;
  uvs[i*2+1]=y*1.6+z*0.7;
  const a=i<ao.length?ao[i]:0.9;
  if(a<0.86){
   const t=T.MathUtils.clamp((a-0.34)/0.52,0,1);
   tmp.copy(cPit).lerp(cBase,t);
  }else{
   const t=T.MathUtils.clamp((a-0.86)/0.26,0,1);
   tmp.copy(cBase).lerp(cRidge,t);
  }
  cols[i*3]=tmp.r;cols[i*3+1]=tmp.g;cols[i*3+2]=tmp.b;
 }
 geometry.setAttribute('uv',new T.BufferAttribute(uvs,2));
 geometry.setAttribute('color',new T.BufferAttribute(cols,3));
 return geometry;
}

function addCuticularSetae(parentMesh,geometry,count,hairLen,seedInit){
 const pos=geometry.attributes.position;
 const nor=geometry.attributes.normal;
 const n=pos.count;
 let s=seedInit;const rnd=()=>((s=(s*16807)%2147483647)/2147483647);
 const cone=new T.ConeGeometry(0.0036,hairLen,4,1);
 cone.translate(0,hairLen*0.5,0);
 const mat=new T.MeshStandardMaterial({color:new T.Color(0x9e6432).convertSRGBToLinear(),roughness:0.58,metalness:0.05});
 const inst=new T.InstancedMesh(cone,mat,count);
 const dummy=new T.Object3D(),v=new T.Vector3(),vn=new T.Vector3(),up=new T.Vector3(0,1,0),dir=new T.Vector3();
 let placed=0,tries=0;
 while(placed<count&&tries<count*12){
  tries++;
  const idx=Math.floor(rnd()*n);
  vn.set(nor.getX(idx),nor.getY(idx),nor.getZ(idx)).normalize();
  if(vn.y<-0.15)continue; // Mostly dorsal and lateral setae
  v.set(pos.getX(idx),pos.getY(idx),pos.getZ(idx));
  dummy.position.copy(v).addScaledVector(vn,-0.002);
  // Slight natural posterior slant (-X is posterior)
  dir.copy(vn).add(new T.Vector3(-0.38,0.18,0)).normalize();
  dummy.quaternion.setFromUnitVectors(up,dir);
  const sc=0.72+rnd()*0.58;
  dummy.scale.set(sc*0.85,sc,sc*0.85);
  dummy.updateMatrix();
  inst.setMatrixAt(placed++,dummy.matrix);
 }
 inst.count=placed;
 inst.instanceMatrix.needsUpdate=true;
 parentMesh.add(inst);
}

function makeOrganicLimbGeo(profile,radialSegs=12){
 // profile: array of [t (0..1), radius]
 const pts=profile.map(([t,r])=>new T.Vector2(Math.max(0.001,r),t));
 const g=new T.LatheGeometry(pts,radialSegs);
 g.computeVertexNormals();
 return g;
}

function makeMandibleGeo(side){
 const shape=new T.Shape();
 shape.moveTo(0,0);
 shape.bezierCurveTo(0.08,0.03*side,0.17,0.01*side,0.225,-0.065*side);
 // Inner denticulate masticatory margin
 shape.lineTo(0.195,-0.082*side);
 shape.lineTo(0.180,-0.068*side);
 shape.lineTo(0.155,-0.074*side);
 shape.lineTo(0.140,-0.058*side);
 shape.lineTo(0.112,-0.060*side);
 shape.lineTo(0.095,-0.045*side);
 shape.bezierCurveTo(0.05,-0.042*side,0.018,-0.03*side,0,-0.025*side);
 shape.closePath();
 const g=new T.ExtrudeGeometry(shape,{depth:0.028,bevelEnabled:true,bevelThickness:0.011,bevelSize:0.009,bevelSegments:3});
 g.rotateX(Math.PI/2);
 g.translate(0,0.014,0);
 g.computeVertexNormals();
 return g;
}

async function buildAnt(seq){
 const buffers=await Promise.all([
  'gaster','thorax','head','neurons','gaster_ao','thorax_ao','head_ao'
 ].map(n=>get(n+'.bin','arrayBuffer')));
 if(seq!==generation)return;
 const gasterBuf=buffers[0],thoraxBuf=buffers[1],headBuf=buffers[2],neuronsBuf=buffers[3];
 const gasterAO=buffers[4],thoraxAO=buffers[5],headAO=buffers[6];

 const V=(...a)=>new T.Vector3(...a),Y=V(0,1,0),tau=Math.PI*2;
 const group=(parent)=>{const a=new T.Group();parent.add(a);return a};
 const ground=group(rig),ant=group(ground),root=group(ant);
 const rec=new AntReceptors(new Float32Array(neuronsBuf));
 const cxData=await get('flycx.json');if(seq!==generation)return;
 const w=window.antWorld=new AntWorld(rec,new FlyCompass(cxData)),b=w.b;

 const chitinTex=makeChitinTextures();
 const arenaTex=makePlasterArenaTextures();

 // Natural Ooceraea biroi ferruginous chestnut-mahogany PBR materials
 const bodyMat=new T.MeshPhysicalMaterial({
  color:0xffffff,vertexColors:true,
  roughness:0.44,metalness:0.03,
  clearcoat:0.34,clearcoatRoughness:0.32,
  bumpMap:chitinTex.bump,bumpScale:0.007,
  envMapIntensity:0.88,side:T.DoubleSide
 });
 const legMat=new T.MeshPhysicalMaterial({
  color:new T.Color(0x5c240d).convertSRGBToLinear(),roughness:0.38,metalness:0.03,
  clearcoat:0.30,clearcoatRoughness:0.34,
  bumpMap:chitinTex.bump,bumpScale:0.004,
  envMapIntensity:0.85
 });
 const tibiaMat=new T.MeshPhysicalMaterial({
  color:new T.Color(0x6e2e12).convertSRGBToLinear(),roughness:0.38,metalness:0.02,
  clearcoat:0.28,clearcoatRoughness:0.34,
  envMapIntensity:0.85
 });
 const tarsusMat=new T.MeshPhysicalMaterial({
  color:new T.Color(0x823e1b).convertSRGBToLinear(),roughness:0.44,metalness:0.02,
  clearcoat:0.22,clearcoatRoughness:0.40,
  envMapIntensity:0.80
 });
 const darkJointMat=new T.MeshPhysicalMaterial({
  color:new T.Color(0x280c04).convertSRGBToLinear(),roughness:0.42,metalness:0.04,
  clearcoat:0.24,clearcoatRoughness:0.38
 });
 const clubMat=new T.MeshPhysicalMaterial({
  color:new T.Color(0x8a421b).convertSRGBToLinear(),roughness:0.36,metalness:0.02,
  clearcoat:0.35,clearcoatRoughness:0.30,
  envMapIntensity:0.90
 });

 const makeMesh=(parent,g,m,x=0,y=0,z=0,shadow=true)=>{
  const o=new T.Mesh(g,m);o.position.set(x,y,z);
  if(shadow){o.castShadow=true;o.receiveShadow=true;}
  parent.add(o);return o;
 };

 // Real Antscan micro-CT body regions with baked cavity AO and natural color gradient
 const gasterGeo=addSphericalUVAndAO(geom(gasterBuf),gasterAO,0x5a210b,0x7d3616,0x1a0702);
 const thoraxGeo=addSphericalUVAndAO(geom(thoraxBuf),thoraxAO,0x551f0a,0x763214,0x180602);
 const headGeo=addSphericalUVAndAO(geom(headBuf),headAO,0x521d09,0x733013,0x170602);

 const gaster=makeMesh(root,gasterGeo,bodyMat,-0.37,0.04,-0.04);
 const thorax=makeMesh(root,thoraxGeo,bodyMat,0.03,0,0);
 const head=makeMesh(root,headGeo,bodyMat,0.56,0.014,0.025);

 // Subtle internal arthrodial neck/waist collars so turning never exposes hollow gaps
 const collarGeo=new T.SphereGeometry(1,14,10);
 const neckCollar=makeMesh(root,collarGeo,darkJointMat,0.34,-0.01,0.015,false);
 neckCollar.scale.set(0.085,0.072,0.072);
 const waistCollar=makeMesh(root,collarGeo,darkJointMat,-0.24,0.015,-0.015,false);
 waistCollar.scale.set(0.078,0.068,0.068);

 // Microscopic golden-amber cuticular setae on dorsal/lateral body
 addCuticularSetae(head,headGeo,210,0.058,101);
 addCuticularSetae(thorax,thoraxGeo,250,0.062,202);
 addCuticularSetae(gaster,gasterGeo,390,0.068,303);

 // Pre-built organic limb geometries (Lathe profiles)
 const coxaGeo=makeOrganicLimbGeo([[0,0.015],[0.2,0.046],[0.55,0.048],[0.88,0.032],[1,0.018]],12);
 const trochanterGeo=makeOrganicLimbGeo([[0,0.022],[0.5,0.030],[1,0.024]],10);
 const femurGeo=makeOrganicLimbGeo([[0,0.022],[0.12,0.034],[0.38,0.050],[0.62,0.048],[0.88,0.032],[1,0.022]],12);
 const tibiaGeo=makeOrganicLimbGeo([[0,0.020],[0.15,0.024],[0.55,0.030],[0.88,0.033],[1,0.019]],12);
 const basitarsusGeo=makeOrganicLimbGeo([[0,0.016],[0.45,0.015],[0.9,0.013],[1,0.011]],9);
 const tarsomereGeo=makeOrganicLimbGeo([[0,0.010],[0.45,0.0135],[0.85,0.012],[1,0.009]],8);
 const spurGeo=new T.ConeGeometry(0.007,0.078,6);spurGeo.translate(0,0.039,0);
 const clawGeo=new T.ConeGeometry(0.0055,0.042,5);clawGeo.translate(0,0.021,0);

 // Antenna segment geometries (characteristic Ooceraea thick-clubbed 9-segmented antennae)
 const scapeGeo=makeOrganicLimbGeo([[0,0.015],[0.15,0.022],[0.55,0.027],[0.88,0.034],[1,0.024]],12);
 const funicleGeo=makeOrganicLimbGeo([[0,0.016],[0.35,0.025],[0.75,0.027],[1,0.019]],10);
 const clubGeo=makeOrganicLimbGeo([[0,0.020],[0.2,0.036],[0.52,0.048],[0.82,0.042],[0.96,0.024],[1,0.004]],14);

 const alignLimb=(meshObj,a,b)=>{
  const d=b.clone().sub(a);
  const len=d.length();
  meshObj.position.copy(a);
  meshObj.scale.set(1,len,1);
  if(len>1e-5)meshObj.quaternion.setFromUnitVectors(Y,d.divideScalar(len));
 };

 const antennae=[],mandibles=[],legs=[];
 const jointGeo=new T.SphereGeometry(0.021,10,8);

 for(const side of [-1,1]){
  // 1. Sculpted sub-triangular mandibles + maxillary palps
  const mandPivot=group(head);
  mandPivot.position.set(0.205,-0.095,side*0.105);
  const mandMesh=makeMesh(mandPivot,makeMandibleGeo(side),darkJointMat,0,0,0);
  mandMesh.rotation.z=-0.22;
  mandMesh.rotation.y=-side*0.14;
  mandibles.push({pivot:mandPivot,side});

  // Subtle maxillary palp under mandible
  const palp=makeMesh(head,basitarsusGeo,tarsusMat,0.19,-0.135,side*0.055,false);
  palp.scale.set(0.7,0.09,0.7);palp.rotation.z=-1.05;palp.rotation.x=side*0.2;

  // 2. Characteristic Ooceraea 9-segmented thick-clubbed geniculate antennae
  const antBase=group(head);
  antBase.position.set(0.225,0.005,side*0.092);
  // Torulus socket ring
  const tor=makeMesh(antBase,jointGeo,darkJointMat,0,0,0,false);tor.scale.set(1.3,1.2,1.3);
  const elbowPos=V(0.32,0.115,side*0.265);
  const scapeMesh=makeMesh(antBase,scapeGeo,legMat);
  alignLimb(scapeMesh,V(0,0,0),elbowPos);

  const funicleGroup=group(antBase);
  funicleGroup.position.copy(elbowPos);
  const elbowCondyle=makeMesh(funicleGroup,jointGeo,darkJointMat,0,0,0,false);elbowCondyle.scale.setScalar(1.05);
  // Pedicel + 6 funicular bead segments curving gently forward-downward
  const fDir=V(0.42,-0.34,side*0.18).normalize();
  let cur=V(0,0,0);
  for(let i=0;i<7;i++){
   const segLen=i===0?0.062:0.044+i*0.004;
   const next=cur.clone().addScaledVector(fDir,segLen);
   // Slight organic droop along funiculus
   fDir.y-=0.045;fDir.normalize();
   const seg=makeMesh(funicleGroup,funicleGeo,i>4?clubMat:tibiaMat);
   const radScale=0.82+i*0.10;
   alignLimb(seg,cur,next);
   seg.scale.x*=radScale;seg.scale.z*=radScale;
   cur=next;
  }
  // Prominent bulbous apical club (hallmark of Ooceraea biroi)
  const clubEnd=cur.clone().addScaledVector(fDir,0.175);
  const clubMesh=makeMesh(funicleGroup,clubGeo,clubMat);
  alignLimb(clubMesh,cur,clubEnd);
  antennae.push({base:antBase,funicle:funicleGroup,side});

  // 3. Six anatomically contoured segmented legs (fore, mid, hind)
  for(let j=0;j<3;j++){
   const hipX=[0.225,0.015,-0.155][j];
   const hipA=V(hipX,-0.072,0.112*side);
   const coxaEnd=V(hipX+(1-j)*0.072,-0.145,0.228*side);
   const trochEnd=V(hipX+(1-j)*0.092,-0.152,0.268*side);

   const coxaMesh=makeMesh(root,coxaGeo,darkJointMat);
   alignLimb(coxaMesh,hipA,coxaEnd);
   const trochMesh=makeMesh(root,trochanterGeo,legMat);
   alignLimb(trochMesh,coxaEnd,trochEnd);

   const femMesh=makeMesh(root,femurGeo,legMat);
   const kneeJoint=makeMesh(root,jointGeo,darkJointMat,0,0,0,false);
   const tibMesh=makeMesh(root,tibiaGeo,tibiaMat);
   const spurMesh=makeMesh(root,spurGeo,tarsusMat,0,0,0,false);
   const basiMesh=makeMesh(root,basitarsusGeo,tarsusMat);
   const tarsMeshes=[];
   for(let k=0;k<4;k++)tarsMeshes.push(makeMesh(root,tarsomereGeo,tarsusMat,0,0,0,false));
   const clawL=makeMesh(root,clawGeo,darkJointMat,0,0,0,false);
   const clawR=makeMesh(root,clawGeo,darkJointMat,0,0,0,false);

   // Fore legs shorter & forward-reaching, mid lateral, hind longer & posterior
   const femLen=[0.48,0.52,0.58][j];
   const tibLen=[0.50,0.54,0.62][j];
   const footX=[0.66,0.04,-0.72][j];
   const footZ=side*[0.70,0.88,0.80][j];
   const l=w.legs[legs.length];

   legs.push(H=>{
    const foot=V(footX+l.stroke,l.lift-H+0.012,footZ);
    // Tarsal arch: ankle rises smoothly behind/inward from the planted claw tip
    const ankle=foot.clone().add(V((j-1)*0.125,0.125,-side*0.165));
    const axis=ankle.clone().sub(trochEnd);
    const d=Math.min(axis.length(),femLen+tibLen-0.01);
    axis.normalize();
    const t=(d*d+femLen*femLen-tibLen*tibLen)/(2*d);
    const h=Math.sqrt(Math.max(0,femLen*femLen-t*t));
    const normal=V((1-j)*0.36,1,0.18*side);
    normal.addScaledVector(axis,-normal.dot(axis)).normalize();
    const knee=trochEnd.clone().addScaledVector(axis,t).addScaledVector(normal,h);

    alignLimb(femMesh,trochEnd,knee);
    kneeJoint.position.copy(knee);
    alignLimb(tibMesh,knee,ankle);

    // Distal tibial spur (prominent antenna-cleaning calcar on foreleg)
    const tibDir=ankle.clone().sub(knee).normalize();
    const spurDir=tibDir.clone().add(V(j===0?0.35:-0.2,-0.55,-side*0.35)).normalize();
    spurMesh.position.copy(ankle).addScaledVector(tibDir,-0.03);
    spurMesh.quaternion.setFromUnitVectors(Y,spurDir);
    spurMesh.scale.setScalar(j===0?1.25:0.85);

    // 5-segmented tarsus (basitarsus + 4 bead tarsomeres + paired claws)
    const midTars=ankle.clone().lerp(foot,0.46);midTars.y-=0.022;
    alignLimb(basiMesh,ankle,midTars);
    let tp=midTars;
    for(let k=0;k<4;k++){
     const frac=(k+1)/4;
     const tn=midTars.clone().lerp(foot,frac);
     tn.y=T.MathUtils.lerp(midTars.y,foot.y,Math.pow(frac,0.75));
     alignLimb(tarsMeshes[k],tp,tn);
     tp=tn;
    }
    const fDir=foot.clone().sub(midTars).normalize();
    const cDirL=fDir.clone().add(V(0,-0.32,0.42)).normalize();
    const cDirR=fDir.clone().add(V(0,-0.32,-0.42)).normalize();
    clawL.position.copy(foot);clawL.quaternion.setFromUnitVectors(Y,cDirL);
    clawR.position.copy(foot);clawR.quaternion.setFromUnitVectors(Y,cDirR);
   });
  }
 }

 // Organic pale-amber food/brood pellet carried between mandibles
 const broodMat=new T.MeshPhysicalMaterial({color:0xead6b0,roughness:0.42,metalness:0.0,clearcoat:0.25,clearcoatRoughness:0.4});
 const pellet=makeMesh(head,new T.SphereGeometry(1,16,12),broodMat,0.365,-0.105,0);
 pellet.scale.set(0.088,0.068,0.072);

 // Natural Kronauer-Lab plaster-of-Paris foraging arena
 scene.background=new T.Color(0x1b2428);
 scene.fog=new T.Fog(0x1b2428,28,72);

 const floorMat=new T.MeshStandardMaterial({
  map:arenaTex.map,bumpMap:arenaTex.bump,bumpScale:0.045,
  roughness:0.90,metalness:0.02
 });
 const floor=new T.Mesh(new T.CircleGeometry(w.radius,128),floorMat);
 floor.rotation.x=-Math.PI/2;
 floor.receiveShadow=true;
 ground.add(floor);

 // Clean translucent acrylic arena rim
 const rimMat=new T.MeshPhysicalMaterial({color:0xc8dde0,roughness:0.18,metalness:0.05,transparent:true,opacity:0.26,depthWrite:false});
 const rim=new T.Mesh(new T.CylinderGeometry(w.radius,w.radius,0.72,128,1,true),rimMat);
 rim.position.set(0,0.36,0);ground.add(rim);

 function border(parent,r,y,thick,color,op=0.85){
  const o=new T.Mesh(new T.RingGeometry(r-thick,r,96),new T.MeshBasicMaterial({color,side:T.DoubleSide,transparent:op<1,opacity:op}));
  o.position.set(0,y,0);o.rotation.x=-Math.PI/2;parent.add(o);return o;
 }
 border(ground,16,0.724,0.075,0x8ec4c2,0.75);
 border(ground,16,0.008,0.055,0x6e8f8d,0.65);

 // Nest chamber (recessed dark damp plaster ring) and food/brood cache
 const nest=group(ground),food=group(ground);
 nest.position.set(w.nest[0],0.004,w.nest[1]);
 food.position.set(w.food[0],0.004,w.food[1]);
 border(nest,1.02,0.006,0.055,0x49c6be,0.85);
 border(food,0.92,0.006,0.050,0xe2a854,0.85);

 const nestOuter=makeMesh(nest,new T.CylinderGeometry(0.72,0.82,0.04,32),new T.MeshStandardMaterial({color:0x625d55,roughness:0.95}),0,0.015,0,false);
 nestOuter.receiveShadow=true;
 const nestHole=makeMesh(nest,new T.CylinderGeometry(0.46,0.44,0.045,32),new T.MeshStandardMaterial({color:0x23211e,roughness:0.98}),0,0.018,0,false);

 // Realistic organic brood/food cluster
 const foodMat2=new T.MeshPhysicalMaterial({color:0xdab77c,roughness:0.46,clearcoat:0.20,clearcoatRoughness:0.45});
 for(let i=0;i<14;i++){
  const ang=i*2.399,rad=0.14*Math.sqrt(i);
  const o=makeMesh(food,new T.SphereGeometry(1,14,10),i%3===0?foodMat2:broodMat,rad*Math.cos(ang),0.046,rad*Math.sin(ang));
  o.scale.set(0.115,0.068,0.072);
  o.rotation.y=ang+0.7;
 }

 report('Ooceraea biroi','Движение муравья','Гибридная модель использует обоняние CRANTb, нейроны ориентации дрозофилы и навигацию I2Bot. Полной карты связей муравья нет.',
 '<div class="row"><span id="state"></span><output id="rate"></output></div>'+row('Скорость','<span id="velocity"></span>')+row('Пройдено','<span id="path"></span>')+row('Доставлено порций','<span id="count"></span>')+
 '<h2>Обоняние · CRANTb</h2>'+row('Узлы трёх клеток','1 182')+row('Лево / право','<span id=olf></span>')+'<button id=smell style="font-size:12px;margin-top:8px">Отключить обоняние</button><h2>Компас · Drosophila</h2>'+row('Клетки / связи','148 / 7 216')+row('Курс сети','<span id=heading></span>')+'<button id=cx style="font-size:12px;margin-top:8px">Отключить компас</button><h2>Навигация · I2Bot</h2><div id="units"></div><p>88 сигналов сети и приводов</p>'+row('Левый и правый привод','<span id="motors"></span>')+
 '<h2>Обмен веществ</h2>'+['Энергия','Дофамин','Октопамин','Серотонин'].map((l,i)=>row(l,'<span id="chem'+i+'"></span>')).join('')+
 '<p>Золотая метка обозначает корм, голубая показывает гнездо. Двойной щелчок по арене переносит корм.</p>');
 $('detail').textContent='Antscan, CASENT0741391 (Katzke et al., 2025, KIT Light Source, CC BY 4.0, DOI 10.35097/mqa73h36p7t704mu) · Микро-КТ тело с запечённым рельефом, хитиновыми щетинками, жвалами, 9-члениковыми булавовидными усиками и сочленёнными лапками. Навигация: I2Bot, Sun et al. Компас: Male CNS v1.0, Janelia FlyEM и Google Research, CC BY 4.0.';
 $('cx').onclick=()=>{b.compass.enabled=!b.compass.enabled;$('cx').textContent=b.compass.enabled?'Отключить компас':'Включить компас'};
 $('smell').onclick=()=>{rec.muted=!rec.muted;$('smell').textContent=rec.muted?'Включить обоняние':'Отключить обоняние'};
 const units=Array.from(b.activity,()=>$('units').appendChild(document.createElement('i')));
 $('motion').hidden=false;$('controls').hidden=true;

 const ui={paused:false,extPaused:false,full:false,angle:0.55,pitch:0.68,scale:0.74};
 let last=performance.now(),acc=0,meter=last,mstart=0,hud=0,ratio=1;
 const track=()=>{
  const center=ui.full?V():V(w.x,0.34,w.z),az=ui.angle,e=ui.full?1.36:ui.pitch;
  const dist=(ui.full?58:6.6)*ui.scale/Math.min(1,camera.aspect);
  camera.position.copy(center).addScaledVector(V(Math.sin(az)*Math.cos(e),Math.sin(e),Math.cos(az)*Math.cos(e)),dist);
  camera.lookAt(center);
  if(window.antKeyLight){
   const k=window.antKeyLight;
   if(ui.full){
    k.position.set(10,22,12);k.target.position.set(0,0,0);
   }else{
    k.position.set(w.x+3.2,6.8,w.z+3.6);k.target.position.set(w.x,0.2,w.z);
   }
   k.target.updateMatrixWorld();
  }
  dirty=true;
 };
 $('toggleView').textContent='Вся арена';$('pauseAnt').textContent='Пауза';$('silence').textContent='Отключить сеть';
 $('toggleView').onclick=()=>{ui.full=!ui.full;ui.scale=ui.full?1:0.72;$('toggleView').textContent=ui.full?'Следить':'Вся арена';track()};
 $('pauseAnt').onclick=()=>{ui.paused=!ui.paused;last=performance.now();meter=last;mstart=w.s;$('pauseAnt').textContent=ui.paused?'Продолжить':'Пауза'};
 $('silence').onclick=()=>{b.silent=!b.silent;$('silence').textContent=b.silent?'Включить сеть':'Отключить сеть'};
 $('again').onclick=()=>load('walk');
 rig.rotation.set(0,0,0);track();

 function foodAt(e){
  const r=canvas.getBoundingClientRect();
  ray.setFromCamera(new T.Vector2((e.clientX-r.left)*2/r.width-1,1-2*(e.clientY-r.top)/r.height),camera);
  const p=ray.ray.intersectPlane(new T.Plane(Y,0),V());
  if(!p||p.length()>13.25||Math.hypot(w.nest[0]-p.x,w.nest[1]-p.z)<3.5)return;
  w.food=[p.x,p.z];food.position.set(p.x,0.004,p.z);dirty=true;
 }
 function setExternalPaused(p){
  ui.extPaused=!!p;
  last=performance.now();meter=last;mstart=w.s;
 }
 function frame(now){
  const elapsed=Math.max(0,now-last);last=now;
  const stopped=ui.paused||ui.extPaused||document.hidden;
  if(!stopped)acc+=Math.min(0.4,elapsed*0.001);
  while(acc>=0.005){w.step();acc-=0.005}
  if(now-meter>=800){ratio=(w.s-mstart)*1000/(now-meter);meter=now;mstart=w.s}
  if(!stopped||dirty){
   ant.position.set(w.x,0,w.z);ant.rotation.y=w.yaw;
   const spd=Math.min(1,Math.abs(w.speed));
   const H=0.415+0.018*Math.sin(tau*2*w.phase)*spd;
   root.position.y=H;
   // Subtle organic tripod gait pitch and roll
   root.rotation.z=0.018*Math.sin(tau*2*w.phase)*spd;
   root.rotation.x=0.022*Math.sin(tau*w.phase)*spd;
   for(const set of legs)set(H);
   head.rotation.y=0.042*w.turn+0.03*Math.sin(w.s*3.4);
   head.rotation.z=-0.04+0.025*Math.sin(w.s*5.1);
   gaster.rotation.y=-0.028*w.turn;
   gaster.rotation.z=0.02*Math.sin(tau*2*w.phase+0.6)*spd;
   pellet.visible=b.carrying;
   // Natural mandible grip when carrying food, subtle exploratory opening while foraging
   const jawOpen=b.carrying?0.12:0.06+0.05*Math.sin(w.s*4.2);
   for(const m of mandibles){m.pivot.rotation.y=m.side*jawOpen}
   // Asynchronous exploratory antenna waving and substrate tapping
   antennae.forEach((a,i)=>{
    const ph=w.s*9.5+i*2.35;
    a.base.rotation.y=0.14*Math.sin(ph)+0.06*Math.cos(ph*0.47);
    a.base.rotation.z=0.11*Math.sin(ph*0.72+i);
    a.funicle.rotation.z=-0.16+0.18*Math.sin(ph*1.15+0.8);
    a.funicle.rotation.y=a.side*(0.08+0.10*Math.cos(ph*0.85));
   });
   track();
  }
  if(now-hud>105){
   hud=now;
   $('state').textContent=ui.paused?'Пауза':b.silent?'Сеть отключена':!b.compass.enabled?'Компас выключен':b.carrying?'К гнезду':'Поиск корма';
   $('rate').textContent=(stopped?0:ratio).toFixed(2)+'×';$('path').textContent=w.path.toFixed(1)+' мм';
   $('velocity').textContent=Math.abs(w.speed).toFixed(2)+' мм/с';$('count').textContent=b.delivered;
   $('heading').textContent=b.compass.confidence>0?(Math.round(b.compass.theta*180/Math.PI)+360)%360+'°':'-';
   $('olf').textContent=(rec.left.reduce((x,y)=>x+y)/3).toFixed(3)+' / '+(rec.right.reduce((x,y)=>x+y)/3).toFixed(3);
   $('motors').textContent=w.left.toFixed(2)+' / '+w.right.toFixed(2);
   [b.energy,b.modulators.dopamine,b.modulators.octopamine,b.modulators.serotonin].forEach((v,i)=>$('chem'+i).textContent=v.toFixed(3));
   units.forEach((u,i)=>u.style.opacity=String(0.07+0.93*b.activity[i]));
  }
 }
 motion={frame,ui,track,foodAt,setExternalPaused};
 frame(last);
 busy('Перетаскивание поворачивает камеру. Колесо меняет масштаб. Двойной щелчок переносит корм.');
 window.antReady='walk';
}
