// Linear cable approximation on three measured CRANTb L2 trees.
// Graph topology and segment lengths come from the public CRANTpy examples.
// Effective electrotonic length, time constants, injection sites, picking the
// opposite tip for readout and mirroring for the other antenna are hypotheses.
// The solver keeps one state per node; no artificial inter-cell synapses.
(()=>{
 class Cable {
  constructor(data) {
   const ids=new Map(),edges=[],points=[];
   const index=(i)=>{
    const v=data.subarray(i,i+3),key=v.join(',');
    if(!ids.has(key)){ids.set(key,edges.length);edges.push([]);points.push(v)}
    return ids.get(key)
   };
   for(let i=0;i<data.length;i+=6){
    const a=index(i),b=index(i+3),length=1000*Math.hypot(data[i]-data[i+3],data[i+1]-data[i+4],data[i+2]-data[i+5]);
    edges[a].push([b,length]);edges[b].push([a,length]);
   }
   const n=this.n=ids.size;
   if(n!==data.length/6+1) throw Error('Неверное число узлов');
   const array=()=>new Float64Array(n),distance=array(),length=array();
   const order=[points.reduce((best,p,i)=>p[1]<points[best][1]?i:best,0)];
   const parent=this.parent=new Int32Array(n);parent.fill(-1);
   const area=this.area=array(),seen=new Set(order);
   let far=0;
   for(let i=0;i<order.length;i++){
    for (const [j,l] of edges[order[i]]){
     if(seen.has(j))continue;seen.add(j);
     const k=order.length;order.push(j);parent[k]=i;length[k]=l;
     distance[k]=distance[i]+l;area[i]+=l*.5;area[k]+=l*.5;
     if(distance[k]>distance[far])far=k
    }
   }
   if(order.length!==n)throw Error('Разорванное дерево');
   this.far=far;this.extent=distance[far];
   // Passive implicit Euler, dt = 5 ms, tau = 6 ms and lambda = 240 µm.
   // Pre-factor the symmetric tree matrix once (leaf elimination).
   const conductance=this.g=array(),cap=this.cap=array(),diag=array(),gain=this.gain=array();
   for(let i=0;i<n;i++){
    cap[i]=area[i]*6/5;diag[i]=cap[i]+area[i];
    if(i>0){const k=conductance[i]=240**2/length[i];diag[i]+=k;diag[parent[i]]+=k}
   }
   for(let i=n-1;i>0;i--){
    gain[i]=conductance[i]/diag[i];diag[parent[i]]-=conductance[i]*gain[i]
   }
   this.inv=diag.map(x=>1/x);
   this.l=array();this.r=array();this.norm=1;
   let dc=0;for(let i=0;i<80;i++)dc=this.pass(this.l,1);
   if(!(dc>0))throw Error('Численная ошибка при нормировке');
   this.norm=1/dc;this.l.fill(0)
  }
  pass(state,input){
   const {gain,parent,n,inv,cap}=this;
   for(let i=0;i<n;i++)state[i]*=cap[i];
   state[0]+=input;
   for(let i=n-1;i>0;i--)state[parent[i]]+=gain[i]*state[i];
   state[0]*=inv[0];
   for(let i=1;i<n;i++)state[i]=state[i]*inv[i]+gain[i]*state[parent[i]];
   return state[this.far]*this.norm
  }
 }
 class AntReceptors {
  constructor(coords){
   this.trees=[new Cable(coords.subarray(0,483*6)),new Cable(coords.subarray(483*6,870*6)),new Cable(coords.subarray(870*6))];
   this.left=new Float64Array(3);this.right=this.left.slice();this.muted=false
  }
  apply(s){
   let l=0,r=0;
   for(let i=0;i<3;i++){
    const c=this.trees[i];
    l+=this.left[i]=c.pass(c.l,this.muted?0:s.left);
    r+=this.right[i]=c.pass(c.r,this.muted?0:s.right)
   }
   s.left=l/3;s.right=r/3;return s
  }
 }
 globalThis.AntReceptors=AntReceptors
})();
