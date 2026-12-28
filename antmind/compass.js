// The same-species measurements are cell identity, PB sector, synapse counts
// and predicted transmitter sign in the MaleCNS network. Transfer into the
// ant loop, heading input, gains and readout are modelling assumptions.
(()=>{
 const step=Math.PI/4;
 class FlyCompass {
  constructor(d) {
   this.d=d;
   const n=d.nodes.length;
   this.n=n;this.edges=d.edges.length;
   this.x=new Float64Array(n);this.input=this.x.slice();
   this.a=this.x.slice();this.b=this.x.slice();this.sector=new Int16Array(n).fill(-1);
   this.pop=new Float64Array(8);this.totals=this.pop.slice();
   this.theta=0;this.confidence=0;this.gain=1;
   this.pre=new Int32Array(this.edges);this.post=this.pre.slice();
   this.weight=new Float64Array(this.edges);this.enabled=true;
   const norm=new Float64Array(n);
   d.nodes.forEach((v,i)=>{
    if(v.sector!=null){this.a[i]=Math.cos(step*v.sector);this.b[i]=Math.sin(step*v.sector)}
    if(v.type==='EPG' && v.sector!=null) {
     this.sector[i]=v.sector;this.totals[v.sector]++
    }
   });
   if(this.totals.some(k=>!k))throw Error('Не хватает секторов EPG');
   for(const [p,q,c] of d.edges)norm[q]+=c;
   d.edges.forEach(([p,q,c],i)=>{
    this.pre[i]=p;this.post[i]=q;
    this.weight[i]=d.nodes[p].sign*c/norm[q]
   });
  }
  reset(){
   this.x.fill(0);this.pop.fill(0);this.confidence=0
  }
  read(yaw,turn,dt) {
   if(!this.enabled){this.reset();return null}
   const {x,input,pre,post,weight,pop,sector,n}=this;
   const c=Math.cos(yaw),s=Math.sin(yaw);
   input.fill(0);
   for(let j=0;j<this.edges;j++)input[post[j]]+=weight[j]*x[pre[j]];
   const k=1-Math.exp(-dt/.009);
   pop.fill(0);
   for(let i=0;i<n;i++){
    const v=this.d.nodes[i],u=sector[i]!==-1;
    const sensory=u?1.9*(c*this.a[i]+s*this.b[i])-.96:
      v.type.startsWith('PEN')? .10*(v.side==='L'?turn:-turn)-.31:-.29;
    const rate=1/(1+Math.exp(-3.2*(sensory+1.14*this.gain*input[i])));
    x[i]+=k*(rate-x[i]);
    if(u)pop[sector[i]]+=x[i]/this.totals[sector[i]];
   }
   let re=0,im=0,mag=0;
   for(let j=0;j<8;j++){re+=pop[j]*Math.cos(step*j);im+=pop[j]*Math.sin(step*j);mag+=pop[j]}
   this.confidence=Math.hypot(re,im)/Math.max(1.e-9,mag);
   this.theta=Math.atan2(im,re);
   return this.theta
  }
 }
 globalThis.FlyCompass=FlyCompass
})();
