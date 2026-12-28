// Coordinates are in millimetres. Positive yaw rotates +X toward -Z.
// Two antennae feed concentration and proximity back into the steering circuit.
(()=>{
 const sat=x=>Math.max(0,Math.min(1,x)),R=16;
 class AntWorld {
  constructor(receptors,compass){
   this.receptors=receptors;
   this.b=new AntBrain();this.b.compass=compass;this.x=-7;this.z=0;this.yaw=.75;this.speed=0;this.turn=0;
   this.nest=[-7,0];this.food=[7,0];this.s=0;this.path=0;this.impacts=0;this.radius=R;
   this.legs=Array.from({length:6},(_,i)=>({phase:i%2*.5,stroke:0,swing:false,lift:0}));
   this.phase=0; this.peak=0; this.left=0;this.right=0;
  }
  sense(){
   const b=this.b,c=Math.cos(this.yaw),s=Math.sin(this.yaw),target=b.carrying?this.nest:this.food;
   const tip=k=>{
    let x=this.x+1.65*c+k*.65*s,z=this.z-1.65*s+k*.65*c;
    return [Math.exp(-Math.hypot(x-target[0],z-target[1])/6),sat((Math.hypot(x,z)-R+2.6)/2.6)];
   };
   const [left,wallL]=tip(-1),[right,wallR]=tip(1);
   const contact=t=>Math.hypot(this.x-t[0],this.z-t[1])<1.46;
   return {left,right,wallL,wallR,food:contact(this.food),nest:contact(this.nest),speed:this.speed,turn:this.turn,yaw:this.yaw};
  }
  step(dt=.005){
   const signal=this.sense();
   if(this.receptors)this.receptors.apply(signal);
   const o=this.b.step(dt,signal);
   this.s+=dt;this.left=o.left;this.right=o.right;
   const v=(o.left+o.right)*5,w=(o.right-o.left)*5;
   this.speed+=(v-this.speed)*(1-Math.exp(-dt/.030));
   this.turn+=(w-this.turn)*(1-Math.exp(-dt/.027));
   this.yaw+=this.turn*dt;
   const dx=Math.cos(this.yaw)*this.speed*dt,dz=-Math.sin(this.yaw)*this.speed*dt;
   const r=Math.hypot(this.x+dx,this.z+dz);
   if(r>R-1.31) {
    // Impenetrable rim. Never teleport or steer on a collision.
    this.impacts++;this.speed=0;
   } else {this.x+=dx;this.z+=dz;this.path+=Math.hypot(dx,dz);this.peak=Math.max(this.peak,r)}
   const effort=Math.max(Math.abs(this.speed),Math.abs(this.turn)*.83);
   const freq=Math.min(16,effort/.69);
   this.phase=(this.phase+dt*freq)%1;
   for(let i=0;i<6;i++) {
    const l=this.legs[i],p=l.phase=(this.phase+(i%2)*.5)%1;
    const drive=this.speed+this.turn*(i<3?-.79:.79);
    const amplitude=Math.max(-.245,Math.min(.245,drive*.30/Math.max(1,freq)));
    l.swing=p>.6;l.stroke=amplitude*(p<.6?1-2*p/.6:-Math.cos(Math.PI*(p-.6)/.4));
    l.lift=p>.6?.19*Math.sin(Math.PI*(p-.6)/.4)*sat(effort):0;
   }
  }
 }
 globalThis.AntWorld=AntWorld;
})();
