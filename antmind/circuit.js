// The IDs are decimal strings, since JS floats cannot preserve 64-bit CAVE IDs.
// Linear impulse-response experiment with the original published synapse counts.
// No transmitter labels are supplied. Choose one sign for the source explicitly.
class Projection {
  constructor(data) {
    this.data=data;
    this.v=new Float64Array(data.edges.length);this.conductance=this.v.slice();
    this.time=0;this.history=[];this.peak=0;this.inhibited=false;
  }
  impulse(sign=1) {
    if(this.inhibited)return;
    for(let i=0;i<this.v.length;i++)this.conductance[i]+=sign*this.data.edges[i].weight/40;
  }
  step() {
    // Exact integration over one ms, unitless response, tauSyn 5, tauMem 20 ms.
    const ds=Math.exp(-1/5),dm=Math.exp(-1/20);
    for(let i=0;i<this.v.length;i++) {
      this.v[i]=this.v[i]*dm+this.conductance[i]*(dm-ds)/3;
      this.conductance[i]*=ds;
    }
    this.time++;
    this.peak=Math.max(this.peak,Math.abs(this.v[0]));
    this.history.push(this.v[0]);if(this.history.length>260)this.history.shift();
  }
}
globalThis.Projection=Projection;
