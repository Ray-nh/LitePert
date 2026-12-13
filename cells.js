/* LitePert. An illustrative optical section of suspended cells, never study data. */
(() => {
  "use strict";
  const canvas = document.querySelector("#cell-field");
  const ctx = canvas.getContext("2d", { alpha:false });
  const section = document.querySelector("#overview");
  const button = document.querySelector("#motion");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  let playing = !reduce.matches, visible = true, frame = 0, last = 0, t = 0;
  let w, h, scale, cells, field, small;
  const {PI, sin, cos, sqrt, pow, min, max, abs} = Math, TAU = 2*PI;
  let state = 719;
  const rand = () => ((state = Math.imul(1664525,state)+1013904223 >>> 0) / 4294967296);
  const polar = (r,a) => [r*cos(a),r*sin(a)];
  const density = () => rand()+rand()+rand()+rand()-2;
  const rgb = (c,a) => "rgba("+c+","+min(1,max(0,a))+")";
  function dot(g,x,y,r,c) {
    g.fillStyle = c;
    g.beginPath(); g.arc(x,y,r,0,TAU); g.fill();
  }
  function glow(g,x,y,r,c,a) {
    const grad = g.createRadialGradient(x,y,0,x,y,r);
    grad.addColorStop(0,rgb(c,a));
    grad.addColorStop(.22,rgb(c,a*.67));
    grad.addColorStop(.54,rgb(c,a*.22));
    grad.addColorStop(1,rgb(c,0));
    g.fillStyle=grad; g.fillRect(x-r,y-r,r*2,r*2);
  }
  function shape(radius,phase,jitter=1) {
    return a => radius*(1+jitter*(.036*sin(3*a+phase)+.017*cos(5*a-phase)+.011*sin(9*a+3*phase)+.005*cos(15*a-phase)+.002*sin(32*a+2*phase)+.002*sin(49*a+phase)));
  }
  function boundary(g,R,layer=1) {
    g.beginPath();
    for(let j=0;j<=360;j++){
      const a=j*TAU/360, r=R(a)*layer;
      g.lineTo(r*cos(a),r*sin(a));
    }
    g.closePath();
  }

  // Render the membrane, cytoplasm and chromatin at independent focal depths.
  // Reuse these high-resolution optical textures, then project moving inclusions in 3D.
  function texture(n, nuclear, seed, accent) {
    state=seed;
    const surface=document.createElement("canvas");
    surface.width=surface.height=n;
    const g=surface.getContext("2d");
    const R=shape(180, seed*.017,nuclear ? 1.43:1);
    const color=nuclear ? "238,137,180" : accent;
    const cool=nuclear ? "149,130,234" : "115,164,232";
    g.translate(n/2,n/2);g.scale(n/464,n/464);
    glow(g,0,0,230,color,.12);
    g.save();
    boundary(g,R);g.clip();
    const vol=g.createRadialGradient(-38,-69,12,0,0,190);
    const stops=nuclear ?
      [[0,"#9d577f"],[.37,"#713e6f"],[.77,"#4b325c"],[.94,"#894769"],[1,"#dab1bc"]]:
      [[0,"#264b62"],[.45,"#193951"],[.8,"#102c40"],[.94,"#24515f"],[1,"#518a90"]];
    stops.forEach(([k,c])=>vol.addColorStop(k,c));
    g.fillStyle=vol;g.fillRect(-220,-220,440,440);
    g.globalCompositeOperation="screen";
    for(let i=0;i<95;i++){
      const [x,y]=polar(190*sqrt(rand()),rand()*TAU);
      glow(g,x,y,12+rand()*64, rand()>.47?color:cool,.024+.061*rand());
    }
    g.globalCompositeOperation="source-over";
    for(let i=0;i<145;i++){
      const [x,y]=polar(191*sqrt(rand()),rand()*TAU);
      glow(g,x,y,8+rand()*38,"0,6,25",.06+.28*rand());
    }
    // Short, curved tubules follow the local cortex. Internal gaps remain dark.
    g.lineCap="round";
    if(!nuclear) for(let i=0;i<202;i++){
      const a=TAU*rand(), r=76+rand()*95;
      const [x,y]=polar(r,a);
      g.save();g.translate(x,y);g.rotate(a+1.57+.72*density());
      const len=4+rand()*19, bend=density()*5;
      g.beginPath();g.moveTo(-len/2,0);g.bezierCurveTo(-len*.25,bend,len*.2,-bend,len/2,1);
      const col=rand()<.16?"255,176,133":color;
      const a0=.11+.32*rand();
      for(const [width,alpha] of [[6,.16],[2.6,.51],[1.0,1]]){
        g.lineWidth=width;g.strokeStyle=rgb(col,a0*alpha);g.stroke();
      }
      g.restore();
    }
    // Correlated fluorescent granules in clusters at different z positions.
    const grains=nuclear?900:1100;
    for(let i=0;i<grains;i++){
      const a=rand()*TAU,r=sqrt(rand())*189, [x,y]=polar(r,a);
      const c=rand()>.23?color:cool;
      const bright=rand();
      const layer=r/184;
      let alpha=(.04+.26*bright)*(nuclear?1.28:.75);
      const spread=2+7*rand();
      if(bright>.83)glow(g,x,y,spread*2,c,alpha*.59);
      for(let j=0;j<10;j++) {
        const xx=x+density()*spread, yy=y+density()*spread;
        const size=.17+.94*rand()**2;
        dot(g,xx,yy,size,rand()>.28?rgb(c,alpha*(1+layer)):rgb("2,11,23",.25));
      }
    }
    // Clustered, optically dense nucleoli and small cytoplasmic inclusions.
    if(nuclear){
      for(const [x,y,r] of [[-47,30,29],[31,-46,20],[47,14,12]]){
        glow(g,x,y,r*1.8,"254,151,189",.52);
        dot(g,x,y,r,"rgba(50,21,55,.47)");
        glow(g,x,y,r*1.06,"37,17,48",.84);
        for(let i=0;i<240;i++){
          const a=rand()*TAU,d=r*(.9+.19*density());
          dot(g,x+d*cos(a),y+d*sin(a),.3+1.1*rand(),rgb("255,156,198",.13+rand()*.41));
        }
      }
    } else {
      for(let i=0;i<230;i++) {
        const a=rand()*TAU,r=64+rand()*108,[x,y]=polar(r,a);
        const col=rand()>.7?"246,155,135":color,rad=.65+3.6*rand()**3;
        glow(g,x,y,rad*3.9,col,.12+rand()*.18);
        dot(g,x,y,rad,rgb(col,.18+.48*rand()));
        dot(g,x+.1,y+.4,rad*.71,"rgba(6,28,40,.55)");
        dot(g,x-rad*.4,y-rad*.31,rad*.24,rgb("224,255,245",.53));
      }
    }
    // Interior edge light and diffraction.
    g.globalCompositeOperation="screen";
    for(let i=0;i<22;i++){
      boundary(g,R,1-i*.004);
      g.lineWidth=1.3;
      g.strokeStyle=rgb(color,.16*pow(1-i/22,3));
      g.stroke();
    }
    g.restore();
    for(let j=0;j<5;j++){
      boundary(g,R,1+(j-2)*.005);
      g.lineWidth=[.75,1.1,1.3,.7,.62][j];
      g.strokeStyle=rgb(color,[.45,.33,.76,.38,.47][j]);g.stroke();
    }
    for(let j=0;j<2250;j++){
      const a=rand()*TAU, light=.4+.35*cos(a+2)+.1*sin(9*a)+.15*sin(16*a);
      const r=R(a)+density()*2.2;
      const x=cos(a)*r, y=sin(a)*r;
      const shade=rand()>.35?color:"218,252,243";
      if(j%10===0)glow(g,x,y,4+rand()*9,shade,light*.34);
      dot(g,x,y,.21+.9*rand()**2,rgb(shade,(.18+rand()*.74)*light));
      if(!nuclear&&j%7===0) {
        const d=2+rand()*6;
        g.beginPath();g.moveTo(x,y);g.lineTo(x+d*cos(a+.1),y+d*sin(a+.1));
        g.lineWidth=.4+rand()*.78;g.strokeStyle=rgb(color,light*.44);g.stroke();
      }
    }
    return surface;
  }
  function makeCell(x,y,r,depth,seed,color){
    const membrane=texture(depth===0?876:436,false,seed,color);
    const nucleus=texture(depth===0?420:196,true,seed+1231,color);
    const granules=[];
    for(let k=0;k<(depth===0?680:93);k++){
      const z=rand()*2-1,r3=.21+.73*Math.cbrt(rand()),a=TAU*rand();
      const q=r3*sqrt(1-z*z);
      granules.push([q*cos(a),q*sin(a),z*r3,rand(),rand()>.84?"255,194,143":color]);
    }
    return {x,y,r,depth,seed,membrane,nucleus,granules,color};
  }
  const teal="102,222,213",blue="106,184,227";
  const main=makeCell(.73,.455,1,0,43,teal);
  const second=makeCell(.93,.78,.46,1,71,blue);
  const third=makeCell(.521,.22,.34,1,106,teal);
  const distant=makeCell(.98,.08,.62,2,19,teal);
  function build(){
    const box=section.getBoundingClientRect();w=Math.round(box.width);h=Math.round(box.height);
    if(!w||!h)return;
    small=w<840;
    scale=min(devicePixelRatio||1,1.75,2400/w);
    canvas.width=w*scale;canvas.height=h*scale;
    ctx.setTransform(scale,0,0,scale,0,0);
    cells=[distant,third,second,main];
    field=document.createElement("canvas");field.width=canvas.width;field.height=canvas.height;
    const g=field.getContext("2d");
    g.scale(scale,scale);g.fillStyle="#061522";g.fillRect(0,0,w,h);
    const cx=w*(small?.55:.75),cy=h*(small?.74:.43);
    glow(g,cx,cy,min(w,h)*1.19,"24,104,129",.48);
    glow(g,w*.38,h*.7,w*.59,"36,51,100",.32);
    state=44;
    for(let j=0;j<6300;j++){
      const x=w*rand(),y=h*rand();
      if(j<70)glow(g,x,y,6+rand()*25,teal,rand()*.065);
      dot(g,x,y,.14+.7*rand(),rgb("180,217,231",.01+rand()**3*.16));
    }
    draw();
  }
  function paint(cell,i){
    const {depth,seed,membrane,nucleus,granules,color}=cell;
    const R=min(h*(small?.168:.302),w*(small?.302:.145),244);
    const u=t*.25+seed;
    let x=w*cell.x, y=h*cell.y;
    if(small){
      x=w*[.91,.11,.95,.515][i];
      y=h-R*[2.12,1.56,.45,1.31][i]-22;
    }
    const r=R*cell.r, outer=r*1.29;
    x+=R*(.048*sin(u)+.029*sin(.57*u+2));
    y+=R*(.043*cos(.76*u)+.025*cos(1.26*u));
    ctx.save();ctx.translate(x,y);
    ctx.globalAlpha=[.24,.65,.76,1][i];
    ctx.rotate(.07*sin(.78*u)+.025*t);
    if(depth>0)ctx.filter="blur("+(i===0?4.2:1.05)+"px)";
    ctx.drawImage(membrane,-outer,-outer,outer*2,outer*2);
    ctx.filter="none";
    const a=t*.076+.27*sin(u), sa=sin(a),ca=cos(a);
    const nx=r*(-.096+.047*sin(.63*u)),ny=r*(.034+.045*cos(.54*u));
    const rad=outer*(.445+.024*sin(seed));
    ctx.save();
    ctx.translate(nx,ny);ctx.rotate(-.18+.14*sin(u*.63));
    if(depth>0)ctx.filter="blur("+(i===0?3:1)+"px)";
    ctx.drawImage(nucleus,-rad*1.08,-rad*.93,rad*2.16,rad*1.86);
    ctx.restore();
    if(depth!==2) {
      for(const p of granules){
        const z=p[2]*ca-p[0]*sa;
        const dx=(p[0]*ca+p[2]*sa)*r,dy=p[1]*r+.012*r*sin(2*u+13*p[3]);
        if((dx-nx)**2+(dy-ny)**2 < (.47*r)**2&&z<.32)continue;
        const light=.65+.3*sin(1.75*t+81*p[3]);
        const size=max(.32,r*.007*(.33+p[3]))*(.83+.44*z);
        dot(ctx,dx,dy,size,rgb(p[4],light*(.44+.29*z)));
      }
      // Bright motile vesicles at the cortex.
      for(let j=0;j<28;j++){
        const b=j*2.39+t*(.014+.035*sin(23*j));
        const radius=r*(.69+.168*cos(19*j+t*.21));
        const vx=radius*cos(b),vy=radius*sin(b);
        const q=.62+.35*sin(t+j*37);
        glow(ctx,vx,vy,r*.044,color,q*.41);
        dot(ctx,vx,vy,.008*r,rgb("203,255,242",q));
      }
    }
    ctx.restore();
  }
  function draw(){
    if(!field)return;
    ctx.drawImage(field,0,0,w,h);
    for(let j=0;j<62;j++){
      const x=(w*(j*.618%1)+8*sin(t*.23+j*8)),y=h*(j*.217%1)+12*cos(t*.19+j);
      glow(ctx,x,y,3+(j%5),teal,.11+.09*sin(j*53+t*.4));
    }
    cells.forEach(paint);
  }
  function animate(now){
    frame=0;
    if(!playing||!visible||document.hidden)return;
    if(!last||now-last>=1000/30-1) {
      if(last)t+=min(.08,(now-last)/1000);
      last=now;draw();
    }
    frame=requestAnimationFrame(animate);
  }
  function sync(){
    if(frame)cancelAnimationFrame(frame);
    frame=last=0;
    button.setAttribute("aria-label",playing?"Pause cell animation":"Play cell animation");
    button.title=button.getAttribute("aria-label");
    button.textContent=playing?"Ⅱ":"▶";
    if(playing&&visible&&!document.hidden)frame=requestAnimationFrame(animate);
  }
  button.addEventListener("click",()=>{playing=!playing;sync()});
  reduce.addEventListener("change",()=>{playing=!reduce.matches;sync()});
  document.addEventListener("visibilitychange",sync);
  new IntersectionObserver(entries=>{visible=entries[0].isIntersecting;sync()}).observe(section);
  new ResizeObserver(build).observe(section);
  build(); sync();
})();
