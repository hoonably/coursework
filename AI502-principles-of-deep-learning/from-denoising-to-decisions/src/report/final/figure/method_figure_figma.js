// Rebuild the editable main figure in its original Figma document using the Plugin API.
// The three future frames are separate draws at the same horizon, all for one proposal.
// The calibration plots use schematic coordinates independent of experiment outputs.
const data = /* FIGURE_DATA */ null;
if (!data) throw Error("Run prepare_method_figure.py to embed the equation outlines.");
const source = await figma.getNodeByIdAsync("74:2");
if (!source || source.type !== "FRAME" || source.parent?.type !== "PAGE") throw Error("Original figure with the four image fills is required.");
const page = source.parent;
await figma.setCurrentPageAsync(page);
const title = "From Denoising to Decisions — RoboCasa motion-guided schedule search";
if (page.children.some(n => n.name === title)) throw Error("A figure with this name exists. Rename the existing version before rebuilding.");
const imgs = [];
for (const name of ["RoboCasa observation", ...[1, 2, 3].map(i => "RoboCasa predicted future " + i)]) {
  const matches = source.findAll(c => c.name === name);
  const n = matches[0];
  if (matches.length !== 1 || !n || !Array.isArray(n.fills) || !n.fills.some(p => p.type === "IMAGE"))
    throw Error("Expected one image layer: " + name);
  imgs.push(n.fills);
}
const available=await figma.listAvailableFontsAsync();
for(const style of ["Regular","SemiBold","Bold"])if(!available.some(f=>f.fontName.family==="Source Sans 3"&&f.fontName.style===style))throw Error("Unavailable font "+style);
const font = style => ({family:"Source Sans 3",style});
for (const style of ["Regular","SemiBold","Bold"]) await figma.loadFontAsync(font(style));
const C = {ink:"#1F2E3D", muted:"#475A69", faint:"#BDCBD0", rule:"#CAD4D8", pale:"#F1F4F4",white:"#FFFFFF",
           action:"#355F85", actionLight:"#EAF1F7", future:"#21746B",futureLight:"#E9F4EF",
           plannerPanel:"#F1F6F9",plannerEdge:"#CFDDE7",recordPanel:"#F7F4EE",recordEdge:"#E0D8C8",
           calibrationPanel:"#F7F8FA",schedulePanel:"#EFF6F2",panelEdge:"#CAD5DF",
           value:"#A24D2F",valueLight:"#FCF0E8", given:"#536675",green:"#1F685E",ochre:"#97603D"};
const rgb=s=>({r:parseInt(s.slice(1,3),16)/255,g:parseInt(s.slice(3,5),16)/255,b:parseInt(s.slice(5,7),16)/255});
const p=s=>[{type:"SOLID",color:rgb(s)}];
function frame(parent,name,x,y,w,h,color) {
  const n=figma.createFrame();n.name=name;parent.appendChild(n);n.resize(w,h);n.x=x;n.y=y;n.fills=color?p(color):[];n.clipsContent=false;return n;
}
function rect(parent,name,x,y,w,h,fill,stroke,radius=0,weight=1) {
  const n=figma.createRectangle();n.name=name;parent.appendChild(n);n.resize(w,h);n.x=x;n.y=y;
  n.fills=fill?p(fill):[];if(stroke) {n.strokes=p(stroke);n.strokeWeight=weight}n.cornerRadius=radius;return n;
}
function text(parent,s,x,y,size=18,style="Regular",color=C.ink) {
  const n=figma.createText();parent.appendChild(n);n.fontName=font(style);n.fontSize=size;n.lineHeight={unit:"PIXELS",value:size*1.13};
  n.characters=s;n.name=s;n.fills=p(color);n.x=x;n.y=y;return n;
}
function right(parent,value,x,y,size,style,color){
  const n=text(parent,value,0,y,size,style,color);n.x=x-n.width;return n;
}
function center(parent,s,cx,y,size=18,style="Regular",color=C.ink) {
  const n=text(parent,s,0,y,size,style,color);n.x=cx-n.width/2;return n;
}
function vec(parent,name,x,y,w,h,body) {
  const n=figma.createNodeFromSvg('<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'" viewBox="0 0 '+w+' '+h+'">'+body+'</svg>');
  parent.appendChild(n);n.name=name;n.x=x;n.y=y;n.clipsContent=false;return n;
}
// The layer name retains the TeX expression. All glyphs share the report's STIX math style.
function equation(parent,key,x,y) {
  const e=data.equations[key];
  const group=frame(parent,e.tex,x,y,e.width,e.height);
  if(e.path)vec(group,"Math outlines",0,0,e.width,e.height,'<path fill="'+C.ink+'" d="'+e.path+'"/>');
  return group;
}
function line(parent,name,x,y,w,h,color=C.rule){return rect(parent,name,x,y,w,h,color);}
function arrow(parent,x,y,w=23){return vec(parent,"Data flow",x,y,w,14,'<path d="M1 7H'+(w-3)+'m-5-4 5 4-5 4" fill="none" stroke="'+C.muted+'" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>');}
function dot(parent,name,x,y,r,color,stroke,weight=1.4) {
  const n=figma.createEllipse();parent.appendChild(n);n.name=name;n.resize(2*r,2*r);n.x=x-r;n.y=y-r;n.fills=color?p(color):[];
  if(stroke){n.strokes=p(stroke);n.strokeWeight=weight}return n;
}
function flow(parent,name,x,y,gap) {
  const n=figma.createAutoLayout();parent.appendChild(n);n.name=name;n.layoutMode="HORIZONTAL";n.primaryAxisSizingMode="AUTO";n.counterAxisSizingMode="AUTO";n.counterAxisAlignItems="CENTER";n.itemSpacing=gap;n.fills=[];n.x=x;n.y=y;return n;
}
function pic(parent,i,x,y,w,h) {
  const n=rect(parent,i?"RoboCasa predicted future "+i:"RoboCasa observation",x,y,w,h,C.pale,C.rule,3);
  n.fills=imgs[i];return n;
}
function heading(parent,letter,s,x,y) {
  const row=flow(parent,"Panel "+letter+" heading",x,y,8);
  text(row,"("+letter+")",0,0,23,"SemiBold",C.muted);
  text(row,s,0,0,24,"Bold");
  return row;
}
function bracket(parent,s,x,y,w,color) {
  line(parent,s+" bracket",x,y+11,w,1.2,color);
  line(parent,"Bracket start",x,y+11,1.2,7,color);line(parent,"Bracket end",x+w-1,y+11,1.2,7,color);
  const n=center(parent,s,x+w/2,y,16,"SemiBold",color);
  const bg=rect(parent,"Checkpoint label knockout",n.x-6,y,n.width+12,20,C.plannerPanel);
  parent.insertChild(parent.children.indexOf(n),bg);
}
// O, A, F and V are semantic groups, not single model tokens. Only the target
// group is read out from each generated sequence and used downstream.
const stages = [
  {key:"A", x:184, target:1, color:C.action, tint:C.actionLight, roles:["condition","target","free","free"]},
  {key:"F", x:385, target:2, color:C.future, tint:C.futureLight, roles:["condition","condition","target","free"]},
  {key:"V", x:698, target:3, color:C.value, tint:C.valueLight, roles:["condition","condition","condition","target"]}
];
const slotColors = [C.given,C.action,C.future,C.value];
function latentRow(parent,stage,y,readout){
  const row=flow(parent,(readout?"Readout":"Input")+" latent sequence · "+stage.key,stage.x,y,3);
  ["O","A","F","V"].forEach((key,j)=>{
    const role=stage.roles[j];
    const colored=role==="condition" || (role==="target" && readout);
    const target=role==="target"&&!readout;
    const cell=frame(row,key+" · "+(role==="target"&&readout?"readout":role),0,0,29,23,
      colored?slotColors[j]:target?C.white:"#E4EBEF");
    cell.cornerRadius=2;
    if(target){cell.strokes=p(stage.color);cell.strokeWeight=1.6;cell.dashPattern=[3,2];}
    center(cell,key,14.5,1,16,colored||target?"Bold":"Regular",
      colored?C.white:target?stage.color:"#83929B");
  });
}
function denoiseStage(parent,stage){
  latentRow(parent,stage,110,false);
  latentRow(parent,stage,164,true);
  const cx=stage.x+stage.target*32+14.5;
  vec(parent,"EDM schedule applied to "+stage.key,cx-5,135,10,26,
    '<path d="M5 0V23m-4-5 4 5 4-5" fill="none" stroke="'+stage.color+'" stroke-width="1.7" stroke-linejoin="round"/>');
  const label=text(parent,"EDM · S",cx+9,137,15,"SemiBold",stage.color);
  text(parent,stage.key,label.x+label.width,144,11,"SemiBold",stage.color);
}
function carryToCondition(parent,name,x0,xTurn,xEnd,color){
  const w=xEnd-x0+10;
  const d='M1 55V63H'+(xTurn-x0+1)+'V15H'+(xEnd-x0+1)+'V3m-4 5 4-5 4 5';
  vec(parent,name,x0-1,133,w,66,'<path d="'+d+'" fill="none" stroke="'+color+'" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>');
}
function handoff(parent,name,x0,xTurn,xEnd,yEnd,color) {
  const top=yEnd-5,w=xEnd-x0+2,h=199-top;
  const d='M1 '+(188-top)+'V'+(196-top)+'H'+(xTurn-x0)+'V5H'+(xEnd-x0-1)+'m-5-4 5 4-5 4';
  vec(parent,name,x0-1,top,w,h,'<path d="'+d+'" fill="none" stroke="'+color+'" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round"/>');
}
const art=frame(page,title,Math.max(...page.children.map(n=>n.x+n.width))+100,source.y,1188,798,C.white);
art.exportSettings=[{format:"PDF"},{format:"SVG",svgOutlineText:true},{format:"PNG",constraint:{type:"SCALE",value:2}}];
const a=frame(art,"(a) Best-of-N computation graph",30,26,1126,302);
rect(a,"Planner panel background",-13,-9,1154,312,C.plannerPanel,C.plannerEdge,11,1.25);
rect(a,"Recorded input background",-7,49,155,245,C.recordPanel,C.recordEdge,7,1.25);
rect(a,"Action selection background",893,49,229,245,C.schedulePanel,"#CDDCD5",7,1.25);
heading(a,"a","Best-of-N action selection",3,0);
const model=text(a,"Frozen Cosmos Policy · Full-sequence denoising",0,5,17,"SemiBold",C.muted);model.x=1117-model.width;
line(a,"Header rule",3,40,1114,1.6,C.ink);
bracket(a,"Shared policy checkpoint",181,83,689,C.given);
text(a,"Record once",4,58,21,"Bold");
text(a,"Action",184,55,23,"Bold",C.action);
text(a,"Future",385,55,23,"Bold",C.future);
text(a,"Value",698,55,23,"Bold",C.value);
text(a,"Select action",906,58,22,"Bold");
pic(a,0,3,99,137,91);
text(a,"RoboCasa example",3,201,16,"SemiBold",C.muted);
line(a,"Input divider",3,230,136,1,C.recordEdge);
text(a,"Observation O",3,244,17,"SemiBold");
text(a,"Paired noise ε",3,270,17,"Regular",C.muted);
const sequence=frame(a,"Latent sequence and conditional handoffs",0,0,1106,210);
arrow(sequence,147,115,29);
for(const stage of stages)denoiseStage(sequence,stage);
const ar=flow(a,"Four independent action proposals",184,221,4);
for(let i=1;i<=4;i++){
  const n=frame(ar,"Action proposal "+i,0,0,32,29,i===4?C.action:C.actionLight);
  n.cornerRadius=3;center(n,"A"+i,16,4,16,"SemiBold",i===4?C.white:C.action);
}
text(a,"A4 shown",184,268,17,"SemiBold");
carryToCondition(sequence,"Reuse generated action to condition future prediction",230.5,360,431.5,C.action);
for(let i=1;i<=3;i++)pic(a,i,385+(i-1)*89,207,85,54);
text(a,"Same action and horizon",385,268,17,"SemiBold");
carryToCondition(sequence,"Reuse generated future to condition value prediction",463.5,672,776.5,C.future);
// Expand the fifteen draws for the illustrated proposal, grouped by their conditioning future.
for(let i=0;i<3;i++){
  const name="F"+(i+1);
  const badge=frame(a,"Future "+(i+1)+" image label",387+i*89,209,22,16,"#F6FAF8");
  badge.cornerRadius=2;
  text(badge,name,3,-1,14,"SemiBold","#215952");
  const draws=frame(a,name+" score draws",698,206+i*19,148,17);
  text(draws,name,0,0,14,"SemiBold","#215952");
  for(let j=0;j<5;j++)dot(draws,"Value draw "+(j+1),30+j*22,8,4,"#E4A88B",C.value,1);
}
text(a,"Five scores per future",698,268,17,"SemiBold");
handoff(sequence,"Read out each value as a scalar",808.5,880,900,133,C.value);
equation(a,"score",906,119);
line(a,"Aggregate then rank",906,168,202,1,C.faint);
equation(a,"winner",906,192);
text(a,"Highest-scoring action",906,246,17,"SemiBold",C.green);
const b=frame(art,"(b) Offline calibration, from a single replay to a fixed budget",30,357,754,415);
rect(b,"Calibration panel background",-13,-12,769,436,C.calibrationPanel,C.panelEdge,11,1.25);
heading(b,"b","Motion-guided schedule search",3,0);
right(b,"Action proposal pairs  ·  Future/Value winning paths",736,8,16,"SemiBold",C.muted);
line(b,"Header rule",3,40,735,1.4,C.ink);
line(b,"Paired paths to placements",365,55,1,353,C.rule);

const gap=frame(b,"Compare a paired motion with its reference",3,55,345,358);
const placement=frame(b,"Choose call placements and budget",390,55,344,358);
text(gap,"Measure path deviation",0,0,21,"Bold");
equation(gap,"gap",0,36);

function dashed(parent,name,x,y,width,color) {
  return vec(parent,name,x,y-1.5,width,3,'<path d="M0 1.5H'+width+'" fill="none" stroke="'+color+'" stroke-width="1.5" stroke-dasharray="5 4"/>');
}
function verticalAxisLabel(parent,value,baseline) {
  const label=text(parent,value,0,0,14,"Regular",C.muted);
  const mid=Math.max((4+baseline)/2,label.width/2-4);
  label.relativeTransform=[[0,1,2],[-1,0,mid+label.width/2]];
}
const pathPair=frame(gap,"Matched points on the reference and replay paths",0,90,345,84);
const matchedPoints=[[67,46.2,62.2],[119,31.1,43.7],[175,35.3,46.2],[222,12.6,27.7]];
for(const [x,refY,replayY] of matchedPoints){
  vec(pathPair,"Distance at a matched timestep",x-1,refY,3,replayY-refY,
    '<path d="M1.5 0V'+(replayY-refY)+'" fill="none" stroke="'+C.given+'" stroke-width="1.2" stroke-dasharray="2.5 2.5"/>');
}
vec(pathPair,"Reference path",0,0,226,84,
  '<path d="M25 71.4C42 70.6 52 58.8 67 46.2S101 26 119 31.1S153 42.8 175 35.3S205 13.4 222 12.6" fill="none" stroke="'+C.given+'" stroke-width="1.9" stroke-linecap="round"/>');
vec(pathPair,"Replay path",0,0,226,84,
  '<path d="M25 71.4C40 75.6 55 70.6 67 62.2S101 38.6 119 43.7S154 55.4 175 46.2S203 31.9 222 27.7" fill="none" stroke="'+C.action+'" stroke-width="2.2" stroke-linecap="round"/>');
dot(pathPair,"Shared starting point",25,71.4,3.4,C.given);
for(const [x,refY,replayY] of matchedPoints){
  dot(pathPair,"Reference point",x,refY,3.2,C.white,C.given,1.35);
  dot(pathPair,"Replay point",x,replayY,3.2,C.action);
}
text(pathPair,"Reference path",236,3,16,"SemiBold",C.given);
text(pathPair,"Replay path",236,21,16,"SemiBold",C.action);

text(gap,"Set reference tolerance",0,188,21,"Bold");
equation(gap,"tolerance",0,215);
const chart=frame(gap,"Schematic comparison to a reference path",0,246,345,110);
const gapBaseline=86;
line(chart,"Mean path gap y-axis",23,4,1,gapBaseline-4,C.given);
line(chart,"Replay schedule x-axis",23,gapBaseline,180,1,C.given);
verticalAxisLabel(chart,"Mean gap (mm)",gapBaseline);
for(const [i,[label,y,color]] of [["s₁",20,C.ochre],["s₂",55,C.action],["s₃",65,C.action]].entries()){
  const x=58+i*61;
  rect(chart,"Illustrative gap for "+label,x-12,y,24,gapBaseline-y,color,undefined,1.5);
  center(chart,label,x,gapBaseline+5,16,"SemiBold",C.muted);
}
dashed(chart,"Motion tolerance",23,43,180,C.ink);
text(chart,"Tolerance",218,33,16,"SemiBold",C.ink);
text(chart,"Replay schedule",218,gapBaseline+5,15,"Regular",C.muted);

text(placement,"Placements at fixed B",0,0,21,"Bold",C.ink);
equation(placement,"placement",0,36);
const positionChart=frame(placement,"Schematic exceedance at a fixed budget",0,90,344,91);
const positionBaseline=69;
line(positionChart,"Placement exceedance y-axis",24,4,1,positionBaseline-4,C.given);
line(positionChart,"Candidate schedule x-axis",24,positionBaseline,184,1,C.given);
verticalAxisLabel(positionChart,"Exceedance (%)",positionBaseline);
const positionPoints=[
  ["s₁",42,25],["s₂",80,33],["s₃",118,47],["s₄",156,31],["s₅",194,17]
];
for(const [label,x,y] of positionPoints){
  const chosen=label==="s₃";
  line(positionChart,"Illustrative exceedance for "+label,x-1,y,2,positionBaseline-y,"#A5BBCB");
  dot(positionChart,"Placement "+label,x,y,chosen?5:3.4,chosen?C.white:C.action,C.action,chosen?2:1);
  center(positionChart,label,x,positionBaseline+5,15,"Regular",C.muted);
  if(chosen)center(positionChart,"Best placement",x,3,14,"SemiBold",C.action);
}
text(positionChart,"Candidate schedule",218,positionBaseline+5,15,"Regular",C.muted);

text(placement,"Best per budget",0,188,21,"Bold",C.ink);
equation(placement,"stop",0,218);
const budgetChart=frame(placement,"Schematic search across call budgets",0,246,344,105);
const budgetBaseline=83;
line(budgetChart,"Budget exceedance y-axis",24,4,1,budgetBaseline-4,C.given);
line(budgetChart,"Call budget x-axis",24,budgetBaseline,220,1,C.given);
verticalAxisLabel(budgetChart,"Exceedance (%)",budgetBaseline);
dashed(budgetChart,"Exceedance limit",24,47,220,C.muted);
text(budgetChart,"Limit α",254,38,15,"Regular",C.muted);
const frontierPoints=[[44,10],[82,23],[120,37],[158,56],[196,59],[234,61]];
vec(budgetChart,"Illustrative best exceedance",0,0,246,budgetBaseline+4,'<polyline points="'+frontierPoints.map(q=>q.join(",")).join(" ")+'" fill="none" stroke="'+C.action+'" stroke-width="2.15"/>');
for(const [i,[x,y]] of frontierPoints.entries()){
  const chosen=i===3;
  dot(budgetChart,"Illustrative budget "+(i+1),x,y,chosen?5:3.4,
    chosen?C.white:C.action,C.action,chosen?2:1);
  if(chosen)center(budgetChart,"B*",x,budgetBaseline+5,15,"SemiBold",C.action);
}
text(budgetChart,"Call budget",254,budgetBaseline+5,15,"Regular",C.muted);

const c=frame(art,"(c) Freeze schedules",815,357,341,415);
rect(c,"Schedule panel background",-13,-12,369,436,C.schedulePanel,C.panelEdge,11,1.25);
heading(c,"c","Freeze schedules",3,0);
const scheduleLegend=flow(c,"Call-grid key",0,8,4);
dot(scheduleLegend,"Kept calls",0,0,4,C.muted);
text(scheduleLegend,"Kept",0,0,15,"SemiBold",C.muted);
dot(scheduleLegend,"Skipped calls",0,0,4,C.white,C.muted,1.2);
text(scheduleLegend,"Skipped",0,0,15,"Regular",C.muted);
scheduleLegend.x=341-scheduleLegend.width;
line(c,"Header rule",3,40,338,1.4,C.ink);

const scheduleRows=[
  {key:"Action", color:C.action, counts:[5], positions:[[1,3,5]],
   scope:"One action proposal"},
  {key:"Future", color:C.future, counts:[1,3,5], positions:[[1],[1,3],[1,5]],
   scope:"Three draws per action"},
  {key:"Value", color:C.value, counts:[1,1,3,4,5], positions:[[1],[1],[1,3],[1],[1,4]],
   scope:"Five draws per future"}
];
for(const [i,row] of scheduleRows.entries()){
  const y=55+i*122;
  const box=frame(c,row.key+" call grid",3,y,338,111);
  text(box,row.key,0,0,21,"Bold",row.color);
  text(box,"Full",0,33,16,"Regular",C.muted);
  text(box,"Kept",0,61,16,"SemiBold",C.muted);
  let x=56;
  const spacing=i===0?31:15;
  for(const [draw,n] of row.counts.entries()){
    if(n>1)for(const rowY of [42,70])line(box,"Noise grid within one draw",x,rowY,(n-1)*spacing,1.2,C.faint);
    for(let j=0;j<n;j++){
      dot(box,row.key+" reference call "+(j+1),x,42,3.5,"#82929B");
      const kept=row.positions[draw].includes(j+1);
      dot(box,row.key+" selected grid position "+(j+1),x,70,4.8,kept?row.color:C.white,kept?row.color:"#90A3A3",1.35);
      x+=spacing;
    }
    x+=10;
  }
  text(box,row.scope,56,91,16,"Regular",C.muted);
  if(i<scheduleRows.length-1)line(c,"Stage separator",3,y+114,338,1,"#CDDCD5");
}

return {frameId:art.id,createdNodeIds:[art.id,...art.findAll().map(n=>n.id)],pageId:page.id,panels:art.children.filter(n=>n.type==="FRAME").map(n=>[n.id,n.name]),size:[art.width,art.height]};
