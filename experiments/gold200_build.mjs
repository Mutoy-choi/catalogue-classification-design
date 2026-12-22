// Rebuild locally: copy this file into ignored experiments/local/gold200_build.mjs and run with node, passing experiments/local. Archive old blank workbooks/map under local/old first. Requires existing artifact-tool node_modules junction.
import fs from 'node:fs/promises';
import path from 'node:path';
import {Workbook, SpreadsheetFile, FileBlob} from '@oai/artifact-tool';
const local=path.resolve(process.argv[2]);
const read = async file => JSON.parse((await fs.readFile(path.join(local,file),'utf8')).replace(/^\uFEFF/,''));
const x=await read('gold200_stage3_inputs.private.json');
const out=await read('gold200_chat_codes.private.json');
const codes=out.codes;
if(x.rows.length!==200 || x.taxonomy.length!==11942 || Object.keys(codes).length!==200 || new Set(x.taxonomy).size!==11942) throw Error('wrong cohort');
const slots=['seller','C1v2','C3v2','Decision','Astra','Astra_rescue','Top1','Top2','Top3'];
const oldMap=await read('old/gold200_source_map.private.json');
const alt={}; const dist={};
const failOrAbstain = c => c===null?'failure':c==='no_candidate'||c==='insufficient'?'abstain':'ok';
let fail=0,abstain=0,pics=0;
const rows=x.rows.map(item=>{
  const {case:case_id,chat_case,idx,group,second,t5_seen,cands,pred}=item;
  if(!Object.hasOwn(codes,chat_case)) throw Error('case absent');
  const c=codes[chat_case];
  if(c!==null && !/^(c(0[1-9]|1[0-9]|20)|no_candidate|insufficient)$/.test(c)) throw Error('invalid response');
  const status=failOrAbstain(c);
  fail+=+(status==='failure');abstain+=+(status==='abstain');pics+=+Boolean(item.image);
  const choices={...pred,Astra:status==='ok'?cands[Number(c.slice(1))-1]:null,Astra_rescue:null,Top1:cands[0],Top2:cands[1],Top3:cands[2]};
  const paths=[...new Set(slots.map(k=>choices[k]).filter(Boolean))].sort();
  if(paths.length>5 || !oldMap[case_id] || paths.length!==oldMap[case_id].paths.length || !paths.every(p=>oldMap[case_id].paths.includes(p))) throw Error('prior choices differ');
  for(const path of cands.slice(3)) { if(paths.length===5) break; if(!paths.includes(path)) paths.push(path); }
  if(paths.length!==5 || !paths.every(p=>x.taxonomy.includes(p))) throw Error('five known paths required');
  let state=20261223+Number(case_id.slice(1))*2654435761;
  for(let j=paths.length-1;j>0;j--) {
    state=(Math.imul(state>>>0,1664525)+1013904223)>>>0;
    const k=Math.floor((state/4294967296)*(j+1));
    [paths[j],paths[k]]=[paths[k],paths[j]];
  }
  if(new Set(paths).size!==paths.length || !paths.length || paths.length>slots.length)throw Error('candidate contract');
  dist[paths.length]=(dist[paths.length]||0)+1;
  alt[case_id]={idx,group,chat_case,second,t5_seen,chat_code:c,chat_status:status,paths,
    source_to_option:Object.fromEntries(slots.map(k=>[k,choices[k]?paths.indexOf(choices[k])+1:null]))};
  return {case_id,title:item.title,description:item.description,image:item.image,paths,second};
});
const hdr=['사례 번호','상품명','상세 텍스트 전체','대표 이미지','선택지 전체 경로','가장 맞는 번호','같이 맞는 번호','목록에 없으면 직접 적기','판단 불가','확신 (높음/보통/낮음)','근거 메모'];
const style=(r)=>{r.format.columnWidth=26;r.format.rowHeight=31;r.format.fill='#E1ECF7';r.format.font.bold=true;r.format.font.color='#172E49';r.format.wrapText=true;r.format.verticalAlignment='center';r.format.horizontalAlignment='center';};
const lit = s => /^[=+@-]/.test(s)? "'"+s:s;
async function make(stem, items){
  const w=Workbook.create({defaultFont:'Helvetica Neue'});
  const s=w.worksheets.add('상품 판정'), lookup=w.worksheets.add('말단 분류표');
  const end=items.length+1;
  s.getRange('A1:K1').values=[hdr];
  s.getRange(`A2:K${end}`).values=items.map(v=>[v.case_id,lit(v.title),lit(v.description),v.image?null:'이미지 없음',
    v.paths.map((p,i)=>`${i+1}. ${p}`).join('\n'),null,null,null,null,null,null]);
  s.getRange(`A1:K${end}`).format.wrapText=true;
  s.getRange(`A2:K${end}`).format.verticalAlignment='top';
  style(s.getRange('A1:K1'));
  const widths=[12,33,67,28,70,13,15,26,14,17,34];
  for(let j=0;j<widths.length;j++)s.getRangeByIndexes(0,j,end,1).format.columnWidth=widths[j];
  s.getRange(`F2:K${end}`).format.fill='#F5F9FE';
  s.getRange(`I2:I${end}`).dataValidation={rule:{type:'list',values:['예','아니오']}};
  s.getRange(`J2:J${end}`).dataValidation={rule:{type:'list',values:['높음','보통','낮음']}};
  s.freezePanes.freezeRows(1);
  for(let i=0;i<items.length;i++){
    const r=items[i];
    let lines=Math.ceil(r.description.length/65)+r.description.split('\n').length-1;
    const height=Math.min(400,Math.max(110,12*lines,15*r.paths.length));
    s.getRange(`A${i+2}:K${i+2}`).format.rowHeight=height;
    if(!r.image)continue;
    const size=Math.min(1,165/r.image.width,118/r.image.height);
    const bytes=await fs.readFile(path.join(local,'gold200_assets_private',r.image.file));
    s.images.add({dataUrl:'data:image/jpeg;base64,'+bytes.toString('base64'),anchor:{from:{row:i+1,col:3,rowOffsetPx:4,colOffsetPx:4},extent:{widthPx:Math.max(1,Math.round(r.image.width*size)),heightPx:Math.max(1,Math.round(r.image.height*size))}}});
  }
  lookup.getRange('A1').values=[['말단 카테고리 전체 경로']];
  style(lookup.getRange('A1'));
  lookup.getRange('A1:A11943').format.columnWidth=105;
  lookup.getRange('A2:A11943').values=x.taxonomy.map(v=>[v]);
  lookup.freezePanes.freezeRows(1);
  const saved=path.join(local,stem+'.xlsx');
  await w.recalculate();
  const file=await SpreadsheetFile.exportXlsx(w);
  await file.save(saved);
  const v=await SpreadsheetFile.importXlsx(await FileBlob.load(saved));
  const row=v.worksheets.getItem('상품 판정');
  const leaves=v.worksheets.getItem('말단 분류표');
  if(row.getRange(`A${end}`).values[0][0]!==items.at(-1).case_id || JSON.stringify(row.getRange('A1:K1').values[0])!==JSON.stringify(hdr)
     ||leaves.getRange('A11943').values[0][0]!==x.taxonomy.at(-1))throw Error('reopen failed');
  const blank=row.getRange(`F2:K${end}`).values.flat();
  if(blank.some(v=>v!==null&&v!==''&&v!==undefined))throw Error('annotator entries not empty');
}
await make('gold200_author',rows);
await make('gold200_second',rows.filter(r=>r.second));
await fs.copyFile(path.join(local,'gold200_author.xlsx'),path.join(local,'gold200_claude.xlsx'));
await fs.writeFile(path.join(local,'gold200_source_map.private.json'),JSON.stringify(alt),{flag:'wx'});
console.log(JSON.stringify({rows:rows.length,second:rows.filter(x=>x.second).length,images:pics,options:dist,abstain,fail,matchedPrior:rows.filter(x=>alt[x.case_id].t5_seen).length}));
