'use strict';
const {Server}=require('@modelcontextprotocol/sdk/server/index.js');
const {StdioServerTransport}=require('@modelcontextprotocol/sdk/server/stdio.js');
const {Client}=require('@modelcontextprotocol/sdk/client/index.js');
const {StdioClientTransport}=require('@modelcontextprotocol/sdk/client/stdio.js');
const {ListToolsRequestSchema,CallToolRequestSchema,ToolListChangedNotificationSchema}=require('@modelcontextprotocol/sdk/types.js');
const {createHash,randomUUID}=require('node:crypto');
const fs=require('node:fs');
const os=require('node:os');
const path=require('node:path');
const Ajv=require('ajv');
const ajv=new Ajv({strict:false,ownProperties:true,validateFormats:false,logger:false});
const modern=new (require('ajv/dist/2020'))({strict:false,ownProperties:true,validateFormats:false,logger:false});
const key=process.argv[2];
const upstreamsPath=process.env.MCP_PROXY_UPSTREAMS_FILE||path.join(__dirname,'upstreams.json');
const upstreamsObj=JSON.parse(fs.readFileSync(upstreamsPath,'utf8'));
const cfg=upstreamsObj&&upstreamsObj.mcpServers&&Object.hasOwn(upstreamsObj.mcpServers,key)?upstreamsObj.mcpServers[key]:null;
if(!cfg) throw Error('Invalid upstream');

// PX-001: minimal allowlisted env builder so API keys never leak to unrelated MCP children
const MIN_CHILD_ENV_KEYS=new Set([
  'PATH','PATHEXT','SYSTEMROOT','SYSTEMDRIVE','WINDIR','COMSPEC','TEMP','TMP',
  'USERPROFILE','HOME','HOMEDRIVE','HOMEPATH','LOCALAPPDATA','APPDATA',
  'PROGRAMDATA','PROGRAMFILES','PROGRAMFILES(X86)','COMMONPROGRAMFILES','COMMONPROGRAMFILES(X86)',
  'NUMBER_OF_PROCESSORS','PROCESSOR_ARCHITECTURE','OS','LANG','LC_ALL','PYTHONIOENCODING','PYTHONUTF8','NODE_ENV'
]);
function buildChildEnv(u,ucfg){
  const env={};
  for(const [k,v] of Object.entries(process.env)){
    if(v!==undefined&&MIN_CHILD_ENV_KEYS.has(k.toUpperCase())) env[k]=v;
  }
  if(ucfg&&ucfg.env&&typeof ucfg.env==='object') Object.assign(env,ucfg.env);
  if(u==='brave-search'){
    const bk=process.env.BRAVE_API_KEY||process.env.BRAVE_SEARCH_API_KEY||env.BRAVE_API_KEY||'';
    if(bk) env.BRAVE_API_KEY=bk;
  }
  return env;
}

// Durable spill store for full upstream results before 6K pagination slices them.
const ARTIFACT_DIR=process.env.MCP_PROXY_ARTIFACT_DIR||path.join(process.env.LOCALAPPDATA||os.homedir(),'llama-cpp-agent','proxy-artifacts');
const MAX_STORE_BYTES=Math.max(1024*1024,Number.parseInt(process.env.MCP_PROXY_MAX_BYTES||String(128*1024*1024),10)||128*1024*1024);
const MAX_SINGLE_BYTES=10*1024*1024;
const MAX_LIST_PAGES=50;

const SECRET_RULES=[
  {rx:/-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----/g,rep:'[REDACTED_PRIVATE_KEY]'},
  {rx:/\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}/gi,rep:'[REDACTED_AUTH_HEADER]'},
  {rx:/\bsk-[A-Za-z0-9_-]{16,}/g,rep:'[REDACTED_API_KEY]'},
  {rx:/\bBSA[A-Za-z0-9_-]{16,}/g,rep:'[REDACTED_BRAVE_KEY]'},
  {rx:/\b(?:gh[psor]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,})/g,rep:'[REDACTED_GH_TOKEN]'},
  {rx:/\bhf_[A-Za-z0-9]{20,}/g,rep:'[REDACTED_HF_TOKEN]'},
  {rx:/\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}/g,rep:'[REDACTED_JWT]'},
  {rx:/\bAKIA[0-9A-Z]{16}\b/g,rep:'[REDACTED_AWS_KEY]'},
  {rx:/\b(set-cookie|cookie)(["']?\s*[:=]\s*["']?)([^\r\n"']{4,})/gi,rep:'$1$2[REDACTED]'},
  {rx:/([A-Za-z0-9_.-]*(?:api[_-]?key|secret|password|access[_-]?token|auth[_-]?token|client[_-]?secret))(["']?\s*[:=]\s*["']?)([^\s"',;]{6,})(["']?)/gi,rep:'$1$2[REDACTED]$4'}
];
function redactProxyText(text){
  if(typeof text!=='string'||!text)return text;
  let out=text;
  for(const rule of SECRET_RULES){
    if(rule.rep.includes('$4')){
      out=out.replace(rule.rx,(_,k,eq,__,q)=>`${k}${eq}[REDACTED]${q}`);
    }else if(rule.rep.includes('$1')){
      out=out.replace(rule.rx,(_,k,eq)=>`${k}${eq}[REDACTED]`);
    }else{
      out=out.replace(rule.rx,rule.rep);
    }
  }
  return out;
}
function ensureArtifactDir(){
  try{fs.mkdirSync(ARTIFACT_DIR,{recursive:true,mode:0o700});return true}catch{return false}
}
function enforceStoreQuota(incomingBytes){
  try{
    const entries=fs.readdirSync(ARTIFACT_DIR).filter(f=>f.startsWith('pxart_')&&f.endsWith('.txt'));
    const stats=[];
    let total=0;
    for(const f of entries){
      const full=path.join(ARTIFACT_DIR,f);
      try{const st=fs.lstatSync(full);if(!st.isFile()||st.isSymbolicLink())continue;total+=st.size;stats.push({file:f,full,size:st.size,mtime:st.mtimeMs})}catch{}
    }
    if(total+incomingBytes<=MAX_STORE_BYTES)return;
    stats.sort((a,b)=>a.mtime-b.mtime);
    for(const item of stats){
      if(total+incomingBytes<=MAX_STORE_BYTES)break;
      try{fs.unlinkSync(item.full);total-=item.size}catch{}
      const metaFull=item.full.replace(/\.txt$/,'.meta.json');
      try{if(fs.existsSync(metaFull))fs.unlinkSync(metaFull)}catch{}
    }
  }catch{}
}
function spillFullOutput(text,meta){
  if(!ensureArtifactDir())return null;
  let tmpPath=null,metaTmp=null;
  try{
    let buf=Buffer.from(text,'utf8');
    let capped=false;
    if(buf.byteLength>MAX_SINGLE_BYTES){
      let end=MAX_SINGLE_BYTES;
      while(end>0&&(buf[end]&0xc0)===0x80)end--;
      buf=buf.subarray(0,end);
      capped=true;
    }
    enforceStoreQuota(buf.byteLength);
    const id='pxart_'+randomUUID().replace(/-/g,'').slice(0,16);
    const dataPath=path.join(ARTIFACT_DIR,id+'.txt');
    tmpPath=dataPath+'.'+randomUUID().slice(0,8)+'.tmp';
    const metaPath=path.join(ARTIFACT_DIR,id+'.meta.json');
    metaTmp=metaPath+'.'+randomUUID().slice(0,8)+'.tmp';
    const lineCount=buf.toString('utf8').replace(/\r\n/g,'\n').split('\n').length;
    const sha256=createHash('sha256').update(buf).digest('hex');
    fs.writeFileSync(tmpPath,buf,{flag:'wx',mode:0o600});
    fs.renameSync(tmpPath,dataPath);
    tmpPath=null;
    const metaObj={
      id,
      key,
      upstream:meta?.upstream||key,
      toolName:meta?.toolName||'',
      byteSize:buf.byteLength,
      lineCount,
      capped,
      sha256,
      createdAt:new Date().toISOString()
    };
    fs.writeFileSync(metaTmp,JSON.stringify(metaObj),{encoding:'utf8',flag:'wx',mode:0o600});
    fs.renameSync(metaTmp,metaPath);
    metaTmp=null;
    return metaObj;
  }catch{
    if(tmpPath){try{fs.unlinkSync(tmpPath)}catch{}}
    if(metaTmp){try{fs.unlinkSync(metaTmp)}catch{}}
    return null;
  }
}

// One proxy key may front several upstream servers; their tools are merged and
// namespaced as "<upstream>:<tool>" so the model still sees only four tools.
const groups=cfg.upstreams||{[key]:cfg};
const names=Object.keys(groups);
const prefixed=names.length>1;
const info={name:'proxy-'+key,version:'1.2.0'};
const server=new Server(info,{capabilities:{tools:{}}});
const purposes={
 'brave-search':'Brave web, news, video, image and local searches',
 rea:'REA reverse engineering, binaries, decompilation and debugging',
 tor:'Anonymous web and .onion search plus page fetching over Tor: Ahmia index, DuckDuckGo via Tor Browser, Playwright JS rendering and plain SOCKS fetches'
};
const purpose=purposes[key]||key+' upstream tools';
const str={type:'string'}, name={...str,description:'Exact upstream name from search'};
function tool(name,description,properties,required){
  return {name,description,inputSchema:{type:'object',properties,required,additionalProperties:false}};
}
const tools=[
 tool('search','Find '+purpose+' tools by keywords. Returns names and summaries. Use * to browse.',{query:str,offset:{type:'integer',minimum:0}},['query']),
 tool('describe','Get input schema before executing a tool.',{name},['name']),
 tool('execute','Call one '+key+' tool with its input object. Check describe first. Ask before side effects.',{name,input:{type:'object',additionalProperties:true}},['name','input']),
 tool('page','Read the next page of a long result using its cursor. Never repeat the action for pagination.',{cursor:str},['cursor'])
];
const checks=new Map(tools.map(t=>[t.name,ajv.compile(t.inputSchema)]));
const clients=new Map();
let catalog, pending, generation=0;
const label=(u,t)=>prefixed?u+':'+t:t;
const validatorCache=new Map();
async function connectOne(u,ucfg){
  const c=new Client(info);
  const env=buildChildEnv(u,ucfg);
  const transport=new StdioClientTransport({command:ucfg.command,args:ucfg.args,env,cwd:ucfg.cwd||process.cwd(),stderr:'ignore'});
  c.onclose=()=>{if(clients.get(u)===c){clients.delete(u);catalog=null;validatorCache.clear();generation++}};
  c.setNotificationHandler(ToolListChangedNotificationSchema,()=>{catalog=null;validatorCache.clear();generation++});
  try{await c.connect(transport)}catch(e){await c.close().catch(()=>{});throw e}
  clients.set(u,c);
  return c;
}
async function load(){
  const version=generation, map=new Map();
  for(const u of names){
    const c=clients.get(u)||await connectOne(u,groups[u]);
    let cursor, pagesSeen=0;
    const seenCursors=new Set();
    do{
      if(++pagesSeen>MAX_LIST_PAGES)break;
      const page=await c.listTools({cursor});
      for(const t of page.tools)map.set(label(u,t.name),t);
      cursor=page.nextCursor;
      if(cursor){
        if(seenCursors.has(cursor))break;
        seenCursors.add(cursor);
      }
    }while(cursor);
  }
  if(version!==generation)throw Error('Catalog changed. Search again.');
  catalog=map;
  return map;
}
async function inventory(){
  if(catalog)return catalog;
  if(!pending)pending=load().finally(()=>pending=null);
  return pending;
}
function split(full){
  const i=full.indexOf(':');
  if(i>0&&groups[full.slice(0,i)])return [full.slice(0,i),full.slice(i+1)];
  return [names[0],full];
}
function search(map,query,offset=0){
  const words=query.toLowerCase().match(/[a-z0-9]+/g)||[];
  const rows=[];
  for(const [full,t] of map){
    const d=(t.description||'').replace(/\s+/g,' ').trim();
    let score=full===query.toLowerCase()?10000:0;
    for(const w of words)score+=full.toLowerCase().split(/[_:.]/).includes(w)?20:full.toLowerCase().includes(w)?8:d.toLowerCase().includes(w)?1:0;
    if(score||!words.length)rows.push({score,name:full,summary:d.slice(0,135)});
  }
  rows.sort((a,b)=>b.score-a.score);
  return JSON.stringify({total:rows.length,nextOffset:offset+8<rows.length?offset+8:undefined,tools:rows.slice(offset,offset+8).map(({name,summary})=>({name,summary}))});
}
const pages=new Map(), size=6000;
function result(text,isError=false,meta=null,spill=true){
  const safeText=redactProxyText(String(text??''));
  let outText=safeText;
  if(outText.length>size){
    const spilled=spill?spillFullOutput(outText,meta):null;
    let end=size;
    if(/[\uD800-\uDBFF]/.test(outText[end-1]))end--;
    const cursor=randomUUID();
    while(pages.size>=8)pages.delete(pages.keys().next().value);
    const timer=setTimeout(()=>pages.delete(cursor),300000);
    timer.unref();
    pages.set(cursor,{text:outText.slice(end,2000000),isError});
    const durableNote=spilled?`\n[Full output durably stored: proxy_artifact_id=${spilled.id} (${spilled.byteSize} bytes, ${spilled.lineCount} lines${spilled.capped?' ; capped at 10 MiB':''})]`:'';
    outText=outText.slice(0,end)+'\n[More via page cursor: '+cursor+(outText.length>2000000?' ; truncated at 2M chars':'')+']'+durableNote;
  }
  return {content:[{type:'text',text:outText}],isError};
}
server.setRequestHandler(ListToolsRequestSchema,async()=>({tools}));
server.setRequestHandler(CallToolRequestSchema,async(req,extra)=>{
 const {name,arguments:a={}}=req.params;
 try{
   if(!checks.get(name)?.(a))return result('Invalid proxy arguments',true,null,false);
   if(name==='page'){
     const p=pages.get(a.cursor);
     if(!p)return result('Unknown or expired cursor',true,null,false);
     pages.delete(a.cursor);
     return result(p.text,p.isError,null,false);
   }
   const map=await inventory();
   if(name==='search')return result(search(map,a.query,a.offset),false,null,false);
   const t=map.get(a.name);
   if(!t)return result('Unknown tool. Use search first.',true,null,false);
   if(name==='describe')return result(JSON.stringify({name:a.name,upstream:split(a.name)[0],tool:split(a.name)[1],description:t.description,inputSchema:t.inputSchema,annotations:t.annotations}),false,null,false);
   let check=validatorCache.get(a.name);
   if(!check){
     check=(t.inputSchema.$schema?.includes("2020")?modern:ajv).compile(t.inputSchema);
     validatorCache.set(a.name,check);
   }
   if(!check(a.input))return result(ajv.errorsText(check.errors),true,null,false);
   const [u,upstreamName]=split(a.name);
   const callOpts=key==='rea'?{signal:extra.signal,timeout:3600000,onprogress:()=>{},resetTimeoutOnProgress:true}:{signal:extra.signal,timeout:300000};
   const r=await clients.get(u).callTool({name:upstreamName,arguments:a.input},undefined,callOpts);
   const blocks=r.content||[];
   const text=blocks.filter(x=>x.type==='text').map(x=>x.text).join('\n')||JSON.stringify(r.structuredContent??'');
   const out=result(text,!!r.isError,{upstream:u,toolName:upstreamName},true);
   for(const b of blocks){
     if(b.type==='text')continue;
     if(b.resource&&typeof b.resource.text==='string'){
       out.content.push({...b,resource:{...b.resource,text:redactProxyText(b.resource.text)}});
     }else{
       out.content.push(b);
     }
   }
   return out;
 }catch(e){return result(String(e.message).slice(0,500),true,null,false)}
});
// The SDK does not notice that llama-server is gone: without this the proxy and its upstreams stay forever.
let ending=false;
async function end(){
  if(ending)return;
  ending=true;
  setTimeout(()=>process.exit(0),8000).unref();
  if(pending)await Promise.race([pending.catch(()=>{}),new Promise(r=>setTimeout(r,3000))]);
  await Promise.all([...clients.values()].map(c=>c.close().catch(()=>{})));
  process.exit(0);
}
server.onclose=end;
process.stdin.on('end',end);
process.stdin.on('close',end);
process.stdout.on('error',end);
server.connect(new StdioServerTransport()).catch(()=>process.exit(1));
