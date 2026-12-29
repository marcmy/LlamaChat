const {Client}=require('@modelcontextprotocol/sdk/client/index.js'),{StdioClientTransport}=require('@modelcontextprotocol/sdk/client/stdio.js');
const assert=require('assert/strict');
async function test(key,target,input,query){
 const c=new Client({name:'smoke',version:'1'});
 try{
 await c.connect(new StdioClientTransport({command:process.execPath,args:[require.resolve('./proxy.cjs'),key],env:{BRAVE_API_KEY:process.env.BRAVE_API_KEY||process.env.BRAVE_SEARCH_API_KEY||''}}));
 const call=async(name,args,bad=false)=>{
 let r=await c.callTool({name,arguments:args}),s=r.content[0].text;
 console.log(key,name,!!r.isError,s.length,s.slice(0,100));
 assert.equal(!!r.isError,bad);return s};
 assert.equal((await c.listTools()).tools.length,4);
 assert.equal(JSON.parse(await call('search',{query:'*'})).total,key==='rea'?288:9);
 assert(JSON.parse(await call('search',{query})).tools.some(t=>t.name===target));
 let s=await call('describe',{name:target});
 while(s.includes('[More via page cursor: ')){const [part,tail]=s.split('[More via page cursor: ');s=part.slice(0,-1)+await call('page',{cursor:tail.slice(0,36)})}
 assert.equal(JSON.parse(s).name,target);
 await call('execute',{name:'missing',input:{}},true);
 if(key!=='rea')await call('execute',{name:target,input:{}},true);
 let out=await call('execute',{name:target,input});
 if(key!=='rea')assert.match(out,/llama/i);
 }finally{await c.close()}
}
Promise.allSettled([test('rea','list_cutter_sessions',{},'cutter sessions'),test('brave-search','brave_web_search',{query:'llama.cpp github',count:1},'web search')]).then(rs=>{for(const r of rs)if(r.reason){console.error(r.reason.message.slice(0,200));process.exitCode=1}})
