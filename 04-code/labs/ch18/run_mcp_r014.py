"""Run actual stdio fixture; no model, network service, shell or real client data."""
import asyncio, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from shlh.agent.mcp_stdio import Client, RemoteError, VERSION, TOOL, MAX_FRAME

async def main():
    rows=[]
    async with Client() as c:
        rows.append({'case':'initialise','status':'negotiated','version':VERSION})
        rows.append({'case':'discovery','status':'reviewed_catalogue','digest':await c.discover()})
        for topic in ('retention','training'):
            rows.append({'case':topic,**await c.call(topic)})
        try: await c.call('not-allowed')
        except ValueError: rows.append({'case':'invalid topic','status':'denied_by_host'})
        try: await c._request('tools/call',{'name':'create_draft','arguments':{}})
        except RemoteError as e: rows.append({'case':'mutation not exposed','status':'rpc_error','code':e.code})
        error=await c._request('tools/call',{'name':TOOL['name'],'arguments':{'topic':'invalid'}})
        rows.append({'case':'bad tool arguments','status':'tool_error' if error['isError'] else 'unexpected'})
    rows.append({'case':'shutdown','status':'closed' if c.proc is None and not c.ready else 'unexpected'})
    print(json.dumps({'scope':'actual CPU subprocess transport; synthetic text, not real model or independent SDK','frame_limit_bytes':MAX_FRAME,'rows':rows},indent=2))

if __name__=='__main__': asyncio.run(main())
