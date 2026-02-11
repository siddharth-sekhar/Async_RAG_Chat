from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.concurrency import run_in_threadpool

from rag_queue.client.rq_client import queue
from rag_queue.queues.worker import process_query

app = FastAPI()

@app.get('/')
async def tester():
    return {"Hello"}

@app.post("/chat")
async def chat(query: str = Query(..., description="The chat query of the user")):
    """Enqueue a chat query for background processing."""
    job = await run_in_threadpool(queue.enqueue, process_query, query)
    return {"status": "queued", "job_id": job.id}

@app.get('/job_status')
async def get_result(
    job_id: str = Query(..., description="Job Id"),
    include_result: Literal["yes", "no"] = Query("no", description="Include result if finished"),
):
    job = await run_in_threadpool(queue.fetch_job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    status = job.get_status(refresh=True)
    payload = {"status": status, "job_id": job.id}

    if status == "finished" and include_result == "yes":

        payload["result"] = job.return_value()
    elif status == "failed" and job.exc_info:
        payload["error"] = job.exc_info

    return payload

