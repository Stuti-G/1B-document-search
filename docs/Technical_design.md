# 1B Document Search: System Design

## Overview

I would build this as a hybrid search engine. It finds candidates in two ways, by keywords and by meaning, merges them, and then spends a more careful model on only the best few.

The assignment asks for the 10 most relevant of 1 billion documents within 100 ms, covering keyword and semantic relevance. Where it is silent, I have assumed the following.

| Area | Assumption |
| :---- | :---- |
| Documents | Text, in several languages |
| The 100 ms target | Measured at the server, for 95% of requests (p95) |
| Updates | New, edited and deleted documents take effect within 5 minutes |
| Access | Some documents are private, so search must respect permissions |

Searching at this size is approximate by design. I would measure “most relevant” against queries rated by people rather than claim a perfect answer.

## Architecture diagram

![Diagram: Slow work happens offline; each query stage narrows the candidates (architecture · offline ingestion, search shards, online query)](arch_diagram.png)  
The top lane prepares the data, the middle layer holds the indexes, and the bottom lane answers queries. The time shown on each query step is a design target.

## 

## How documents get in

All the slow work happens before anyone searches.

1. **Collect:** changes from each source go into a queue (Kafka). Every document has a fixed ID, so an edit replaces the old version.  
2. **Clean:** extract the text, detect the language, attach permissions and remove duplicates.  
3. **Split:** cut documents into short passages along headings and paragraphs, and add the title to each.  
4. **Embed:** turn each passage into a vector with a multilingual model. [Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) is my first candidate because its vectors can be shortened.  
5. **Index:** build a BM25 keyword index over documents and an HNSW vector index over passages.

I would split the indexes into shards (equal slices), each with copies for reliability. The first vector pass uses compressed vectors, and the best matches are scored again with fuller ones.

**Keeping it fresh:** new and changed documents go into a small live index, and deletions are marked at once. A large rebuild is prepared alongside the current index and swapped in only after it passes checks.

## How a query is answered

Each step narrows the list, so the slowest model only reads 50 passages.

1. **Check:** verify the user, apply rate limits and look in the cache. The cache key includes filters, permissions and index version.  
2. **Understand:** tidy the query, detect its language and turn it into a vector with the same model used for documents.  
3. **Search:** every shard runs keyword and vector search in parallel, with filters applied during the search.  
4. **Merge:** combine both lists with Reciprocal Rank Fusion (RRF), keeping each document’s best passage.  
5. **Rerank:** a small cross-encoder reads the query with each of the top 50 passages and reorders them.  
6. **Return:** send the top 10 with snippets, after checking permissions and deletions once more.

| Step | Time target | If it runs late |
| :---- | :---- | :---- |
| Gateway and cache | 3 ms | Skip the cache |
| Understand the query | 12 ms | Use keyword search only |
| Search the shards | 35 ms | Go on without slow shards and flag the result as partial |
| Merge and group | 3 ms | Always runs |
| Rerank | 31 ms | Return the merged order |
| Final checks | 4 ms | Always runs |
| Network and spare | 12 ms |  |
| **Total** | **100 ms** |  |

These targets are how I would share out the 100 ms. Benchmarking would confirm or change them.

## Key problems and how I solve them

Each choice solves one problem and brings a trade-off that I would watch.

| Problem | What I would do | Trade-off |
| :---- | :---- | :---- |
| Comparing a query with every vector is too slow | HNSW approximate search | It can miss a good match |
| Vectors take a lot of space | Compress them, then re-score the best matches | Fine distinctions, such as “not”, can be lost |
| Exact words and meaning both matter | BM25 and vector search together | Two indexes to maintain |
| The two searches score differently | RRF, which merges by rank | It ignores how far apart scores are. With rated queries, I would try a tuned weighted mix |
| The best result is not always first | Cross-encoder reranking | The slowest step, so it must earn its place |
| Codes, names and quoted phrases get blurred | A separate exact-match field | Slightly larger keyword index |
| One long document fills the top 10 | Group passages by document | May favour long documents |
| Filters can weaken vector search | Filter during search, and scan directly when few items match | The switching point needs tuning |
| One slow shard delays everyone | Time limit, plus a backup request to a copy | A result may be partial |
| Documents keep changing | Live index and deletion marks | More moving parts |
| The embedding model gets upgraded | Version the vectors and swap indexes | Everything must be embedded again |

**Not in the first version:** a learned ranking model (it needs click data), ColBERT-style retrieval, and rewriting queries with an LLM (too slow for this time limit).

## Handling failures

The aim is to return slightly weaker results rather than none.

| If this fails | The system does this |
| :---- | :---- |
| Embedding model | Uses keyword search only |
| Reranker | Returns the merged order |
| A shard copy | Sends the request to another copy |
| Cache | Searches the shards directly |
| A new index build | Fails its checks, so the old index stays |

## 

## How I would evaluate quality

I would judge the system on rated queries first, then on real use.

1. **Build a test set:** short and long queries, exact codes, different languages and filtered searches. People rate the results. An LLM can give a first rating, with people checking a sample.  
2. **Hold some back:** tune on one part and keep the other untouched for release decisions.  
3. **Compare setups:** keyword only, vector only, hybrid, and hybrid with reranking. Each added step must show a gain.  
4. **Study the misses:** group failed queries by cause, such as poor splitting, wrong language or weak ranking.  
5. **Test live:** A/B or interleaving tests, watching clicks, rephrased queries and empty results.

| Measure | Question it answers |
| :---- | :---- |
| Recall@100 | Did the right documents reach the reranker? |
| NDCG@10 | Are the best results near the top? |
| MRR | How soon does the first good result appear? |
| ANN recall | How much does approximate search miss compared with exact search? |

## How I would benchmark the system

This design is theoretical, so I would test it in stages and let the results settle the open choices.

1. **Prepare data:** use public sets with known answers, such as MS MARCO, BEIR and MIRACL for multiple languages, plus a sample of the real documents. For scale, use public billion-vector sets or generated data.  
2. **Test each part alone:** vector recall against speed for each index and compression setting, keyword search time, embedding time, and reranking 20, 50 and 100 passages.  
3. **Scale up in steps:** 1 million, 10 million, 100 million, then 1 billion documents. Record how latency and recall change. Smaller runs only guide the plan; the final claim needs the full size.  
4. **Load the whole system:** send a realistic query mix at a fixed rate, even when replies slow down, so delays are not hidden. Test with an empty and a filled cache, at expected peak and twice that. Report p50, p95 and p99.  
5. **Break things on purpose:** stop a shard, slow the reranker, and update or swap indexes during the load test.

The system passes when:

- p95 stays under 100 ms, including requests that miss the cache.  
- NDCG@10 beats keyword-only search by a margin agreed before testing.  
- Updates and deletions take effect within 5 minutes.  
- Users still get results when a part fails.

These tests would decide the number of shards, the embedding model, the vector size, the compression method and how many passages to rerank.

## Build plan

I would prove the risky parts before building at full size.

| Stage | Work | Done when |
| :---- | :---- | :---- |
| 1\. Test the parts | Component benchmarks | Index and models are chosen |
| 2\. Prototype | End to end on a subset | It beats keyword search within the time limit |
| 3\. Scale | Full collection, updates and copies | It passes load and failure tests |
| 4\. Improve | Fine-tune models, try learned ranking | Live tests show a gain |
