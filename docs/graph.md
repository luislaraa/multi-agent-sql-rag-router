```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	router(router)
	sql_agent(sql_agent)
	sql_guardrail(sql_guardrail)
	sql_execute(sql_execute)
	docs_agent(docs_agent)
	docs_tools(docs_tools)
	support_agent(support_agent)
	support_tools(support_tools)
	refund_approval(refund_approval)
	give_up(give_up)
	__end__([<p>__end__</p>]):::last
	__start__ --> router;
	docs_agent -.-> __end__;
	docs_agent -.-> docs_tools;
	docs_agent -.-> give_up;
	docs_tools --> docs_agent;
	refund_approval --> support_agent;
	router -. &nbsp;docs&nbsp; .-> docs_agent;
	router -. &nbsp;sql&nbsp; .-> sql_agent;
	router -. &nbsp;support&nbsp; .-> support_agent;
	sql_agent -.-> __end__;
	sql_agent -.-> give_up;
	sql_agent -.-> sql_guardrail;
	sql_execute --> sql_agent;
	sql_guardrail -.-> sql_agent;
	sql_guardrail -.-> sql_execute;
	support_agent -.-> __end__;
	support_agent -.-> give_up;
	support_agent -.-> refund_approval;
	support_agent -.-> support_tools;
	support_tools --> support_agent;
	give_up --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
