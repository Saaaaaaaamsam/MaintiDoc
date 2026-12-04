import torch
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from step1_rag.agentic_rag import load_maintidoc_index, agentic_rag_query, human_in_the_loop_review
from step3_mcp.mcp_server import get_maintenance_history, create_maintenance_ticket

class MaintiDocState(TypedDict):
    user_query: str
    equipment_id: str
    rag_result: dict
    history_context: str
    llm_response: str
    ticket_draft: Optional[dict]
    human_approved: bool
    final_output: str

def build_maintidoc_agent(lora_model, tokenizer):
    rag_index, rag_images = load_maintidoc_index()

    def retrieve_context_node(state: MaintiDocState):
        rag_res = agentic_rag_query(rag_index, rag_images, state["user_query"])
        hist_res = get_maintenance_history(state["equipment_id"])
        return {"rag_result": rag_res, "history_context": hist_res}

    def generate_diagnostic_node(state: MaintiDocState):
        rag_summary = state["rag_result"]["draft_answer"]
        history = state["history_context"]

        messages = [
            {
                "role": "system",
                "content": "Tu es MaintiDoc, un assistant de maintenance industrielle. Réponds uniquement à partir du contexte fourni en citant tes sources. Ne pilote aucun équipement et propose un brouillon de ticket si une anomalie est détectée."
            },
            {
                "role": "user",
                "content": (
                    f"Contexte documentaire :\n{rag_summary}\n\n"
                    f"Historique des interventions ({state['equipment_id']}) :\n{history}\n\n"
                    f"Question du technicien : {state['user_query']}"
                )
            }
        ]

        lora_model.eval()
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

        with torch.no_grad():
            outputs = lora_model.generate(**inputs, max_new_tokens=250, temperature=0.2)

        answer = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True).strip()

        draft = {
            "equipment_id": state["equipment_id"],
            "title": f"Intervention : {state['user_query'][:50]}",
            "priority": "MOYENNE"
        }
        return {"llm_response": answer, "ticket_draft": draft}

    def execute_ticket_node(state: MaintiDocState):
        approved = state.get("human_approved", False)
        decision = "APPROVE" if approved else "REJECT"

        human_in_the_loop_review(
            state["rag_result"],
            decision=decision,
            reviewer_note=f"Validation ticket GMAO pour {state['equipment_id']}",
            edited_answer=state["llm_response"]
        )

        if approved and state.get("ticket_draft"):
            draft = state["ticket_draft"]
            mcp_res = create_maintenance_ticket(draft["equipment_id"], draft["title"], draft["priority"])
            return {"final_output": f"{state['llm_response']}\n\n[GMAO MCP] {mcp_res}"}

        return {"final_output": f"{state['llm_response']}\n\n[GMAO MCP] Création du ticket annulée par l'opérateur."}

    workflow = StateGraph(MaintiDocState)
    workflow.add_node("retrieve_context", retrieve_context_node)
    workflow.add_node("generate_diagnostic", generate_diagnostic_node)
    workflow.add_node("execute_ticket", execute_ticket_node)

    workflow.set_entry_point("retrieve_context")
    workflow.add_edge("retrieve_context", "generate_diagnostic")
    workflow.add_edge("generate_diagnostic", "execute_ticket")
    workflow.add_edge("execute_ticket", END)

    return workflow.compile(checkpointer=MemorySaver(), interrupt_before=["execute_ticket"])
