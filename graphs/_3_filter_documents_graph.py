from langchain_core.documents.base import Document
from langchain_core.prompts import PromptTemplate

import operator
from typing import List, Annotated, TypedDict, Dict, Literal
from pydantic import BaseModel,Field
from langgraph.graph import StateGraph, START, END
from langgraph.constants import Send
from setting import get_rank_model, filter_documents_prompt_template


filter_documents_prompt = PromptTemplate(
    template=filter_documents_prompt_template, 
    input_variables=["input", "context"]
) 

class ParagraphEvaluation(BaseModel):
    relevance: Literal["High", "Medium", "Low", "None"] = Field(
        description="How directly the paragraph addresses the question/topic"
    )
    substance: Literal["High", "Medium", "Low", "None"] = Field(
        description="How much concrete and specific information the paragraph provides"
    )
    justification: str = Field(
        description="Short explanation for the scores and a final judgment of suitability"
    )

rank_model = get_rank_model()
structured_llm = rank_model.with_structured_output(ParagraphEvaluation)
filter_documents_chain = filter_documents_prompt | structured_llm

def filter_documents_graph(question: str, documents: List[Document]) -> Dict:
    
    class RankState(TypedDict):
        question: str
        document: Document

    class OverallState(TypedDict):
        question: str
        initial_docs: List[Document]
        relevant_docs: Annotated[List[Document], operator.add]
        irrelevant_docs: Annotated[List[Document], operator.add]


    def rank_docs(state: RankState):
        response = filter_documents_chain.invoke({
            "input": state["question"],
            "context": state["document"].page_content
        })
        if response.relevance in ["High", "Medium"]:
            metadata_values = list(state["document"].metadata.values())
            formatted_doc = f'{state["document"].page_content}  \n**File: {metadata_values[0]} - Trang: {metadata_values[1]} - Đoạn: {metadata_values[2]}**  \n**Relevance:** {response.relevance}  \n**Substance:** {response.substance}  \n**Justification:** {response.justification}'
            return {
                "relevant_docs": [formatted_doc]
            }
        else:
            formatted_doc = f'{state["document"].page_content}  \n **Relevance:** {response.relevance}  \n **Substance:** {response.substance}  \n **Justification:** {response.justification}'
            return {
                "irrelevant_docs": [formatted_doc]
            }

    def initial_parallelization(state: OverallState):
        return [
            Send("rank_docs", {"question": state["question"], "document": doc}) for doc in state["initial_docs"]
        ]

    graph = StateGraph(OverallState)
    graph.add_node("rank_docs", rank_docs)

    graph.add_conditional_edges(START, initial_parallelization, ["rank_docs"])
    graph.add_edge("rank_docs", END)

    app = graph.compile()

    response = app.invoke({
        "question": question,
        "initial_docs": documents
    })

    return response

    